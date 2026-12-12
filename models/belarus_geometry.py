from functools import lru_cache
from threading import local

import cv2
import numpy as np
from PIL import Image, ImageOps

from utils import DATASET

CACHE = DATASET / "belarus_finetuning_v1" / "sift"
LOCAL = local()
SIZE = 760


def local_features(image, *, bottom_margin=0.0):
    image = ImageOps.grayscale(image)
    image.thumbnail((SIZE, SIZE), Image.Resampling.LANCZOS)
    if not hasattr(LOCAL, "detector"):
        LOCAL.detector = cv2.SIFT_create(nfeatures=640, contrastThreshold=0.025)
    points, descriptors = LOCAL.detector.detectAndCompute(np.asarray(image), None)
    if not points or descriptors is None:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.uint8)
    coordinates = np.asarray([point.pt for point in points], np.float32)
    if bottom_margin:
        # Dashcams can stamp the same timestamp layout and device name on unrelated streets.
        keep = coordinates[:, 1] < image.height * (1 - bottom_margin)
        coordinates, descriptors = coordinates[keep], descriptors[keep]
    descriptors /= np.maximum(descriptors.sum(axis=1, keepdims=True), 1)
    return coordinates, (np.sqrt(descriptors) * 255).round().astype(np.uint8)


def write_features(image_id, path):
    destination = CACHE / f"{image_id}.npz"
    if destination.is_file():
        return False
    with Image.open(path) as image:
        points, descriptors = local_features(ImageOps.exif_transpose(image))
    temporary = destination.with_suffix(".tmp.npz")
    np.savez(temporary, points=points, descriptors=descriptors)
    temporary.replace(destination)
    return True


@lru_cache(maxsize=768)
def reference_features(image_id, path):
    file = CACHE / f"{image_id}.npz"
    if file.is_file():
        with np.load(file, allow_pickle=False) as data:
            return data["points"], data["descriptors"]
    with Image.open(path) as image:
        return local_features(ImageOps.exif_transpose(image))


def geometric_support(query, reference):
    return geometric_evidence(query, reference, include_weak=False)[0]


def street_support(image, reference_paths, threshold):
    """Require the verified street to remain visible above the camera overlay."""
    query = local_features(image, bottom_margin=.06)
    for path in reference_paths:
        try:
            with Image.open(path) as reference:
                features = local_features(ImageOps.exif_transpose(reference), bottom_margin=.06)
        except OSError:
            continue
        if geometric_support(query, features) >= threshold:
            return True
    return False


def nearest_sift_pair(query, reference, use_blas):
    query = query.astype(np.float32)
    reference = reference.astype(np.float32)
    if not use_blas:
        squared, candidates = cv2.batchDistance(query, reference, cv2.CV_32F, normType=cv2.NORM_L2SQR, K=2)
        return squared[:, 0], squared[:, 1], candidates[:, 0]

    # The 128 byte-valued dimensions keep all dot products and sums exact in float32.
    distances = query @ reference.T
    distances *= -2
    distances += np.einsum("ij,ij->i", query, query)[:, None]
    distances += np.einsum("ij,ij->i", reference, reference)
    closest = np.argmin(distances, axis=1)
    rows = np.arange(len(query))
    first = distances[rows, closest]
    distances[rows, closest] = np.inf
    return first, distances.min(axis=1), closest


def geometric_evidence(query, reference, include_weak=True, use_blas=False):
    xy_q, dq = query
    xy_r, dr = reference
    if min(len(dq), len(dr)) < 12:
        return (0.0,) * 6
    first, second, closest = nearest_sift_pair(dq, dr, use_blas)
    matches = {}
    for query_id in np.flatnonzero(first < (0.77**2) * second):
        reference_id = closest[query_id]
        previous = matches.get(reference_id)
        if previous is None or first[query_id] < first[previous]:
            matches[reference_id] = query_id
    count_matches = len(matches)
    if count_matches < (5 if include_weak else 10):
        return 0.0, count_matches, 0, 0, 0.0, 0.0

    a = xy_q[list(matches.values())]
    b = xy_r[list(matches)]
    _, affine = cv2.estimateAffinePartial2D(a, b, ransacReprojThreshold=3.0, maxIters=600)
    masks = [affine]
    if len(matches) >= 13:
        try:
            _, geometric = cv2.findFundamentalMat(a, b, cv2.USAC_MAGSAC, 1.75, 0.99, 1200)
        except cv2.error:
            # Collinear/repeated correspondences can make the fundamental matrix undefined.
            geometric = None
        masks.append(geometric)
    best = 0
    affine_count = geometric_count = 0
    best_span = 0.0
    for i, inliers in enumerate(masks):
        if inliers is None:
            continue
        selected = inliers.reshape(-1).astype(bool)
        count = int(selected.sum())
        if i == 0:
            affine_count = count
        else:
            geometric_count = count
        if not count:
            continue
        span = min(np.ptp(a[selected], axis=0).min(), np.ptp(b[selected], axis=0).min())
        best_span = max(best_span, span)
        if count < 10 or count < 0.28 * count_matches or span < 32:
            continue
        best = max(best, count * (count / count_matches) ** 0.5)
    return best, count_matches, affine_count, geometric_count, best_span, max(affine_count, geometric_count) / count_matches
