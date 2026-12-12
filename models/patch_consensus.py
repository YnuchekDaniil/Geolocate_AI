from dataclasses import dataclass

import cv2
import numpy as np

from models.dense_belarus import distance_matrix_m

GRID_X, GRID_Y = np.meshgrid(np.arange(16), np.arange(16))
GRID = np.column_stack((GRID_X.ravel(), GRID_Y.ravel())).astype(np.float32)


def unit(tokens):
    return tokens / np.maximum(np.linalg.norm(tokens, axis=1, keepdims=True), 1e-8)


def prepare_tokens(tokens):
    original = unit(np.asarray(tokens, dtype=np.float32))
    return original, unit(original - original.mean(axis=0, keepdims=True))


def geometrical_support(query, reference):
    raw, own = query
    other, centered = reference
    sims = 0.72 * (own @ centered.T) + 0.28 * (raw @ other.T)
    best = np.argmax(sims, axis=1)
    back = np.argmax(sims, axis=0)
    rows = np.arange(len(best))
    mutual = back[best] == rows
    level = sims[rows, best]
    sims[rows, best] = -np.inf
    separation = level - sims.max(axis=1)
    selected = mutual & (level >= 0.35) & (separation > 0.016)
    origins, targets = GRID[selected], GRID[best[selected]]
    if len(origins) < 9:
        return np.zeros(5, dtype=np.float32)
    confidence = np.clip((level[selected] - .30) / .60, 0, 1)
    try:
        _, mask_affine = cv2.estimateAffine2D(origins, targets, ransacReprojThreshold=1.15, maxIters=600)
        _, mask_plane = cv2.findHomography(origins, targets, cv2.USAC_MAGSAC, 1.15, maxIters=650)
    except cv2.error:
        return np.zeros(5, dtype=np.float32)
    strongest = np.zeros(5, dtype=np.float32)
    for mask in (mask_affine, mask_plane):
        if mask is None:
            continue
        keep = mask.ravel().astype(bool)
        count = int(keep.sum())
        if count < 8:
            continue
        span = min(np.ptp(origins[keep], axis=0).min(), np.ptp(targets[keep], axis=0).min())
        area = min(cv2.contourArea(cv2.convexHull(points[keep])) for points in (origins, targets))
        if span < 3 or area < 12:
            continue
        fraction = count / len(origins)
        score = count * np.sqrt(fraction) * confidence[keep].mean() * min(1., span / 7, area / 36)
        if score > strongest[0]:
            strongest[:] = score, count, span, fraction, len(origins)
    return strongest


@dataclass
class PatchLocation:
    coordinates: np.ndarray
    rows: np.ndarray
    confidence: float


def choose_patch_location(points, evidence, rows, sequences, settings):
    if len(set(sequences)) != len(sequences):
        raise ValueError("A capture sequence has multiple votes")
    good = (evidence[:, 0] >= settings["minimum_score"]) & (evidence[:, 1] >= settings["minimum_inliers"])
    if np.count_nonzero(good) < 2:
        return None
    selected = np.flatnonzero(good)
    xy = points[selected]
    distances = distance_matrix_m(xy)
    neighborhood = distances <= settings["radius"]
    weights = np.square(evidence[selected, 0])
    scores = neighborhood @ weights
    scores[neighborhood.sum(axis=1) < 2] = 0
    i = int(np.argmax(scores))
    if scores[i] <= 0:
        return None
    rival = scores[distances[i] > 2 * settings["radius"]].max(initial=0)
    if rival * settings["margin"] >= scores[i]:
        return None
    peers = neighborhood[i]
    ranking = selected[peers][np.argsort(-weights[peers], kind="stable")]
    return PatchLocation(np.average(xy[peers], axis=0, weights=weights[peers]), rows[ranking], float(scores[i]))
