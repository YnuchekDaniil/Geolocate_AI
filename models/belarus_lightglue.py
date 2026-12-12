"""Verify point correspondences on local street photos with LightGlue."""
from collections import OrderedDict

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from utils import ROOT

SIZE = (416, 312)


def geometry(origins, targets, scores):
    eligible = scores >= .16
    origins, targets, scores = origins[eligible], targets[eligible], scores[eligible]
    if len(origins) < 10:
        return 0.
    masks = []
    try:
        _, rigid = cv2.findFundamentalMat(origins, targets, cv2.USAC_MAGSAC, 1.65, .99, 900)
        masks.append(rigid)
    except cv2.error:
        pass
    try:
        _, planar = cv2.findHomography(origins, targets, cv2.USAC_MAGSAC, 2.4, maxIters=600)
        masks.append(planar)
    except cv2.error:
        pass
    best = 0.
    for mask in masks:
        if mask is None:
            continue
        inside = mask.ravel().astype(bool)
        count = int(inside.sum())
        if count < 10:
            continue
        spread = min(np.ptp(x[inside], axis=0).min() for x in (origins, targets))
        area = min(cv2.contourArea(cv2.convexHull(x[inside])) for x in (origins, targets))
        if spread >= 31 and area >= 850:
            score = count * np.sqrt(count / len(inside)) * scores[inside].mean()
            best = max(best, float(score))
    return best


class StreetMatcher:
    def __init__(self, checkpoint, *, keypoints=256, layers=None):
        from transformers import LightGlueForKeypointMatching

        self.model = LightGlueForKeypointMatching.from_pretrained(checkpoint, local_files_only=True).eval()
        self.model.keypoint_detector.keypoint_decoder.max_keypoints = keypoints
        if layers is not None:
            self.model.num_layers = layers
        # Use the same depth for the entire batch, including pairs with few keypoints.
        self.model.depth_confidence = self.model.width_confidence = -1
        self.keypoints = keypoints
        self.references = OrderedDict()
        self.backend = "torch"
        self.match = self._match

    def _match(self, points, descriptors, mask):
        result = self.model._match_image_pair(points, descriptors, SIZE[1], SIZE[0], mask=mask)[:2]
        return tuple(value.reshape(mask.shape) for value in result)

    @staticmethod
    def pixels(image):
        image = ImageOps.exif_transpose(image).convert("L").resize(SIZE, Image.Resampling.BILINEAR)
        return torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.)[None]

    @torch.inference_mode()
    def describe(self, pixels):
        points, _, vectors, masks = self.model.keypoint_detector(torch.stack(tuple(pixels)))[:4]
        result = []
        scale = torch.tensor(SIZE)
        for keypoints, descriptors, mask in zip(points, vectors, masks, strict=True):
            valid = mask.bool() & (keypoints[:, 1] < .94)
            result.append((keypoints[valid] * scale, descriptors[valid]))
        return result

    @torch.inference_mode()
    def score(self, image, paths):
        missing = [path for path in dict.fromkeys(paths) if path not in self.references]
        pictures = [self.pixels(image)]
        for path in missing:
            with Image.open(ROOT / path) as reference:
                pictures.append(self.pixels(reference))
        query, *new = self.describe(pictures)
        self.references.update(zip(missing, new, strict=True))
        references = []
        for path in paths:
            self.references.move_to_end(path)
            references.append(self.references[path])
        while len(self.references) > 1536:
            self.references.popitem(last=False)
        good = [(i, entry) for i, entry in enumerate(references) if min(len(query[0]), len(entry[0])) >= 10]
        values = np.zeros(len(paths))
        if not good:
            return values
        pairs = [(query, entry) for _, entry in good]
        count = max(len(item[0]) for pair in pairs for item in pair)
        points = torch.zeros((len(pairs), 2, count, 2))
        descriptors = torch.zeros((len(pairs), 2, count, 256))
        mask = torch.zeros((len(pairs), 2, count), dtype=torch.bool)
        for i, pair in enumerate(pairs):
            for j, (xy, features) in enumerate(pair):
                points[i, j, :len(xy)] = xy
                descriptors[i, j, :len(xy)] = features
                mask[i, j, :len(xy)] = True
        matches, confidence = self.match(points, descriptors, mask)
        for batch, (i, _) in enumerate(good):
            selected = matches[batch, 0] >= 0
            values[i] = geometry(points[batch, 0, selected].numpy(),
                                 points[batch, 1, matches[batch, 0, selected]].numpy(),
                                 confidence[batch, 0, selected].numpy())
        return values
