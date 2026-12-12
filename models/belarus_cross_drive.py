"""Reweight frozen VLAD clusters using hard negatives from the same city."""
import numpy as np

from models.coverage_25 import summarize_point


def weighted_vlad(vlad, weights):
    features = (vlad.reshape(-1, 32, 384) * np.sqrt(weights)[None, :, None]).reshape(-1, 12288)
    return features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)


def proposal(index, raw, learned, city, point, blend, radius):
    scores = (1 - blend) * raw + blend * learned
    return summarize_point(index, scores, city, point, radius)
