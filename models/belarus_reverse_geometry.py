"""Recheck promising geometric matches in the opposite descriptor direction."""
import numpy as np

from dataset_builder.dinov2_vlad_retrieval import haversine_m
from models.belarus_geometry import geometric_evidence, reference_features
from models.finetuned_retrieval import verified_position
from utils import ROOT


def shortlist(rows, support):
    order = np.argsort(-support, kind="stable")
    reliable = order[support[order] > 4.]
    top = list(dict.fromkeys(int(rows[i]) for i in reliable))[:8]
    return np.asarray(top, dtype=int)


def reverse_support(gallery, query, candidates, pool=None, *, use_blas=False):
    def measure(i):
        try:
            reference = reference_features(str(gallery["image_ids"][i]), ROOT / gallery["paths"][i])
        except OSError:
            return 0.
        return geometric_evidence(reference, query, include_weak=False, use_blas=use_blas)[0]

    return np.asarray(list(map(measure, candidates) if pool is None else pool.map(measure, candidates)))


def choose(gallery, base, city, rows, support, tried, reverse, settings):
    threshold, margin, max_move, min_gain = settings
    table = {}
    for row, value in zip(rows, support, strict=True):
        table[row] = max(table.get(row, 0.), value)
    forward = table.copy()
    for row, value in zip(tried, reverse, strict=True):
        table[row] = max(table.get(row, 0.), value)
    if not table:
        return None
    candidates = np.asarray(list(table), dtype=int)
    confirmed = verified_position(gallery, candidates, np.asarray(list(table.values())), threshold, margin)
    if confirmed is None:
        return None
    place, point, matches = confirmed
    winner = matches[0]
    if table[winner] - forward.get(winner, 0.) < min_gain:
        return None
    if place != city or haversine_m(*base, *point) > max_move:
        return None
    return confirmed


class ReverseGeometry:
    def __init__(self, settings):
        self.settings = settings

    def find(self, gallery, query, city, base, rows, support, pool=None):
        picked = shortlist(rows, support)
        if not len(picked):
            return None
        scores = reverse_support(gallery, query, picked, pool)
        return choose(gallery, base, city, rows, support, picked, scores, self.settings)
