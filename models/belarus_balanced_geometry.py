"""Verify overlooked street references with the same candidate budget in both cities."""

import numpy as np

from models.belarus_geometry import geometric_support, reference_features
from models.dense_belarus import nearby_candidates
from models.finetuned_retrieval import independent_street_match, verified_position
from utils import ROOT

FIELDS = ("image_ids", "sequence_ids", "cities", "latitudes", "longitudes", "paths")


class BalancedGeometry:
    def __init__(self, gallery, expansion):
        self.gallery = {key: np.concatenate((gallery[key], expansion[key])) for key in FIELDS}
        self.expanded_at = len(gallery["paths"])

    def candidates(self, dino, salad, coverage, seen):
        proposed = []
        n = self.expanded_at
        for city in ("Grodno", "Minsk"):
            same = self.gallery["cities"] == city
            for start, end, values in ((0, n, dino), (0, n, salad), (n, len(same), coverage)):
                subset = {"sequence_ids": self.gallery["sequence_ids"][start:end]}
                rows = nearby_candidates(subset, values, same[start:end])[:6] + start
                proposed.extend(rows)
        previous = set(seen)
        return np.asarray([i for i in dict.fromkeys(proposed) if i not in previous], dtype=int)

    def measure(self, query, candidates, pool):
        def verify(row):
            try:
                reference = reference_features(str(self.gallery["image_ids"][row]), ROOT / self.gallery["paths"][row])
            except OSError:
                return 0.
            return geometric_support(query, reference)

        return np.asarray(list(pool.map(verify, candidates)))

    def refine(self, image, query, city, dino, salad, coverage, old_rows, old_scores, pool):
        rows = self.candidates(dino, salad, coverage, old_rows)
        if not len(rows):
            return None
        scores = self.measure(query, rows, pool)
        if scores.max(initial=0.) < 16.:
            return None
        all_rows, support = np.r_[old_rows, rows], np.r_[old_scores, scores]
        match = verified_position(self.gallery, all_rows, support, 16., 5.)
        if match is None or match[2][0] not in rows:
            return None
        threshold = 16. if match[0] == city else 20.
        if support[all_rows == match[2][0]].max() < threshold:
            return None
        return match if independent_street_match(image, self.gallery, match, threshold) else None
