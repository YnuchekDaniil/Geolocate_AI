"""Recheck candidates from the expanded local gallery with the existing SIFT matcher."""
import numpy as np

from models.belarus_geometry import geometric_evidence, reference_features
from models.dense_belarus import nearby_candidates
from models.finetuned_retrieval import verified_position
from utils import ROOT


def shortlist(base, city, gallery, coords, dino, salad, extra, xcoords, additional):
    seen = set()
    chosen = []
    scale = np.array([111195., 111195. * np.cos(np.radians(base[0]))])
    for source, index, points, scores in ((0, gallery, coords, salad), (1, extra, xcoords, additional),
                                          (0, gallery, coords, dino)):
        same = index["cities"] == city
        nearby = np.linalg.norm((points - base) * scale, axis=1) <= 3500
        leading = nearby_candidates(index, scores, same)
        local = nearby_candidates(index, scores, same & nearby)
        for i in np.r_[leading[:5], local[:5]]:
            sequence = str(index["sequence_ids"][i])
            if sequence not in seen:
                chosen.append((source, i))
                seen.add(sequence)
    return chosen


def measure(query, candidates, gallery, extra):
    records = []
    for source, row in candidates:
        index = (gallery, extra)[source]
        try:
            reference = reference_features(str(index["image_ids"][row]), ROOT / index["paths"][row])
        except OSError:
            continue
        support = geometric_evidence(query, reference, include_weak=False, use_blas=True)[0]
        records.append((float(index["latitudes"][row]), float(index["longitudes"][row]), str(index["cities"][row]),
                        float(support), source, int(row)))
    return records


def choose(base, evidence, threshold, margin, cap):
    if not evidence:
        return base, ()
    points = np.asarray([(row[0], row[1]) for row in evidence])
    scores = np.asarray([row[3] for row in evidence])
    if scores.max() < threshold:
        return base, ()
    index = dict(latitudes=points[:, 0], longitudes=points[:, 1], cities=np.asarray([r[2] for r in evidence]))
    confirmed = verified_position(index, np.arange(len(points)), scores, threshold, margin)
    if confirmed is None:
        return base, ()
    _, point, rows = confirmed
    scale = np.array([111195., 111195. * np.cos(np.radians(base[0]))])
    if np.linalg.norm((point - base) * scale) > cap:
        return base, ()
    return point, tuple((evidence[i][4], evidence[i][5]) for i in rows)
