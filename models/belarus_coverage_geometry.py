"""Verify additional city references with the same SIFT geometry as the main gallery."""
from models.dense_belarus import nearby_candidates
from models.finetuned_retrieval import score_geometry, verified_position


def evidence(index, query, scores, city, pool):
    candidates = nearby_candidates(index, scores, index["cities"] == city)[:14]
    return candidates, score_geometry(index, query, candidates, pool)


def verify(index, signal, threshold, margin):
    return verified_position(index, *signal, threshold, margin)
