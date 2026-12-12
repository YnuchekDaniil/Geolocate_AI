"""Reconcile SALAD location hypotheses obtained at several spatial scales."""
import numpy as np

from dataset_builder.dinov2_vlad_retrieval import haversine_m
from models.dense_belarus import distance_matrix_m

# Each radius uses the same descriptor, hub correction and blend.
RADII = (350, 700, 1100, 1650)


def consensus_candidates(base, positions, supports, radius):
    """Return each candidate's nearby-scale count, spatial support, and coordinates."""
    points = np.vstack((base, positions))
    nearby = distance_matrix_m(points) <= radius
    counts = nearby[:, 1:].sum(axis=1)
    weights = nearby[:, 1:] * supports
    masses = weights.sum(axis=1)
    winner = np.lexsort((masses, counts))[-1]
    blended = points[winner]
    if masses[winner] > 0:
        blended = (weights[winner] @ positions) / masses[winner]
    return blended, int(counts[winner]), int(counts[0])


def refine_scales(base, positions, supports, radius, votes, gain, cap, shrink):
    location, count, original = consensus_candidates(base, positions, supports, radius)
    if count >= votes and count - original >= gain and haversine_m(*base, *location) <= cap:
        return shrink * location + (1 - shrink) * base
    return base
