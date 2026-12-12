"""Verify a street using SIFT evidence from separate reference drives."""
import numpy as np

from models.dense_belarus import distance_matrix_m


def neighborhoods(evidence, radius, minimum, votes):
    if not evidence:
        return None
    points = np.asarray([(row[0], row[1]) for row in evidence])
    strength = np.asarray([row[3] for row in evidence])
    span = distance_matrix_m(points)
    nearby = (span <= radius) & (strength[None, :] >= minimum)
    if not np.any(nearby.sum(axis=1) >= votes):
        return None
    kernel = np.maximum(0., 1 - (span / (radius * 1.15)) ** 2)
    weights = kernel * nearby * strength
    support = np.where(nearby.sum(axis=1) >= votes, weights.sum(axis=1), 0.)
    best = int(support.argmax())
    rival = support[span[best] > radius * 2].max(initial=0.)
    point = np.average(points, weights=weights[best], axis=0)
    matches = tuple((evidence[i][4], evidence[i][5]) for i in np.flatnonzero(nearby[best]))
    return point, float(support[best]), float(support[best] - rival), float(strength[nearby[best]].max()), matches


def choose(base, evidence, *, threshold, margin, peak, cap):
    if evidence is None:
        return base, ()
    point, strength, advantage, strongest, refs = evidence
    if strength < threshold or advantage < margin or strongest < peak:
        return base, ()
    if distance_matrix_m(np.vstack((base, point)))[0, 1] > cap:
        return base, ()
    return point, refs
