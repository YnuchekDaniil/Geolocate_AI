"""Rank nearby street hypotheses using agreement across existing galleries."""
import numpy as np

from models.dense_belarus import distance_matrix_m, nearby_candidates


def coordinates(index):
    return np.column_stack((index["latitudes"], index["longitudes"]))


def stream(index, points, scores, city):
    selected = nearby_candidates(index, scores, index["cities"] == city)
    if not len(selected):
        return points[:0], index["sequence_ids"][:0], np.empty(0)
    values = scores[selected]
    span = max(float(values[0] - np.median(values)), .04)
    weights = np.exp(3.2 * (values - values[0]) / span)
    return points[selected], index["sequence_ids"][selected], weights


def hypotheses(base, streams, radius):
    """Keep distinct local modes including the deployed location."""
    points = np.vstack((base, *(p for p, _, _ in streams)))
    sizes = [len(p) for p, _, _ in streams]
    boundaries = np.r_[1, 1 + np.cumsum(sizes)]
    proximity = np.maximum(0, 1 - (distance_matrix_m(points) / radius) ** 2)
    selected = np.ones(len(points), dtype=bool)
    coords = np.zeros_like(points)
    masses = []
    counts = []
    combined = np.zeros_like(proximity)
    for (start, end), (_, sequences, weights) in zip(zip(boundaries[:-1], boundaries[1:], strict=True),
                                                       streams, strict=True):
        local = proximity[:, start:end] * weights
        # A series has one vote inside a stream, even when it contributed adjacent frames.
        if len(sequences) and len(np.unique(sequences)) != len(sequences):
            _, code = np.unique(sequences, return_inverse=True)
            reduced = np.zeros((len(points), code.max() + 1))
            np.maximum.at(reduced.T, code, local.T)
        else:
            reduced = local
        total = max(float(weights.sum()), 1e-8)
        masses.append(reduced.sum(axis=1) / total)
        counts.append((reduced > 0).sum(axis=1))
        combined[:, start:end] = local / total
    mass = np.stack(masses, axis=1)
    count = np.stack(counts, axis=1)
    support = combined.sum(axis=1)
    coords[:] = np.divide(combined @ points, support[:, None], out=points.copy(), where=support[:, None] > 0)
    coords[0] = base
    # Keep one representative per compact neighborhood.
    order = np.argsort(-mass.sum(axis=1), kind="stable")
    selected[:] = False
    selected[0] = True
    blocked = np.zeros(len(points), dtype=bool)
    blocked[0] = True
    tight = distance_matrix_m(coords) <= radius * .35
    for i in order:
        if not blocked[i]:
            selected[i] = True
            blocked |= tight[i]
    base_distance = distance_matrix_m(coords)[0]
    evidence = np.column_stack((mass, np.log1p(count), mass.min(axis=1),
                                (mass > .06).sum(axis=1), np.log1p(base_distance / 300)))
    return coords[selected], evidence[selected]
