"""Preserve distinct places from long capture series during retrieval."""

import numpy as np

from models.dense_belarus import distance_matrix_m

EXPERIMENT_SETTINGS = (950, 0.008, 4000, 0.25)


def spatial_shortlist(index, points, scores, city, cell=250, limit=70):
    """Keep the best frame in each occupied street cell."""
    rows = np.flatnonzero(index["cities"] == city)
    ordered = rows[np.argsort(-scores[rows], kind="stable")]
    scale = np.array([111195., 111195. * np.cos(np.radians(points[rows, 0].mean()))])
    cells = np.floor(points[ordered] * scale / cell).astype(int)
    _, first = np.unique(cells, axis=0, return_index=True)
    return ordered[np.sort(first)[:limit]]


def spatial_modes(base, city, sources, radii=(350, 650, 950)):
    streams = []
    for index, points, scores in sources:
        rows = spatial_shortlist(index, points, scores, city)
        values = scores[rows]
        span = max(float(values[0] - np.median(values)), .025)
        weights = np.exp(4.0 * (values - values[0]) / span)
        streams.append((points[rows], index["sequence_ids"][rows], weights))
    points = np.vstack((base, *(p for p, _, _ in streams)))
    distance = distance_matrix_m(points)
    result = {}
    for radius in radii:
        kernel = np.maximum(0, 1 - (distance / radius) ** 2)
        weights, masses = [], []
        offset = 1
        for coords, sequences, values in streams:
            local = kernel[:, offset:offset + len(coords)] * values
            offset += len(coords)
            _, code = np.unique(sequences, return_inverse=True)
            by_drive = np.zeros((len(points), code.max() + 1))
            np.maximum.at(by_drive.T, code, local.T)
            # A drive can cover many cells but contributes just once to each local mode.
            is_best = (local > 0) & (local == by_drive[:, code])
            tied = np.zeros_like(by_drive)
            np.add.at(tied.T, code, is_best.T)
            local = np.divide(local, tied[:, code], out=np.zeros_like(local), where=is_best)
            normalizer = max(values.sum(), 1e-8)
            weights.append(local / normalizer)
            masses.append(by_drive.sum(axis=1) / normalizer)
        mass = np.stack(masses, axis=1)
        weights = np.column_stack(weights)
        result[radius] = (points, mass, weights, distance[0])
    return result


def proposal(mode, agreement, cap):
    points, mass, weights, distance = mode
    score = mass.mean(axis=1)
    supported = ((mass >= mass[0] + agreement).sum(axis=1) >= 2) & (distance <= cap)
    best = int(np.argmax(np.where(supported, score, -np.inf))) if supported.any() else 0
    baseline = score[0]
    gain = (score[best] - baseline) / max(score[best], .015)
    if best == 0 or gain <= 0:
        return points[0], 0.
    return np.average(points[1:], axis=0, weights=weights[best]), float(gain)


def refine(base, city, sources, settings):
    radius, agreement, cap, gate = settings
    point, gain = proposal(spatial_modes(base, city, sources, (radius,))[radius], agreement, cap)
    return point if gain >= gate else None
