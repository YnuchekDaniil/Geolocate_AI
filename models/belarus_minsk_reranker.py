"""Rank overlapping Minsk neighborhoods from retrieval and geometry evidence."""

import numpy as np

from models.belarus_spatial_cells import spatial_modes
from models.dense_belarus import distance_matrix_m
from utils import DATASET

RELEASE = DATASET / "belarus_minsk_reranker_v1" / "release.npz"
RADII = (350, 700, 1050)
SCHEMA = 1


def describe(base, sources, verified_points, support):
    modes = spatial_modes(base, "Minsk", sources, RADII)
    grid, mass, _, _ = modes[700]
    separation = distance_matrix_m(grid)
    # Keep alternatives supported by any stream, including ones whose rivals have
    # stronger global scores. Each cluster contributes just one hypothesis.
    rankings = np.column_stack((mass.mean(axis=1), mass))
    chosen = [0]
    for column in rankings.T:
        order = np.argsort(-column, kind="stable")
        available = order[np.all(separation[order][:, chosen] >= 425, axis=1)]
        chosen.extend(available[:1])
        available = order[np.all(separation[order][:, chosen] >= 425, axis=1)]
        chosen.extend(available[:1])
    points = grid[chosen].copy()
    queries = []
    for radius in RADII:
        _, mass, weights, _ = modes[radius]
        values = mass[chosen]
        relative = values / np.maximum(mass.max(axis=0), .008)
        queries.extend((relative, values.mean(axis=1, keepdims=True)))
        if radius == 350:
            weights = weights[chosen[1:]]
            total = weights.sum(axis=1, keepdims=True)
            points[1:] = np.divide(weights @ grid[1:], total, out=points[1:].copy(), where=total > 0)
    scale = np.array([111195., 111195. * np.cos(np.radians(base[0]))])
    if len(support):
        distance = np.linalg.norm((points[:, None] - verified_points) * scale, axis=2)
        strong = np.maximum(0., 1 - (distance / 500) ** 2) * support
        strongest = strong.max(axis=1)
        queries.append(np.column_stack((np.log1p(strongest), np.log1p((strong >= 7).sum(axis=1)))))
    else:
        queries.append(np.zeros((len(points), 2)))
    meters = np.linalg.norm((points - base) * scale, axis=1)
    queries.append(np.column_stack((np.log1p(meters / 500), np.arange(len(points)) == 0)))
    return points, np.column_stack(queries), meters


def select(example, weights, scale, margin, cap, fraction):
    points, features, meters = example
    scores = (features / scale) @ weights
    winner = int(np.argmax(np.where(meters <= cap, scores, -np.inf)))
    if winner == 0 or scores[winner] <= scores[0] + margin:
        return points[0]
    return points[0] + fraction * (points[winner] - points[0])


class MinskReranker:
    def __init__(self, path=RELEASE):
        with np.load(path, allow_pickle=False) as artifact:
            if artifact["schema"].item() != SCHEMA:
                raise ValueError("Unsupported Minsk reranker feature schema")
            self.weights, self.scale, self.gate = (artifact[key] for key in ("weights", "scale", "gate"))
        if self.weights.shape != (16,) or self.scale.shape != self.weights.shape or self.gate.shape != (3,):
            raise ValueError("Invalid Minsk reranker weights")
        if not all(np.isfinite(array).all() for array in (self.weights, self.scale, self.gate)) or np.any(self.scale <= 0):
            raise ValueError("Nonfinite Minsk reranker weights")

    def refine(self, base, sources, verified_points, support):
        features = describe(base, sources, verified_points, support)
        point = select(features, self.weights, self.scale, *self.gate)
        return point if np.any(point != base) else None
