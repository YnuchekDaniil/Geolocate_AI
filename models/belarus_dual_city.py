"""Compare spatially coherent candidates in both cities before returning a location."""

import numpy as np

from models.belarus_spatial_fusion import make_stream
from models.dense_belarus import distance_matrix_m
from utils import DATASET

CITIES = ("Grodno", "Minsk")
RELEASE = DATASET / "belarus_dual_city_v1" / "candidate.npz"
SCHEMA = 2


def describe(sources, baseline_city, geometry_points, geometry_scores):
    points, labels, sequences, weights = [], [], [], []
    signal = []
    centers = None
    for i, (index, xy, scores) in enumerate(sources):
        rows, mass = make_stream(scores, index, np.isfinite(scores))
        series_cities = index["cities"][rows]
        points.extend(xy[rows])
        labels.extend(series_cities)
        sequences.extend(index["sequence_ids"][rows])
        votes = np.zeros((len(rows), len(sources)))
        votes[:, i] = mass
        weights.extend(votes)
        ranks = [scores[rows[series_cities == city]] for city in CITIES]
        signal.extend((ranks[1][0] - ranks[0][0], ranks[1][:5].mean() - ranks[0][:5].mean()))
        if centers is None:
            centers = np.asarray([xy[index["cities"] == city].mean(axis=0) for city in CITIES])
    points, labels, weights = np.asarray(points), np.asarray(labels), np.asarray(weights)
    _, code = np.unique(sequences, return_inverse=True)
    distances = distance_matrix_m(points)
    representatives = None
    for radius in (450., 900., 1600.):
        kernel = np.maximum(0., 1 - (distances / radius) ** 2)
        masses = []
        normalized = []
        for column in weights.T:
            local = kernel * column
            votes = np.zeros((len(points), code.max() + 1))
            np.maximum.at(votes.T, code, local.T)
            scale = max(column.sum(), 1e-8)
            masses.append(votes.sum(axis=1) / scale)
            normalized.append(local / scale)
        mass = np.column_stack(masses)
        combined = mass.mean(axis=1)
        strongest = [np.flatnonzero(labels == city)[np.argmax(combined[labels == city])] for city in CITIES]
        signal.extend(mass[strongest[1]] - mass[strongest[0]])
        signal.extend((combined[strongest[1]] - combined[strongest[0]],))
        if radius == 900.:
            local = np.sum(normalized, axis=0)[strongest]
            representatives = np.asarray([np.average(points, weights=row, axis=0) for row in local])
    strongest_geometry = [0., 0.]
    if len(geometry_scores):
        # The candidate centers belong to disjoint city catalogs, over 200 km apart.
        distances = np.linalg.norm(geometry_points[:, None] - centers, axis=2)
        nearest = np.argmin(distances, axis=1)
        strongest_geometry = [geometry_scores[nearest == i].max(initial=0.) for i in range(len(CITIES))]
    signal.extend((np.log1p(strongest_geometry[1]) - np.log1p(strongest_geometry[0]),
                   1. if baseline_city == "Minsk" else -1.))
    return np.asarray(signal), representatives


def choose(description, city, weights, scale, intercept, margin):
    signals, representatives = description
    advantage = float((signals / scale) @ weights + intercept)
    rival = CITIES[int(advantage > 0.)]
    if rival == city or abs(advantage) <= margin:
        return None
    return rival, representatives[CITIES.index(rival)]


class DualCity:
    def __init__(self, path=RELEASE):
        with np.load(path, allow_pickle=False) as archive:
            if archive["schema"].item() != SCHEMA:
                raise ValueError("Unsupported dual-city feature schema")
            self.weights, self.scale = archive["weights"], archive["scale"]
            self.intercept, self.margin = float(archive["intercept"].item()), float(archive["margin"].item())
        if (self.weights.shape != (25,) or self.scale.shape != self.weights.shape or np.any(self.scale <= 0.)
                or not all(np.isfinite(v).all() for v in (self.weights, self.scale, self.intercept, self.margin))):
            raise ValueError("Invalid dual-city model")

    def refine(self, sources, city, geometry_points, geometry_scores):
        description = describe(sources, city, geometry_points, geometry_scores)
        return choose(description, city, self.weights, self.scale, self.intercept, self.margin)
