"""Search the complete gallery by overlapping windows of DINOv2 patch tokens."""

import json

import numpy as np

from models.dense_belarus import distance_matrix_m
from models.belarus_geometry import geometric_support, reference_features
from models.finetuned_retrieval import verified_position
from models.patch_consensus import unit
from utils import DATASET, ROOT

WORK = DATASET / "belarus_fragment_search_v1"
INDEX = WORK / "gallery.npz"
RELEASE = WORK / "release.json"
WINDOWS = tuple((y, x) for y in (0, 4, 8) for x in (0, 4, 8))
WINDOW_COUNT = len(WINDOWS)


def windows(tokens):
    grid = np.asarray(tokens, dtype=np.float32).reshape(-1, 16, 16, 384)
    means = np.stack([grid[:, y:y + 8, x:x + 8].mean(axis=(1, 2)) for y, x in WINDOWS], axis=1)
    return means - .65 * grid.mean(axis=(1, 2))[:, None, :]


def project(regions, mean, basis):
    dims = regions.shape[:-1]
    compressed = (regions - mean) @ basis
    return unit(compressed.reshape(-1, compressed.shape[-1])).reshape(*dims, compressed.shape[-1])


def offer_area(base, alternatives, areas, gain, maximum_move):
    if not areas:
        return tuple(alternatives)
    point, mass, prior, move, peers = areas[0]
    if move > maximum_move or mass < prior * (1 + gain) or len(peers) < 2:
        return tuple(alternatives)
    locations = np.vstack((base, *alternatives, point))
    if distance_matrix_m(locations)[-1, :-1].min() < 750.:
        return tuple(alternatives)
    return (tuple(map(float, point)), *alternatives[:1])


def append_areas(base, alternatives, regions):
    result = list(alternatives)
    for point, *_ in regions[:2]:
        distances = distance_matrix_m(np.vstack((point, base, *result)))[0, 1:]
        if distances.min() >= 350.:
            result.append(tuple(map(float, point)))
    return tuple(result)


def relocate(base, areas, settings):
    if not areas:
        return base
    gain, margin, maximum_move, fraction = settings
    point, strength, prior, move, peers = areas[0]
    other = areas[1][1] if len(areas) > 1 else 0.
    if (strength < (1 + gain) * prior or strength < (1 + margin) * other
            or move > maximum_move or len(peers) < 2):
        return base
    return base + fraction * (point - base)


class FragmentSearch:
    def __init__(self, path=INDEX):
        with np.load(path, allow_pickle=False) as index:
            self.gallery = {key: index[key] for key in ("image_ids", "sequence_ids", "cities", "latitudes", "longitudes", "paths")}
            self.mean, self.basis = index["mean"], index["basis"]
            self.present = index["present"]
            self.regions = np.ascontiguousarray(index["regions"], dtype=np.float32)
        self.matrix = self.regions.reshape(-1, self.basis.shape[1]).T
        self.points = np.column_stack((self.gallery["latitudes"], self.gallery["longitudes"]))

    @classmethod
    def released(cls):
        policy = json.loads(RELEASE.read_text(encoding="utf-8"))
        if not any(policy.get(key) for key in ("point", "alternative", "geometry", "append")):
            raise ValueError("Fragment search is missing a decision rule")
        return cls(), policy

    def scores(self, tokens):
        query = project(windows(tokens)[0], self.mean, self.basis)
        similarity = (query @ self.matrix).reshape(WINDOW_COUNT, len(self.points), WINDOW_COUNT)
        # A match should cover several distinct query windows. One sky or road
        # patch cannot by itself nominate an entire district.
        strongest = similarity.max(axis=2)
        normalizer = np.quantile(strongest[:, self.present], .95, axis=1).astype(np.float32)
        strengths = strongest - normalizer[:, None]
        locality = np.partition(strengths, -5, axis=0)[-5:].mean(axis=0)
        broad = strengths.mean(axis=0)
        return np.where(self.present, .6 * locality + .4 * broad, -np.inf)

    def neighborhoods(self, scores, city, base, radius=650.):
        order = np.argsort(-scores, kind="stable")
        rows = order[(self.gallery["cities"][order] == city) & self.present[order]][:180]
        if not len(rows):
            return []
        points = self.points[rows]
        meters = distance_matrix_m(np.vstack((base, points)))
        strengths = scores[rows]
        span = max(float(strengths[0] - np.median(strengths)), .04)
        votes = np.exp(4. * (strengths - strengths[0]) / span)
        local = np.maximum(0., 1 - (meters[:, 1:] / radius) ** 2) * votes
        _, codes = np.unique(self.gallery["sequence_ids"][rows], return_inverse=True)
        reduced = np.zeros((len(local), codes.max() + 1))
        np.maximum.at(reduced.T, codes, local.T)
        mass = reduced.sum(axis=1)
        order = np.argsort(-mass[1:], kind="stable") + 1
        chosen = []
        results = []
        for i in order:
            if any(meters[i, j] < radius * 1.4 for j in chosen):
                continue
            support = np.argsort(-local[i], kind="stable")
            support = support[local[i, support] > 0]
            _, first = np.unique(codes[support], return_index=True)
            support = support[np.sort(first)[:8]]
            peers = rows[support]
            estimate = np.average(self.points[peers], axis=0, weights=local[i, support])
            results.append((estimate, float(mass[i]), float(mass[0]), float(meters[0, i]), peers))
            chosen.append(i)
            if len(chosen) == 4:
                break
        return results

    def candidates(self, scores, city, areas):
        best = np.argsort(-scores, kind="stable")
        best = best[(self.gallery["cities"][best] == city) & self.present[best]][:8]
        return np.asarray(list(dict.fromkeys([*best, *(i for area in areas for i in area[-1][:3])])), dtype=int)

    def evidence(self, candidates, sift, pool=None):
        def verify(row):
            try:
                reference = reference_features(str(self.gallery["image_ids"][row]), ROOT / self.gallery["paths"][row])
            except OSError:
                return 0.
            return geometric_support(sift, reference)

        result = map(verify, candidates) if pool is None else pool.map(verify, candidates)
        return np.asarray(list(result))

    def confirm(self, rows, support, previous_points, previous_scores, threshold, margin, *, anchor, cap):
        result = verified_position(self.gallery, rows, support, threshold, margin)
        if result is None:
            return None
        _, point, ids = result
        if distance_matrix_m(np.vstack((point, anchor)))[0, 1] > cap:
            return None
        far = distance_matrix_m(np.vstack((point, previous_points)))[0, 1:] > 300
        if support[rows == ids[0]].max() < previous_scores[far].max(initial=0.) + margin:
            return None
        return result
