"""Optional correction from the expanded 25-photo street gallery."""
import json

import numpy as np
from scipy.spatial import cKDTree

from dataset_builder.dinov2_vlad_retrieval import haversine_m
from models.dense_belarus import nearby_candidates
from utils import DATASET, sequence_matches

RELEASE = DATASET / "city_coverage_25/release.npz"


def describe_scores(embedding, mean, index):
    return 0.65 * (embedding @ index["embeddings"].T) + 0.35 * (mean @ index["means"].T)


def summarize_point(index, scores, city, point, radius):
    indices = nearby_candidates(index, scores, index["cities"] == city)[:12]
    if len(indices) < 2:
        return point, -np.inf, np.array([], dtype=int)
    coordinate = np.stack((index["latitudes"][indices], index["longitudes"][indices]), axis=1)
    scale = np.array([111195., 111195. * np.cos(np.radians(point[0]))])
    tree = cKDTree(coordinate * scale)
    weights = np.exp(18 * (scores[indices] - scores[indices].max()))
    groups = tree.query_ball_point(coordinate * scale, radius)
    masses = np.array([weights[group].sum() if len(group) >= 2 else 0. for group in groups])
    group = groups[int(np.argmax(masses))]
    if len(group) < 2:
        return point, -np.inf, np.array([], dtype=int)
    return np.average(coordinate[group], axis=0, weights=weights[group]), float(scores[indices[group]].max()), indices[group]


class Coverage25Refinement:
    def __init__(self, path=RELEASE):
        with np.load(path, allow_pickle=False) as saved:
            self.settings = json.loads(saved["settings"].item())
            self.index = {key: saved[key] for key in saved.files if key != "settings"}

    def refine(self, embedding, mean, point, city, *, score=None):
        radius, threshold, votes, cap, fraction = self.settings
        if score is None:
            score = describe_scores(embedding, mean, self.index)
        candidate, similarity, matched = summarize_point(self.index, score, city, point, radius)
        if similarity < threshold or len(matched) < votes or haversine_m(*point, *candidate) > cap:
            return None
        return point + (candidate - point) * fraction, sequence_matches(self.index, matched), set(self.index["sequence_ids"][matched])
