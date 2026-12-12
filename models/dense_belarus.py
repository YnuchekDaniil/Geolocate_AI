import hashlib
import json

import numpy as np

from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
from models.belarus_v2 import BelarusGeolocator, CITIES, INDEX_FIELDS, RELEASE as BASE_RELEASE, normalized_mean, visual_scores
from utils import DATASET, Location, sequence_matches

RELEASE = DATASET / "city_coverage_v1" / "dense_index.npz"
MAX_NEIGHBORS = 40


def nearby_candidates(index, scores, city_mask):
    selected = np.flatnonzero(city_mask)
    ordered = selected[np.argsort(-scores[selected])]
    ranked = []
    seen = set()
    for row in ordered:
        seq = index["sequence_ids"][row]
        if seq not in seen:
            ranked.append(row)
            seen.add(seq)
        if len(ranked) == MAX_NEIGHBORS:
            break
    return np.asarray(ranked, dtype=int)


def distance_matrix_m(coords):
    mean_lat = np.radians(coords[:, 0].mean())
    meters = coords * [111195, 111195 * np.cos(mean_lat)]
    return np.linalg.norm(meters[:, None] - meters[None, :], axis=2)


def refine_location(coords, similarities, pair_distances, anchor, config):
    n = config["neighbors"]
    coords = coords[:n]
    similarities = similarities[:n]
    weights = np.exp((similarities - similarities[0]) / config["temperature"])
    if config["radius_m"]:
        proximity = pair_distances[:n, :n] <= config["radius_m"]
        center = int(np.argmax(proximity @ weights))
        weights *= proximity[center]
    location = np.average(coords, weights=weights, axis=0)
    if config["anchor_fraction"] == 0:
        return location
    return (1 - config["anchor_fraction"]) * location + config["anchor_fraction"] * anchor


class DenseBelarusGeolocator(BelarusGeolocator):
    def __init__(self, release=RELEASE):
        super().__init__()
        with np.load(release, allow_pickle=False) as data:
            if str(data["v2_sha256"].item()) != hashlib.sha256(BASE_RELEASE.read_bytes()).hexdigest():
                raise ValueError("Плотный индекс обучен для другой базовой модели.")
            self.dense = {field: data[field] for field in INDEX_FIELDS}
            self.dense_config = json.loads(str(data["retrieval_configuration"].item()))
        self.dense_masks = {city: self.dense["cities"] == city for city in CITIES}
        if any(not mask.any() for mask in self.dense_masks.values()):
            raise ValueError("В плотном индексе отсутствует один из городов.")

    def locate(self, image, city_hint=None):
        patches = self.patch_features(image)[0]
        vlad = aggregate_vlad(patches, self.centers)
        mean = normalized_mean(patches)
        city, anchor, _ = self.predict_vectors(vlad, mean, city_hint)
        config = self.dense_config
        scores = visual_scores(self.dense["embeddings"] @ vlad, self.dense["means"] @ mean, config["blend"])
        ranked = nearby_candidates(self.dense, scores, self.dense_masks[city])
        coords = np.column_stack((self.dense["latitudes"][ranked], self.dense["longitudes"][ranked]))
        point = refine_location(coords, scores[ranked], distance_matrix_m(coords), anchor, config)
        return Location(city, "Belarus", float(point[0]), float(point[1]), matches=sequence_matches(self.dense, ranked))
