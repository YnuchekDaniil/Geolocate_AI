import json

import numpy as np

from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
from dataset_builder.dinov2_vlad_retrieval import unique_sequence_ranking
from models.geolocator import LocalGeolocator
from utils import DATASET, Location, sequence_matches

RELEASE = DATASET / "expansion_v2" / "belarus_v2.npz"
CITIES = ("Grodno", "Minsk")
INDEX_FIELDS = (
    "image_ids", "sequence_ids", "cities", "latitudes", "longitudes",
    "grid_cells", "spatial_blocks", "paths", "embeddings", "means",
)


def normalized_mean(patches):
    pooled = patches.mean(axis=-2)
    return pooled / np.linalg.norm(pooled, axis=-1, keepdims=True)


def visual_scores(vlad_scores, mean_scores, blend):
    return (1 - blend) * vlad_scores + blend * mean_scores


def visual_kernel(similarities):
    return np.square((1 + similarities) * 0.5)


def neighbor_point(similarities, sequence_ids, coordinates, count, temperature):
    ranked = unique_sequence_ranking(similarities, sequence_ids)[:count]
    weights = np.exp((similarities[ranked] - similarities[ranked[0]]) / temperature)
    return np.average(coordinates[ranked], weights=weights, axis=0)


def estimate_point(scores, kernel, index, city_mask, config, ridge_weights, origin):
    coordinates = np.column_stack((index["latitudes"][city_mask], index["longitudes"][city_mask]))
    ridge_point = origin + kernel[city_mask] @ ridge_weights[city_mask]
    ridge_point = np.clip(ridge_point, coordinates.min(axis=0), coordinates.max(axis=0))
    if config["ridge_fraction"] == 1:
        return ridge_point
    neighbors = neighbor_point(
        scores[city_mask], index["sequence_ids"][city_mask], coordinates,
        config["neighbors"], config["temperature"],
    )
    return config["ridge_fraction"] * ridge_point + (1 - config["ridge_fraction"]) * neighbors


class BelarusGeolocator(LocalGeolocator):
    def __init__(self, release=RELEASE):
        with np.load(release, allow_pickle=False) as data:
            self.config = json.loads(str(data["configuration"].item()))
            self.index = {field: data[field] for field in INDEX_FIELDS}
            self.city_weights = data["city_weights"]
            self.city_bias = float(data["city_bias"].item())
            self.ridge_weights = data["ridge_weights"]
            self.origins = data["origins"]
        indexed = len(self.index["image_ids"])
        if not indexed or (
            self.index["embeddings"].shape != (indexed, 12288)
            or self.index["means"].shape != (indexed, 384)
            or self.city_weights.shape != (indexed,)
            or self.ridge_weights.shape != (indexed, 2)
            or self.origins.shape != (len(CITIES), 2)
            or not all(len(values) == indexed for values in self.index.values())
            or set(self.index["cities"]) != set(CITIES)
        ):
            raise ValueError("Некорректный индекс локальной модели Беларуси.")
        self.centers, self.model, self.processor = self.load_encoder(self.config["vocabulary_sha256"])
        self.city_masks = {city: self.index["cities"] == city for city in CITIES}

    def predict_vectors(self, vlad, mean, city_hint=None):
        vlad_scores = self.index["embeddings"] @ vlad
        mean_scores = self.index["means"] @ mean
        if city_hint is None:
            scores = visual_scores(vlad_scores, mean_scores, self.config["city_blend"])
            decision = visual_kernel(scores) @ self.city_weights + self.city_bias
            city_number = int(decision >= self.config["city_threshold"])
        else:
            city_number = CITIES.index(city_hint)
        city = CITIES[city_number]
        mask = self.city_masks[city]
        scores = visual_scores(vlad_scores, mean_scores, self.config["location_blend"])
        point = estimate_point(
            scores, visual_kernel(scores), self.index, mask, self.config,
            self.ridge_weights, self.origins[city_number],
        )
        return city, point, scores

    def locate(self, image, city_hint=None):
        patches = self.patch_features(image)[0]
        city, (lat, lon), scores = self.predict_vectors(
            aggregate_vlad(patches, self.centers), normalized_mean(patches), city_hint
        )
        mask = self.city_masks[city]
        selected = np.flatnonzero(mask)
        ranked = unique_sequence_ranking(scores[mask], self.index["sequence_ids"][mask])
        return Location(city, "Belarus", float(lat), float(lon), matches=sequence_matches(self.index, selected[ranked]))
