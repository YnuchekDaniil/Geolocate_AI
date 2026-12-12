import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from models.belarus_v2 import CITIES, RELEASE as BASE_RELEASE, visual_kernel
from models.dense_belarus import nearby_candidates, distance_matrix_m, refine_location
from utils import DATASET, ROOT

WORK = DATASET / "belarus_finetuning_v1"
RELEASE = WORK / "learned_index.npz"


def base_city_margin(vlad, mean, base):
    cfg = base["config"]
    similarities = (1 - cfg["city_blend"]) * (vlad @ base["vlad"].T) + cfg["city_blend"] * (mean @ base["mean"].T)
    return visual_kernel(similarities) @ base["weights"] + base["bias"] - cfg["city_threshold"]


def read_classifier():
    with np.load(BASE_RELEASE, allow_pickle=False) as data:
        return {
            "config": json.loads(str(data["configuration"].item())),
            "vlad": data["embeddings"], "mean": data["means"],
            "weights": data["city_weights"], "bias": float(data["city_bias"].item()),
        }


def learned_city(margin, logits, weight):
    return np.asarray(CITIES)[(margin + weight * np.tanh((logits[..., 1] - logits[..., 0]) / 2) >= 0).astype(int)]


def estimate_dense(index, scores, city, config):
    ranked = nearby_candidates(index, scores, index["cities"] == city)
    points = np.column_stack((index["latitudes"][ranked], index["longitudes"][ranked]))
    coordinates = refine_location(points, scores[ranked], distance_matrix_m(points), (0, 0), config)
    return coordinates, ranked


def geometry_candidates(index, raw, mixed, city, local_rank):
    ranked_raw = np.argsort(-raw)[:36]
    ranked_learned = np.argsort(-mixed)[:32]
    mask = index["cities"] == city
    preferred = nearby_candidates(index, raw, mask)[:12]
    alternate = nearby_candidates(index, raw, ~mask)[:12]
    return np.array(list(dict.fromkeys(np.concatenate((ranked_raw, ranked_learned, preferred, alternate, local_rank)))))


def score_geometry(index, query_features, candidates, pool=None):
    from models.belarus_geometry import geometric_support, reference_features

    def evaluate(i):
        ref = reference_features(str(index["image_ids"][i]), ROOT / str(index["paths"][i]))
        return geometric_support(query_features, ref)

    if pool is None:
        return np.array(list(map(evaluate, candidates)))
    return np.array(list(pool.map(evaluate, candidates)))


def verified_position(index, candidates, support, threshold, margin):
    order = np.argsort(-support)
    if not len(order) or support[order[0]] < threshold:
        return None
    coordinates = np.column_stack((index["latitudes"][candidates], index["longitudes"][candidates]))
    distances = distance_matrix_m(coordinates)[order[0]]
    rival = support[distances > 300].max(initial=0)
    if support[order[0]] < rival + margin:
        return None
    close = order[(distances[order] <= 150) & (support[order] >= threshold)]
    point = np.average(coordinates[close], axis=0, weights=support[close] ** 2)
    city = str(index["cities"][candidates[order[0]]])
    return city, point, candidates[close]


def independent_street_match(image, index, result, threshold):
    if result is None:
        return False
    if os.getenv("GEOLOCATE_CLEAN_GEOMETRY", "1") == "0":
        return True
    from models.belarus_geometry import street_support

    return street_support(image, (ROOT / str(index["paths"][row]) for row in result[2]), threshold)


def load_state(model, artifact):
    import torch

    model.load_state_dict({name: torch.from_numpy(artifact[f"model.{name}"]) for name in model.state_dict()})
    return model.eval()

from models.dense_belarus import DenseBelarusGeolocator, RELEASE as DENSE_RELEASE


class LearnedBelarusGeolocator(DenseBelarusGeolocator):
    def __init__(self):
        import cv2

        from models.learned_belarus import GeoDescriptor
        from models.local_words import LocalWords

        super().__init__()
        cv2.setNumThreads(1)
        with np.load(RELEASE, allow_pickle=False) as data:
            with DENSE_RELEASE.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            if str(data["dense_sha256"].item()) != digest:
                raise ValueError("Дообученная модель рассчитана на другую версию плотного индекса.")
            self.metric = load_state(GeoDescriptor(), data)
            self.metric_reference = data["learned_reference"]
            self.metric_config = json.loads(str(data["configuration"].item()))
        self.base = {
            "config": self.config, "vlad": self.index["embeddings"], "mean": self.index["means"],
            "weights": self.city_weights, "bias": self.city_bias,
        }
        self.words = LocalWords(self.dense["image_ids"])
        self.geometry_pool = ThreadPoolExecutor(max_workers=4)

    def locate(self, image, city_hint=None):
        from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
        from models.belarus_v2 import normalized_mean

        patches = self.patch_features(image)[0]
        vlad = aggregate_vlad(patches, self.centers)
        mean = normalized_mean(patches)
        return self.locate_encoded(image, vlad, mean, city_hint)

    def locate_encoded(self, image, vlad, mean, city_hint=None):
        import torch

        from models.belarus_geometry import local_features
        from utils import Location, sequence_matches

        with torch.inference_mode():
            vector, logits, _ = self.metric(torch.from_numpy(vlad), torch.from_numpy(mean))
        config = self.metric_config
        city = city_hint
        if city is None:
            margin = base_city_margin(vlad, mean, self.base)
            city = str(learned_city(margin, logits.numpy(), config["city_weight"]))
        raw = 0.65 * (self.dense["embeddings"] @ vlad) + 0.35 * (self.dense["means"] @ mean)
        scores = (1 - config["metric_weight"]) * raw + config["metric_weight"] * (self.metric_reference @ vector.numpy())
        point, ranked = estimate_dense(self.dense, scores, city, config)
        query = local_features(image)
        candidates = geometry_candidates(self.dense, raw, scores, city, self.words.rank(query[1]))
        if city_hint is not None:
            candidates = candidates[self.dense["cities"][candidates] == city_hint]
        evidence = score_geometry(self.dense, query, candidates, self.geometry_pool)
        verified = verified_position(self.dense, candidates, evidence, config["threshold"], config["margin"])
        if not independent_street_match(image, self.dense, verified, config["threshold"]):
            verified = None
        if verified is not None:
            city, point, confirmed = verified
            city_ranked = nearby_candidates(self.dense, scores, self.dense["cities"] == city)
            ranked = {}
            for idx in np.concatenate((confirmed, city_ranked)):
                ranked.setdefault(self.dense["sequence_ids"][idx], idx)
            ranked = ranked.values()
        else:
            extension = self.rerank_unverified(image, vlad, mean, vector.numpy(), query, city, point, candidates, evidence, city_hint)
            if extension is not None and (city_hint is None or extension.city == city_hint):
                return extension
        return Location(city, "Belarus", float(point[0]), float(point[1]), matches=sequence_matches(self.dense, ranked),
                        geometrically_verified=verified is not None)

    def rerank_unverified(self, image, vlad, mean, vector, query, city, point, candidates, evidence, city_hint):
        return self.extend_unverified(vlad, mean, vector, query, city, point, candidates, evidence)

    def extend_unverified(self, vlad, mean, vector, query, city, point, candidates, evidence):
        return None
