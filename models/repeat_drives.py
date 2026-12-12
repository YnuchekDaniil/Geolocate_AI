import hashlib

import numpy as np
import torch

from dataset_builder.dinov2_vlad_retrieval import haversine_m
from models.belarus_v2 import INDEX_FIELDS
from models.dense_belarus import RELEASE as DENSE, nearby_candidates
from models.finetuned_retrieval import LearnedBelarusGeolocator, RELEASE as BASE, estimate_dense, score_geometry, verified_position
from models.verified_belarus import PairDescriptor, descriptors
from utils import DATASET, Location, sequence_matches

WORK = DATASET / "belarus_repeat_drives_v1"
GALLERY = WORK / "gallery.npz"
CANDIDATE = WORK / "candidate.pt"


def shortlist(index, first_new, raw, mixed):
    chosen = {}
    for scores in (raw, mixed):
        sequences = set()
        for i in np.argsort(-scores[first_new:], kind="stable") + first_new:
            sequence = index["sequence_ids"][i]
            if sequence in sequences:
                continue
            sequences.add(sequence)
            chosen[i] = None
            if len(sequences) == 22:
                break
    return np.asarray(list(chosen), dtype=int)


def geometry_update(index, first_new, rows, support, threshold, margin):
    result = verified_position(index, rows, support, threshold, margin)
    if result is not None and result[2][0] >= first_new:
        return result
    return None


def retrieval_update(index, scores, city, baseline, first_new, config):
    point, ranked = estimate_dense(index, scores, city, config)
    if not np.any(ranked[:config["neighbors"]] >= first_new):
        return None
    if haversine_m(*baseline, *point) > config["max_move"]:
        return None
    return point, ranked


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class RepeatDrivesGeolocator(LearnedBelarusGeolocator):
    def __init__(self, variant):
        super().__init__()
        checkpoint = torch.load(CANDIDATE, map_location="cpu", weights_only=True)
        if checkpoint["gallery_sha256"] != digest(GALLERY):
            raise ValueError("Чекпойнт рассчитан на другой каталог повторных проездов.")
        chosen = checkpoint["variants"][variant]
        self.repeat_config = chosen["config"]
        with np.load(GALLERY, allow_pickle=False) as data:
            if data["dense_sha256"].item() != digest(DENSE) or data["base_sha256"].item() != digest(BASE):
                raise ValueError("Повторные проезды рассчитаны на другую версию основного каталога.")
            self.expanded = {key: np.concatenate((self.dense[key], data[key])) for key in INDEX_FIELDS}
            self.repeat_metric = np.concatenate((self.metric_reference, data["learned"]))
        self.first_new = len(self.metric_reference)
        self.dense = {key: values[:self.first_new] for key, values in self.expanded.items()}
        self.adapter = None
        if self.repeat_config["adapter_epoch"]:
            self.adapter = PairDescriptor()
            self.adapter.load_state_dict(chosen["weights"])
            self.adapted_reference = descriptors(self.adapter, self.repeat_metric)

    def extend_unverified(self, vlad, mean, vector, query, city, point, candidates, evidence):
        config = self.repeat_config
        raw = 0.65 * (self.expanded["embeddings"] @ vlad) + 0.35 * (self.expanded["means"] @ mean)
        learned = self.repeat_metric @ vector
        mixed = (1 - config["metric_weight"]) * raw + config["metric_weight"] * learned
        additional = shortlist(self.expanded, self.first_new, raw, mixed)
        strength = score_geometry(self.expanded, query, additional, self.geometry_pool)
        verified = geometry_update(self.expanded, self.first_new, np.concatenate((candidates, additional)),
                                   np.concatenate((evidence, strength)), config["new_threshold"], config["new_margin"])
        if verified is not None:
            place, location, found = verified
            nearby = nearby_candidates(self.expanded, mixed, self.expanded["cities"] == place)
            ranked = {}
            for i in np.concatenate((found, nearby)):
                ranked.setdefault(self.expanded["sequence_ids"][i], i)
            return Location(place, "Belarus", float(location[0]), float(location[1]),
                            matches=sequence_matches(self.expanded, ranked.values()))
        if not config["max_move"]:
            return None
        if self.adapter is not None:
            adapted = self.adapted_reference @ descriptors(self.adapter, vector[None, :])[0]
            mixed += config["adapter_weight"] * (adapted - learned)
        alternate = retrieval_update(self.expanded, mixed, city, point, self.first_new, config)
        if alternate is None:
            return None
        location, ranked = alternate
        return Location(city, "Belarus", float(location[0]), float(location[1]),
                        matches=sequence_matches(self.expanded, ranked))
