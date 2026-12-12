import numpy as np
import torch

from dataset_builder.dinov2_vlad_retrieval import haversine_m
from models.belarus_v2 import INDEX_FIELDS
from models.dense_belarus import RELEASE as DENSE, nearby_candidates
from models.finetuned_retrieval import (
    LearnedBelarusGeolocator, RELEASE as BASE, base_city_margin, estimate_dense, learned_city, score_geometry,
)
from models.learned_belarus import GeoDescriptor, encode_index
from models.repeat_drives import GALLERY, digest, geometry_update, shortlist
from utils import Location, sequence_matches


class ContinuationGeolocator(LearnedBelarusGeolocator):
    def __init__(self, settings, checkpoint):
        super().__init__()
        archive = torch.load(checkpoint, map_location="cpu", weights_only=True)
        expected = {DENSE.name: digest(DENSE), BASE.name: digest(BASE)}
        if settings["arm"] == "expanded":
            expected[GALLERY.name] = digest(GALLERY)
        if archive["epoch"] != settings["epoch"] or any(
                archive["source"].get(key) != value for key, value in expected.items()):
            raise ValueError("Чекпойнт продолжения рассчитан на другой каталог.")
        self.continuation = settings
        self.first_new = len(self.metric_reference)
        self.extended = self.dense
        self.extended_learned = self.metric_reference
        if settings["arm"] == "expanded":
            with np.load(GALLERY, allow_pickle=False) as data:
                self.extended = {key: np.concatenate((self.dense[key], data[key])) for key in INDEX_FIELDS}
                self.extended_learned = np.concatenate((self.metric_reference, data["learned"]))
            self.dense = {key: values[:self.first_new] for key, values in self.extended.items()}
        self.continued_metric = GeoDescriptor()
        self.continued_metric.load_state_dict(archive["model"])
        self.continued_reference = encode_index(self.continued_metric, self.extended)[0]

    def extend_unverified(self, vlad, mean, vector, query, city, point, candidates, evidence):
        config = self.metric_config
        selection = self.continuation
        raw = 0.65 * (self.extended["embeddings"] @ vlad) + 0.35 * (self.extended["means"] @ mean)
        original_learned = self.extended_learned @ vector
        scores = (1 - config["metric_weight"]) * raw + config["metric_weight"] * original_learned
        where = None
        proposed_city = city
        if selection["arm"] == "expanded":
            added = shortlist(self.extended, self.first_new, raw, scores)
            support = score_geometry(self.extended, query, added, self.geometry_pool)
            exact = geometry_update(self.extended, self.first_new, np.concatenate((candidates, added)),
                                    np.concatenate((evidence, support)), 16.0, 4.0)
            if exact is not None:
                proposed_city, where, confirmed = exact
                neighbor = nearby_candidates(self.extended, scores, self.extended["cities"] == proposed_city)
                ranked = np.concatenate((confirmed, neighbor))
        if where is None:
            inputs = torch.from_numpy(vlad), torch.from_numpy(mean)
            with torch.inference_mode():
                vector, logits, _ = self.continued_metric(*inputs)
                if selection["switch_city"]:
                    portion = selection["weight"] / config["metric_weight"]
                    if portion < 1:
                        _, original_logits, _ = self.metric(*inputs)
                        logits = portion * logits + (1 - portion) * original_logits
                    proposed_city = str(learned_city(base_city_margin(vlad, mean, self.base), logits.numpy(), config["city_weight"]))
            scores += selection["weight"] * (self.continued_reference @ vector.numpy() - original_learned)
            where, ranked = estimate_dense(self.extended, scores, proposed_city, config)
        if proposed_city == city and haversine_m(*point, *where) > selection["cap"]:
            return None
        return Location(proposed_city, "Belarus", float(where[0]), float(where[1]),
                        matches=sequence_matches(self.extended, ranked))
