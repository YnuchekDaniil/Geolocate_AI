"""Reorder global alternatives without changing the first location."""
import json
from dataclasses import replace

import numpy as np

from models.streetclip_geographic_city import CITY_RANKING_SETTINGS, pairwise_km
from models.streetclip_semantics import script_country_scores
from utils import DATASET

RELEASE = DATASET / "streetclip_alternatives_v1" / "release.json"


def load_settings():
    if not RELEASE.is_file():
        return None
    with RELEASE.open(encoding="utf-8") as file:
        return json.load(file)


def place_label(place):
    return f"{place.city}, {place.country}"


def resolve(model, label):
    city, _, country = label.rpartition(", ")
    return model.catalog.get(country, {}).get(city)


class AlternativeRanking:
    def __init__(self, encoder):
        self.encoder = encoder

    def evidence(self, query, location):
        if location.method or location.regional_retrieval:
            return None
        model = self.encoder
        country_names = model.countries
        logits = script_country_scores(model, query, model.country_features, country_names).log().numpy()
        shortlist = np.argsort(-logits, kind="stable")[:3]
        previous = set(location.alternatives)
        old_places = [place for label in location.alternatives if (place := resolve(model, label)) is not None]
        nations = dict.fromkeys((location.country, *(country_names[i] for i in shortlist),
                                 *(place.country for place in old_places)))
        options = [location]
        signals = [[float(logits[country_names.index(location.country)]), 0., 0., 0.]]
        ranking = model.geographic_city_ranking
        settings = CITY_RANKING_SETTINGS
        for country in nations:
            place_index = model.catalog[country]
            places = tuple(place_index.values())
            text = ranking.evidence(query, country)
            scores = ranking.logits(country, text, settings["population"], settings["radius"], settings["caption"])[0]
            shifted = scores - scores.max()
            normalized = shifted - np.log(np.exp(shifted).sum())
            candidates = dict.fromkeys([places[i].city for i in np.argsort(-scores, kind="stable")[:4]])
            candidates.update({place.city: None for place in old_places if place.country == country})
            city_indices = ranking.context(country)[1]
            for name in candidates:
                place = place_index[name]
                if place.city == location.city and place.country == location.country:
                    continue
                label = place_label(place)
                i = city_indices[name]
                options.append(place)
                signals.append([float(logits[country_names.index(country)]), shifted[i], normalized[i],
                                1. if label in previous else 0.])
        return options, np.array(signals), pairwise_km(options)

    @staticmethod
    def rank(location, evidence, *, city_weight, normalize, keep, distance_penalty, protect=False, keep_first=False):
        if evidence is None:
            return location
        places, scores, distance = evidence
        country, raw, conditional, previous = scores.T
        base = country + city_weight * ((1 - normalize) * raw + normalize * conditional) + keep * previous
        base[0] = -np.inf
        chosen = [0]
        if protect:
            preserved = set(location.reference_alternatives)
            if keep_first and location.alternatives:
                preserved.add(location.alternatives[0])
            by_label = {place_label(place): i for i, place in enumerate(places)}
            for label in location.alternatives:
                if label in preserved and label in by_label and by_label[label] not in chosen:
                    i = by_label[label]
                    chosen.append(i)
                    base[i] = -np.inf
        while len(chosen) < min(3, len(places)):
            closest = distance[:, chosen].min(axis=1)
            utility = base - distance_penalty * np.maximum(0, 1 - closest / 120)
            i = int(utility.argmax())
            chosen.append(i)
            base[i] = -np.inf
        return replace(location, alternatives=tuple(place_label(places[i]) for i in chosen[1:]))
