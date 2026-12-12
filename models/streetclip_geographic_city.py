"""Reconcile nearby city candidates from the existing StreetCLIP scores."""
from dataclasses import replace
from functools import lru_cache

import numpy as np

# Selected on 48 street images from cities outside the frozen comparison.
CITY_RANKING_SETTINGS = dict(population=0.6, radius=0, caption=0.28, margin=0.12)


def pairwise_km(places):
    points = np.radians([(loc.latitude, loc.longitude) for loc in places])
    latitude, longitude = points.T
    dy = latitude[:, None] - latitude
    dx = longitude[:, None] - longitude
    haversine = np.sin(dy / 2) ** 2 + np.cos(latitude[:, None]) * np.cos(latitude) * np.sin(dx / 2) ** 2
    return 12742.0 * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))


class GeographicCityRanking:
    def __init__(self, encoder):
        self.encoder = encoder
        self.context = lru_cache(maxsize=64)(self._context)
        self.kernel = lru_cache(maxsize=96)(self._kernel)

    def _context(self, country):
        places = tuple(self.encoder.catalog[country].values())
        index = {loc.city: i for i, loc in enumerate(places)}
        population = np.log(np.maximum(100_000, [getattr(loc, "population", 0) for loc in places]))
        return places, index, population - population.max()

    def _kernel(self, country, radius):
        distances = pairwise_km(self.context(country)[0])
        weights = np.maximum(0, 1 - distances / radius)
        return weights / np.sqrt(weights.sum(axis=1, keepdims=True))

    def evidence(self, queries, country, *, captions=True):
        names = self.encoder.names_features(country)
        base = (queries @ names.T).cpu().numpy() * self.encoder.logit_scale
        if not captions:
            return base, None
        descriptions = self.encoder.city_features(country)
        text = (queries @ descriptions.T).cpu().numpy() * self.encoder.logit_scale
        return base, text

    def logits(self, country, evidence, population_weight, radius, caption_weight):
        base, captions = evidence
        scores = (1 - caption_weight) * base + caption_weight * captions if caption_weight else base
        if radius:
            peak = scores.max(axis=-1, keepdims=True)
            support = np.exp(scores - peak) @ self.kernel(country, radius).T
            scores = .45 * scores + .55 * (np.log(np.maximum(support, 1e-12)) + peak)
        return scores + population_weight * self.context(country)[2]

    def select(self, country, original, evidence, settings):
        places, indices, _ = self.context(country)
        scores = self.logits(country, evidence, settings["population"], settings["radius"], settings["caption"])
        winner = int(scores.argmax())
        if scores[winner] - scores[indices[original]] < settings["margin"]:
            return places[indices[original]]
        return places[winner]

    def rank(self, query, location, settings):
        if location.method or location.regional_retrieval:
            return location
        country = location.country
        bare, caption = self.evidence(query, country, captions=bool(settings["caption"]))
        evidence = bare[0], None if caption is None else caption[0]
        candidate = self.select(country, location.city, evidence, settings)
        if candidate.city == location.city:
            return location
        previous = f"{location.city}, {country}"
        chosen = f"{candidate.city}, {country}"
        alternatives = tuple(option for option in dict.fromkeys((previous, *location.alternatives)) if option != chosen)
        return replace(candidate, alternatives=alternatives[:2],
                       reference_alternatives=tuple(option for option in alternatives[:2]
                                                    if option in location.reference_alternatives))
