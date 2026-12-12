"""Use scene prompts with the existing StreetCLIP encoder."""
from dataclasses import replace
from functools import cached_property, lru_cache

import numpy as np
import torch
from torch.nn.functional import normalize

COUNTRY_PROMPTS = ("A photograph taken in {}.", "A street-level photograph taken in {}.",
                   "An outdoor photograph showing a place in {}.")


class ContextualStreetCLIP:
    def __init__(self, encoder):
        self.encoder = encoder
        self.city_context = lru_cache(maxsize=240)(self._city_context)

    @cached_property
    @torch.inference_mode()
    def country_context(self):
        encoder = self.encoder
        template = torch.stack([encoder.encode_text([pattern.format(country) for country in encoder.countries])
                                for pattern in COUNTRY_PROMPTS])
        return normalize(template.mean(0), dim=-1)

    def _city_context(self, country):
        encoder = self.encoder
        street = encoder.encode_text([f"A street-level photograph taken in {city}, {country}."
                                      for city in encoder.catalog[country]])
        return normalize(encoder.city_features(country) + street, dim=-1)

    @torch.inference_mode()
    def country_scores(self, query):
        encoder = self.encoder
        plain, scene = ((query @ features.T) * encoder.logit_scale
                        for features in (encoder.country_features, self.country_context))
        return plain.numpy(), scene.numpy()

    @torch.inference_mode()
    def select_new(self, query, plain, scene, country_weight, city_weight, margin):
        encoder = self.encoder
        weights = (1 - country_weight) * plain + country_weight * scene
        best, runner_up = np.argsort(weights)[-2:][::-1]
        # A change in country requires both the scene prompts and the averaged ranking.
        if best != int(scene.argmax()) or weights[best] - weights[runner_up] < margin:
            return None
        country = encoder.countries[best]
        city_names = tuple(encoder.catalog[country])
        if city_weight:
            features = (1 - city_weight) * encoder.names_features(country) + city_weight * self.city_context(country)
        else:
            features = encoder.names_features(country)
        city_id = int((query @ features.T).argmax())
        return encoder.catalog[country][city_names[city_id]]

    def rank(self, query, baseline, settings, country_scores=None):
        if baseline.method or baseline.country == "Belarus":
            return baseline
        if country_scores is None:
            plain, scene = self.country_scores(query)
            country_scores = plain[0], scene[0]
        candidate = self.select_new(query, *country_scores, **settings)
        if candidate is None or (baseline.city, baseline.country) == (candidate.city, candidate.country):
            return baseline
        label = f"{candidate.city}, {candidate.country}"
        alternatives = dict.fromkeys((f"{baseline.city}, {baseline.country}", *baseline.alternatives))
        alternatives.pop(label, None)
        return replace(candidate, alternatives=tuple(alternatives)[:2])
