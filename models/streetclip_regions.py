"""Rank administrative regions in the selected country using StreetCLIP evidence."""
import json
from dataclasses import replace
from functools import lru_cache

import numpy as np

from models.streetclip_geographic_city import CITY_RANKING_SETTINGS
from utils import DATASET

RELEASE = DATASET / "streetclip_regions_v1" / "release.json"


def load_settings():
    if not RELEASE.is_file():
        return None
    with RELEASE.open(encoding="utf-8") as file:
        return json.load(file)


class RegionRanking:
    def __init__(self, encoder):
        self.encoder = encoder
        self.regions = lru_cache(maxsize=64)(self._regions)

    def _regions(self, country):
        catalog = tuple(self.encoder.catalog[country].values())
        regions = tuple(dict.fromkeys(place.region for place in catalog if place.region))
        groups = [np.flatnonzero([place.region == region for place in catalog]) for region in regions]
        if len(regions) < 2:
            return regions, groups, None
        features = self.encoder.encode_text([f"A photo taken in {region}, {country}." for region in regions])
        return regions, groups, features

    def evidence(self, query, location):
        if location.method or location.regional_retrieval or location.text_evidence:
            return None
        country = location.country
        regions, groups, features = self.regions(country)
        if features is None:
            return None
        ranking = self.encoder.geographic_city_ranking
        settings = CITY_RANKING_SETTINGS
        city_evidence = ranking.evidence(query, country)
        city = ranking.logits(country, city_evidence, settings["population"],
                              settings["radius"], settings["caption"])[0]
        selected = ranking.context(country)[1][location.city]
        gap = float(city[selected] - np.delete(city, selected).max()) if len(city) > 1 else np.inf
        region = (query @ features.T)[0].numpy() * self.encoder.logit_scale
        return regions, groups, region - region.max(), city - city.max(), gap

    @staticmethod
    def rank(location, evidence, *, temperature, density, direct_weight, margin, max_city_lead):
        if evidence is None:
            return location
        regions, groups, region, city, gap = evidence
        if gap > max_city_lead:
            return location
        masses = [np.exp(np.sort(city[g])[-4:] / temperature).sum() / min(len(g), 4) ** density for g in groups]
        pooled = temperature * np.log(np.maximum(masses, 1e-12))
        scores = pooled + direct_weight * region
        best, rival = np.argsort(-scores, kind="stable")[:2]
        if regions[best] == location.region or scores[best] - scores[rival] < margin:
            return location
        return replace(location, region_estimate=regions[best])
