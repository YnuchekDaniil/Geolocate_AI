"""Reconcile uncertain country scores with calibrated StreetCLIP city evidence."""
from dataclasses import replace
import json

import numpy as np
import torch

from models.streetclip_geographic_city import CITY_RANKING_SETTINGS
from models.streetclip_semantics import script_country_scores
from utils import DATASET

RELEASE = DATASET / "streetclip_country_ranking_v1" / "release.npz"


def load_country_ranking(encoder):
    if not RELEASE.is_file():
        return None
    with np.load(RELEASE, allow_pickle=False) as data:
        background = torch.from_numpy(data["background"])[None]
        settings = json.loads(data["settings"].item())
    return CountryRanking(encoder, background), settings


class CountryRanking:
    def __init__(self, encoder, background):
        self.encoder = encoder
        self.background = background

    def evidence(self, query, location, *, max_lead=float("inf")):
        model = self.encoder
        country_logits = script_country_scores(model, query, model.legacy_features, model.legacy_countries).log()
        shortlist = country_logits.topk(min(3, len(model.legacy_countries))).indices
        countries = [model.legacy_countries[int(index)] for index in shortlist]
        shortlisted_logits = country_logits[shortlist]
        if (len(countries) < 2 or location.country != countries[0]
                or float(shortlisted_logits[0] - shortlisted_logits[1]) > max_lead):
            return None
        bias = (self.background @ model.legacy_features[shortlist].T)[0] * model.logit_scale
        ranking = model.geographic_city_ranking
        picks, support, first_city_lead = [], [], 0.0
        for country in countries:
            places = tuple(model.catalog[country].values())
            text = ranking.evidence(query, country)
            settings = CITY_RANKING_SETTINGS
            scores = ranking.logits(country, text, settings["population"], settings["radius"], settings["caption"])[0]
            i = int(scores.argmax())
            if not picks:
                ranking_scores = np.sort(scores)
                first_city_lead = float(ranking_scores[-1] - ranking_scores[-2]) if len(scores) >= 2 else np.inf
            picks.append(places[i])
            support.append(scores[i])
        return picks, shortlisted_logits.numpy(), bias.numpy(), np.array(support), first_city_lead

    @staticmethod
    def rank(location, evidence, *, city_weight, centering, margin, max_lead,
             require_alternative=False, max_city_lead=float("inf")):
        if evidence is None or location.method or location.regional_retrieval:
            return location
        places, raw, bias, support, first_city_lead = evidence
        if len(places) < 2 or raw[0] - raw[1] > max_lead or first_city_lead > max_city_lead:
            return location
        scores = raw - centering * bias + city_weight * support
        choice = int(scores.argmax())
        if choice == 0 or scores[choice] - scores[0] < margin:
            return location
        candidate = places[choice]
        selected = f"{candidate.city}, {candidate.country}"
        if require_alternative and not any(
            name.rsplit(", ", 1)[-1] == candidate.country for name in location.alternatives
        ):
            return location
        alternatives = dict.fromkeys((f"{location.city}, {location.country}", *location.alternatives))
        alternatives.pop(selected, None)
        return replace(candidate, alternatives=tuple(alternatives)[:2],
                       reference_alternatives=tuple(option for option in tuple(alternatives)[:2]
                                                    if option in location.reference_alternatives))
