"""Use StreetCLIP score margins to distinguish stronger and weaker answers."""
import json

import numpy as np

from models.streetclip_geographic_city import CITY_RANKING_SETTINGS
from models.streetclip_semantics import script_country_scores
from utils import DATASET

RELEASE = DATASET / "streetclip_support_v1" / "release.json"


def load_settings():
    if not RELEASE.is_file():
        return {}
    with RELEASE.open(encoding="utf-8") as file:
        return json.load(file)


def lead(scores, chosen):
    remaining = np.delete(scores, chosen)
    if not len(remaining):
        return -np.inf
    return float(scores[chosen] - remaining.max())


def score_margins(model, query, location):
    if location.method or location.regional_retrieval or location.text_evidence:
        return None
    countries = model.countries
    features = script_country_scores(model, query, model.country_features, countries)
    country = lead(features.log().numpy(), countries.index(location.country))
    geographic = model.geographic_city_ranking
    settings = CITY_RANKING_SETTINGS
    evidence = geographic.evidence(query, location.country)
    scores = geographic.logits(location.country, evidence, settings["population"],
                               settings["radius"], settings["caption"])[0]
    chosen = geographic.context(location.country)[1][location.city]
    city = lead(scores, chosen)
    return country, city


def classify(margins, settings):
    if margins is None:
        return {}
    country, city = margins
    evidence = {"country": (country,), "city": (country, city)}
    return {level: all(score >= threshold for score, threshold in zip(evidence[level], thresholds, strict=True))
            for level, thresholds in settings.items()}
