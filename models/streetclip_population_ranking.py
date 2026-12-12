"""Reconsider the city when two StreetCLIP prompts support an alternative."""
from dataclasses import replace

from models.streetclip_geographic_city import CITY_RANKING_SETTINGS


def evidence(ranker, query, location):
    if (location.method or location.regional_retrieval or location.text_evidence
            or len(location.reference_alternatives) >= 2):
        return None
    places, indices, population = ranker.context(location.country)
    if location.city not in indices:
        return None
    bare, caption = ranker.evidence(query, location.country)
    return places, indices[location.city], population, bare[0], caption[0]


def rank(location, signal, *, population_weight, visual_margin, prompt_margin):
    if signal is None:
        return location
    places, current, population, bare, caption = signal
    fraction = CITY_RANKING_SETTINGS["caption"]
    visual = (1 - fraction) * bare + fraction * caption
    candidate = int((visual + population_weight * population).argmax())
    if (candidate == current or visual[candidate] - visual[current] < visual_margin
            or min(bare[candidate] - bare[current], caption[candidate] - caption[current]) < prompt_margin):
        return location
    place = places[candidate]
    chosen = f"{place.city}, {location.country}"
    previous = f"{location.city}, {location.country}"
    options = dict.fromkeys((*location.reference_alternatives, previous, *location.alternatives))
    alternatives = tuple(option for option in options if option != chosen)[:2]
    return replace(location, city=place.city, latitude=place.latitude, longitude=place.longitude,
                   alternatives=alternatives,
                   reference_alternatives=tuple(x for x in alternatives if x in location.reference_alternatives))
