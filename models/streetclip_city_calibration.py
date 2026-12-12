"""Recalibrate city scores from the existing StreetCLIP embeddings."""
from dataclasses import replace


def city_evidence(model, query, country, background):
    features = model.names_features(country)
    captions = model.city_features(country)
    return (
        (query @ features.T)[0] * model.logit_scale,
        (query @ captions.T)[0] * model.logit_scale,
        (background @ features.T) * model.logit_scale,
        (background @ captions.T) * model.logit_scale,
    )


def rerank_city(location, places, evidence, caption_weight, background_weight, margin):
    if location.method or location.regional_retrieval or len(places) < 2:
        return location
    names = tuple(places)
    bare, caption, bare_background, caption_background = evidence
    scores = ((bare - background_weight * bare_background) * (1 - caption_weight)
              + (caption - background_weight * caption_background) * caption_weight)
    candidate = int(scores.argmax())
    if names[candidate] == location.city or scores[candidate] - scores[names.index(location.city)] < margin:
        return location
    place = places[names[candidate]]
    label = f"{place.city}, {place.country}"
    alternatives = dict.fromkeys((f"{location.city}, {location.country}", *location.alternatives))
    alternatives.pop(label, None)
    return replace(place, alternatives=tuple(alternatives)[:2])
