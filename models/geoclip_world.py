"""Use the published GeoCLIP image and location encoders with the WorldCities catalogue."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize

from utils import DATASET

BACKBONE = DATASET / "geoclip_backbone"
REPORT = DATASET / "geoclip_world"
RELEASE = REPORT / "release.json"
SETTINGS = dict(country_weight=0.65, city_weight=0.65)


def guarded_prediction(current, geographic, combined):
    """Keep the former answer unless the geographic model supports the same new city."""
    if current.method or current.country == "Belarus":
        return current
    pair = combined.city, combined.country
    if pair != (geographic.city, geographic.country) or pair == (current.city, current.country):
        return current
    alternatives = tuple(dict.fromkeys((f"{current.city}, {current.country}", *current.alternatives)))
    alternatives = tuple(option for option in alternatives if option != f"{combined.city}, {combined.country}")
    return replace(combined, alternatives=alternatives[:2])


class GeoCLIPWorld:
    def __init__(self, catalog):
        from geoclip.model.location_encoder import LocationEncoder
        from geoclip.model.misc import file_dir
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

        weights = Path(file_dir) / "weights"
        self.encoder = CLIPVisionModelWithProjection.from_pretrained(
            BACKBONE, local_files_only=True, use_safetensors=True).eval()
        self.processor = CLIPImageProcessor.from_pretrained(BACKBONE, local_files_only=True)
        self.projection = nn.Sequential(nn.Linear(768, 768), nn.ReLU(), nn.Linear(768, 512))
        self.projection.load_state_dict(torch.load(weights / "image_encoder_mlp_weights.pth",
                                                  map_location="cpu", weights_only=True))
        self.projection.eval()
        location_encoder = LocationEncoder(from_pretrained=False).eval()
        location_encoder.load_state_dict(torch.load(weights / "location_encoder_weights.pth",
                                                    map_location="cpu", weights_only=True))
        self.logit_scale = torch.load(weights / "logit_scale_weights.pth", map_location="cpu", weights_only=True).exp()
        self.places = tuple(place for cities in catalog.values() for place in cities.values())
        start = 0
        self.groups = {}
        for country, cities in catalog.items():
            end = start + len(cities)
            self.groups[country] = slice(start, end)
            start = end
        coordinates = torch.tensor([(place.latitude, place.longitude) for place in self.places], dtype=torch.float32)
        with torch.inference_mode():
            self.geometry = normalize(location_encoder(coordinates), dim=-1)

    @torch.inference_mode()
    def describe(self, images):
        pixels = self.processor(images=images, return_tensors="pt")["pixel_values"]
        return normalize(self.projection(self.encoder(pixel_values=pixels).image_embeds), dim=-1)

    @torch.inference_mode()
    def score(self, features):
        return ((features @ self.geometry.T) * self.logit_scale).numpy()

    def strongest(self, evidence):
        return self.places[int(evidence.argmax())]

    def rank(self, streetclip, query, evidence, country_weight, city_weight):
        from models.streetclip_semantics import script_country_scores

        with torch.inference_mode():
            text = script_country_scores(streetclip, query, streetclip.country_features, streetclip.countries)
            geography = torch.tensor([evidence[self.groups[country]].max() for country in streetclip.countries])
            # Use the same country list for all images, then combine the two model scores.
            countries = text.clamp_min(1e-12).log() + country_weight * geography
            pool = countries.topk(min(3, len(countries))).indices
            options = []
            for idx in pool:
                country = streetclip.countries[int(idx)]
                locs = self.groups[country]
                similarity = ((query @ streetclip.names_features(country).T)[0] * streetclip.logit_scale)
                city_scores = similarity + city_weight * torch.from_numpy(evidence[locs])
                city_scores = city_scores.log_softmax(0) + countries[idx]
                for city_id in city_scores.topk(min(3, len(city_scores))).indices:
                    options.append((int(idx), float(city_scores[city_id]), self.places[locs.start + int(city_id)]))
            options.sort(key=lambda option: (option[0] != int(pool[0]), -option[1]))
            primary = options[0][2]
            suggestions = tuple(f"{place.city}, {place.country}" for _, _, place in options[1:3])
            return replace(primary, alternatives=suggestions)
