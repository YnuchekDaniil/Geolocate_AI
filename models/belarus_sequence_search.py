"""Use agreement between nearby photographs to localize the first frame."""
import json
import os
from dataclasses import replace
from functools import lru_cache

import numpy as np

from models.dense_belarus import distance_matrix_m
from utils import DATASET

RELEASE = DATASET / "belarus_sequence_search_v1" / "release.json"


def released_settings():
    if os.getenv("GEOLOCATE_BELARUS_SEQUENCE", "1") == "0":
        return {}
    return _published_settings()


@lru_cache(maxsize=1)
def _published_settings():
    if not RELEASE.is_file():
        return {}
    return json.loads(RELEASE.read_text(encoding="utf-8"))


class SequenceConsensus:
    def __init__(self, locations):
        self.locations = locations
        flattened = [(location.city, i, j, point)
                     for i, location in enumerate(locations)
                     for j, point in enumerate(((location.latitude, location.longitude), *location.alternative_areas))]
        self.cities = np.array([item[0] for item in flattened])
        self.frames = np.array([item[1] for item in flattened])
        self.priorities = np.array([item[2] for item in flattened])
        self.points = np.asarray([item[3] for item in flattened])
        self.distances = distance_matrix_m(self.points)
        self.same_city = self.cities[:, None] == self.cities
        self.certainty = np.array([locations[i].geometrically_verified for i in self.frames])

    def clusters(self, radius, alternative_weight):
        weights = np.where(self.priorities == 0, np.where(self.certainty, 1.65, 1.), alternative_weight)
        weights[self.frames == 0] *= 1.1
        kernel = np.maximum(0, 1 - (self.distances / radius) ** 2) * self.same_city
        similarity = kernel * weights
        indices = np.indices(similarity.shape)[1]
        votes, representatives = [], []
        for frame in range(len(self.locations)):
            best = np.argmax(np.where(self.frames[indices] == frame, similarity, -1), axis=1)
            strength = similarity[np.arange(len(similarity)), best]
            representatives.append(best)
            votes.append(strength)
        return np.stack(votes, axis=1), np.stack(representatives, axis=1)

    def select(self, evidence, *, margin, cap, cross_city_penalty, blend):
        first = self.locations[0]
        if first.geometrically_verified:
            return first
        votes, representatives = evidence
        countries = self.cities == first.city
        supporting_frames = (votes > .12).sum(axis=1)
        allowed = (supporting_frames >= 2) & (~countries | (self.distances[0] <= cap))
        scores = votes.sum(axis=1) - cross_city_penalty * (~countries)
        best = int(np.argmax(np.where(allowed, scores, -np.inf)))
        if not allowed[best] or scores[best] < scores[0] + margin:
            return first
        indices = representatives[best]
        strongest = indices[int(votes[best].argmax())]
        point = np.average(self.points[indices], axis=0, weights=votes[best])
        point = blend * point + (1 - blend) * self.points[best]
        anchor = self.locations[self.frames[strongest]]
        first_point = self.points[0]
        fallback = (((float(first_point[0]), float(first_point[1])), None),) if first.city == anchor.city else ()
        anchor_areas = [(area, anchor.alternative_matches[i] if i < len(anchor.alternative_matches) else None)
                        for i, area in enumerate(anchor.alternative_areas)]
        alternatives, matches = [], []
        for candidate, photo in (*fallback, *anchor_areas):
            local = np.vstack((point, *alternatives, candidate))
            if distance_matrix_m(local)[-1, :-1].min() >= 700:
                alternatives.append(tuple(candidate))
                matches.append(photo)
            if len(alternatives) == 2:
                break
        return replace(anchor, latitude=float(point[0]), longitude=float(point[1]),
                       alternative_areas=tuple(alternatives), geometrically_verified=False,
                       alternative_matches=tuple(matches))


def combine_locations(locations, settings):
    settings = settings.get(str(len(locations)))
    if settings is None or locations[0].geometrically_verified:
        return locations[0]
    consensus = SequenceConsensus(locations)
    evidence = consensus.clusters(settings["radius"], settings["alternative_weight"])
    return consensus.select(evidence, margin=settings["margin"], cap=settings["cap"],
                            cross_city_penalty=settings["cross_city_penalty"], blend=settings["blend"])
