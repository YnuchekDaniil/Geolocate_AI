"""Use SALAD similarity to rank the existing expanded street gallery."""
from dataclasses import dataclass

import numpy as np

from dataset_builder.dinov2_vlad_retrieval import haversine_m
from models.coverage_25 import summarize_point
from utils import DATASET, sequence_matches

RELEASE = DATASET / "belarus_expanded_salad_v1" / "release.npz"


@dataclass(frozen=True)
class Proposal:
    point: np.ndarray
    strongest: float
    gain: float
    rows: np.ndarray
    shift: float


def propose(index, dino, salad, point, city, radius, weight):
    mixed = (1 - weight) * dino + weight * salad
    candidate, strength, rows = summarize_point(index, mixed, city, point, radius)
    if not len(rows):
        return Proposal(point, -np.inf, -np.inf, rows, 0.)
    coordinates = np.column_stack((index["latitudes"], index["longitudes"]))
    scale = np.array([111195., 111195. * np.cos(np.radians(point[0]))])
    plausibly_here = ((np.linalg.norm((coordinates - point) * scale, axis=1) <= radius)
                      & (index["cities"] == city))
    nearby = float(mixed[plausibly_here].max()) if plausibly_here.any() else 0.
    return Proposal(candidate, float(salad[rows].max()), float(strength - nearby), rows,
                    float(haversine_m(*point, *candidate)))


def accept(base, proposal, *, minimum, gain, votes, cap, fraction):
    if (proposal.strongest < minimum or proposal.gain < gain
            or len(proposal.rows) < votes or proposal.shift > cap):
        return base
    return base + fraction * (proposal.point - base)


class ExpandedSaladRefinement:
    def __init__(self, index, path=RELEASE):
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(data["ids"], index["image_ids"]):
                raise ValueError("Expanded SALAD vectors use a different reference gallery")
            self.reference = data["features"].astype(np.float32)
            self.settings = data["settings"]
        self.reference /= np.linalg.norm(self.reference, axis=1, keepdims=True)

    def refine(self, index, query, dino, point, city):
        radius, weight, minimum, gain, votes, cap, fraction = self.settings
        proposal = propose(index, dino, self.reference @ query, point, city, radius, weight)
        estimate = accept(point, proposal, minimum=minimum, gain=gain, votes=votes, cap=cap, fraction=fraction)
        if np.array_equal(estimate, point):
            return None
        return estimate, sequence_matches(index, proposal.rows), set(index["sequence_ids"][proposal.rows])
