import numpy as np
import torch
from torch import nn

from models.dense_belarus import distance_matrix_m, nearby_candidates, refine_location
from models.learned_belarus import GeoDescriptor
from utils import DATASET

WORK = DATASET / "belarus_spatial_v1"


class SpatialDescriptor(nn.Module):
    def __init__(self, cells):
        super().__init__()
        self.metric = GeoDescriptor()
        self.region = nn.Linear(128, cells)
        self.refine = nn.Sequential(nn.Linear(128, 192), nn.GELU(), nn.Dropout(0.12), nn.Linear(192, 128))
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, vlad, mean):
        if self.training:
            blocks = (torch.rand((len(vlad), 32, 1), device=vlad.device) >= 0.13).to(vlad.dtype)
            vlad = nn.functional.normalize((vlad.reshape(-1, 32, 384) * blocks).flatten(1), dim=1)
        encoded = self.metric.encoder(torch.cat((vlad, 0.7 * mean), dim=-1))
        vector = nn.functional.normalize(encoded + self.refine(encoded), dim=-1)
        return vector, self.metric.city(encoded), self.region(vector * 10)


def encode(model, index):
    model.eval()
    output = []
    with torch.inference_mode():
        for start in range(0, len(index["embeddings"]), 256):
            vlad = torch.from_numpy(index["embeddings"][start:start + 256])
            mean = torch.from_numpy(index["means"][start:start + 256])
            output.append([value.numpy() for value in model(vlad, mean)])
    return tuple(np.concatenate(group) for group in zip(*output, strict=True))


def posterior(logits):
    centered = logits - logits.max(axis=-1, keepdims=True)
    exponent = np.exp(centered)
    return exponent / exponent.sum(axis=-1, keepdims=True)


def rank_scores(raw, trained, regional, config, legacy=None):
    learned_weight = config["metric_weight"]
    prior = config.get("legacy_fraction", 0.0)
    if prior:
        trained = (1 - prior) * trained + prior * legacy
    return (1 - learned_weight) * raw + learned_weight * trained + config["spatial_weight"] * regional


def location(index, coordinates, scores, city, config):
    ranked = nearby_candidates(index, scores, index["cities"] == city)
    points = coordinates[ranked]
    return refine_location(points, scores[ranked], distance_matrix_m(points), (0, 0), config), ranked
