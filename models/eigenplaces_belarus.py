import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from dataset_builder.dinov2_vlad_retrieval import haversine_m
from models.dense_belarus import distance_matrix_m, nearby_candidates, refine_location
from utils import DATASET

WORK = DATASET / "belarus_geometry_training_v1"
WEIGHTS = WORK / "ResNet18_512_eigenplaces.pth"
RELEASE = WORK / "eigenplaces_local.npz"
SIZE = (320, 240)


class Normalize(nn.Module):
    def forward(self, tensor):
        return F.normalize(tensor, dim=1)


class GeneralizedMean(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.full((1,), 3.0))

    def forward(self, tensor):
        return tensor.clamp_min(1e-6).pow(self.p).mean(dim=(2, 3), keepdim=True).pow(self.p.reciprocal())


class EigenPlaces(nn.Module):
    def __init__(self, path=WEIGHTS):
        super().__init__()
        self.backbone = nn.Sequential(*list(resnet18(weights=None).children())[:-2])
        self.aggregation = nn.Sequential(Normalize(), GeneralizedMean(), nn.Flatten(), nn.Linear(512, 512), Normalize())
        self.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.eval()

    def forward(self, tensor):
        return self.aggregation(self.backbone(tensor))

    def encode(self, images):
        tensors = torch.from_numpy(np.stack([preprocess(image) for image in images]))
        with torch.inference_mode():
            batch = tensors.permute(0, 3, 1, 2)
            return self(batch).numpy()


def preprocess(image):
    rgb = np.asarray(image.convert("RGB").resize(SIZE, Image.Resampling.BILINEAR), dtype=np.float32) / 255
    rgb -= np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    rgb /= np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    return rgb


def score_against_gallery(query, gallery, channel_weights, config):
    if config["trained"]:
        query = query * channel_weights
        return (query @ gallery.T) / (np.linalg.norm(query, axis=-1, keepdims=True).clip(1e-8)
                                    * np.linalg.norm(gallery, axis=-1).clip(1e-8))
    return query @ gallery.T


def normalize_scores(values):
    lower, upper = np.quantile(values, [0.5, 0.99], axis=-1, keepdims=True)
    return (values - lower) / (upper - lower).clip(0.015)


def combine_scores(baseline, eigen, config):
    blend = config["blend"]
    if config["scale"]:
        baseline, eigen = normalize_scores(baseline), normalize_scores(eigen)
    return (1 - blend) * baseline + blend * eigen


def propose_city(index, new_scores, base_city, switch_margin):
    if switch_margin is None:
        return base_city
    current = nearby_candidates(index, new_scores, index["cities"] == base_city)
    alternate = nearby_candidates(index, new_scores, index["cities"] != base_city)
    margin = new_scores[alternate[:3]].mean() - new_scores[current[:3]].mean()
    return str(index["cities"][alternate[0]]) if margin > switch_margin else base_city


def point_for_scores(index, gallery_points, scores, city, config):
    ranked = nearby_candidates(index, scores, index["cities"] == city)
    points = gallery_points[ranked]
    return refine_location(points, scores[ranked], distance_matrix_m(points), (0, 0), config), ranked


def estimate_unverified(index, gallery_points, baseline, eigen, base_city, base_point, config):
    city = propose_city(index, eigen, base_city, config["switch_margin"])
    scores = combine_scores(baseline, eigen, config)
    point, ranked = point_for_scores(index, gallery_points, scores, city, config)
    if city == base_city and haversine_m(*base_point, *point) > config["max_move"]:
        return None
    return city, point, ranked
