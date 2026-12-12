"""Online SALAD refinement using the archived gallery and validation settings."""
import json
import os
from pathlib import Path

import numpy as np
import torch

from dataset_builder.dinov2_vlad_retrieval import haversine_m
from models.belarus_reranker import file_digest
from models.belarus_salad import DIMENSION, SIZE, WORK, SaladDescriptor, image_tensor
from models.belarus_scale_consensus import RADII, refine_scales
from models.belarus_spatial_fusion import accepts, candidate_streams, propose
from utils import ROOT

SCALES = dict(radius=900, votes=2, gain=0, cap=2500, shrink=0.5)
CONFIG = ROOT / "config" / "belarus_salad.json"

def cache_directory():
    if "GEOLOCATE_SALAD_CACHE" in os.environ:
        return Path(os.environ["GEOLOCATE_SALAD_CACHE"])
    return WORK if (WORK / "dino_salad.ckpt").is_file() else Path("D:/GeoLocator_SALAD_Cache")


class SaladRefinement:
    def __init__(self, ids):
        cache = cache_directory()
        checkpoint = cache / "dino_salad.ckpt"
        signature = f"{file_digest(checkpoint)}:{file_digest(Path(__file__).with_name('belarus_salad.py'))}:{SIZE}"
        with np.load(WORK / "adaptation.npz", allow_pickle=False) as data:
            if data["signature"].item() != signature or not np.array_equal(data["ids"], ids):
                raise ValueError("Индекс SALAD не соответствует каталогу или модели")
            self.bias = data["hubs"][0]
        self.config = json.loads(CONFIG.read_text(encoding="utf-8"))
        variant, hub, radius, blend = self.config["candidate"]
        if variant != 0 or self.config["crop_fallback"]:
            raise ValueError("Конфигурация SALAD требует другого дескриптора")
        self.hub = (0., .4)[hub]
        self.radius = RADII[radius]
        self.blend = (.5, .75, 1.)[blend]
        self.reference = np.empty((len(ids), DIMENSION), dtype=np.float32)
        for start in range(0, len(ids), 128):
            batch = slice(start, start + 128)
            with np.load(cache / "gallery" / f"batch_{start:05}.npz", allow_pickle=False) as data:
                if data["signature"].item() != signature or not np.array_equal(data["ids"], ids[batch]):
                    raise ValueError("Нарушен порядок эталонов SALAD")
                vectors = data["features"].astype(np.float32)
                self.reference[batch] = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        self.model = SaladDescriptor(checkpoint)
        self.mask = np.ones(len(ids), dtype=bool)

    @torch.inference_mode()
    def similarity(self, image):
        query = self.model(torch.from_numpy(image_tensor(image)[None]))[0].numpy()
        return self.reference @ query

    def refine(self, image, gallery, coordinates, point, city, dino, *, similarity=None):
        if similarity is None:
            similarity = self.similarity(image)
        similarity = similarity - self.hub * self.bias
        candidates = candidate_streams(gallery, coordinates, point, city, dino, similarity, self.mask)
        best, rival = propose(*candidates, self.radius, self.blend, centroid_blend=self.blend)
        guess, new_city, support, gain, salad_gain, dino_gain = best
        if accepts(gain, salad_gain, dino_gain, new_city != city, support - rival[2],
                   haversine_m(*point, *guess), self.config):
            point, city = guess, new_city
            accepted = True
        else:
            accepted = False
        if os.getenv("GEOLOCATE_SALAD_SCALES", "1") != "0":
            modes = [(best, rival) if radius == self.radius else
                     propose(*candidates, radius, self.blend, centroid_blend=self.blend) for radius in RADII]
            same_city = [next(mode for mode in group if mode[1] == city) for group in modes]
            at_scales = np.array([mode[0] for mode in same_city])
            support_at_scales = np.array([mode[2] for mode in same_city])
            refined = refine_scales(np.asarray(point), at_scales, support_at_scales, **SCALES)
            if not np.array_equal(refined, point):
                return refined, city
        return (point, city) if accepted else None
