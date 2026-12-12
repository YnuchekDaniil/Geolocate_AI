import hashlib
import json

import numpy as np
import torch
from torch.nn.functional import normalize
from transformers import AutoImageProcessor, AutoModel

from dataset_builder.dinov2_build_index import MODEL_NAME
from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
from dataset_builder.dinov2_vlad_retrieval import (
    TRAIN_PATH,
    load_index,
    predict_city,
    predict_coordinates,
    unique_sequence_ranking,
)
from utils import EXPERIMENTS, Location, sequence_matches

VOCABULARY = EXPERIMENTS / "dinov2_local_features" / "vocabularies" / "k32" / "vocabulary.npz"


class LocalGeolocator:
    def __init__(self):
        index_directory = TRAIN_PATH.parent
        provenance = json.loads((index_directory / "index_summary.json").read_text(encoding="utf-8"))
        self.index = load_index(TRAIN_PATH)
        self.config = json.loads(
            (index_directory / "sequence_retrieval" / "sequence_summary.json").read_text(encoding="utf-8")
        )["best_configuration"]
        coordinate_columns = self.index["latitudes"], self.index["longitudes"]
        if not self.index["image_ids"].size or not np.isfinite(coordinate_columns).all():
            raise ValueError("Локальный индекс пуст или содержит некорректные координаты.")
        self.centers, self.model, self.processor = self.load_encoder(provenance["vocabulary_sha256"])

    @staticmethod
    def load_encoder(vocabulary_digest):
        if hashlib.sha256(VOCABULARY.read_bytes()).hexdigest() != vocabulary_digest:
            raise ValueError("Словарь VLAD не соответствует сохранённому индексу.")
        with np.load(VOCABULARY, allow_pickle=False) as data:
            centers = data["centers"].astype(np.float32)
        if centers.shape != (32, 384) or not np.isfinite(centers).all():
            raise ValueError("Некорректный словарь VLAD.")
        torch.set_num_threads(min(4, torch.get_num_threads()))
        processor = AutoImageProcessor.from_pretrained(MODEL_NAME, local_files_only=True)
        model = AutoModel.from_pretrained(
            MODEL_NAME, local_files_only=True, use_safetensors=True
        ).eval()
        return centers, model, processor

    def patch_features(self, images):
        inputs = self.processor(images=images, return_tensors="pt")
        with torch.inference_mode():
            hidden = self.model(**inputs).last_hidden_state
            # The index contains normalized patch tokens from a 224×224 crop.
            if tuple(hidden.shape[1:]) != (257, 384):
                raise ValueError("Размер признаков DINOv2 не соответствует индексу.")
            return normalize(hidden[:, 1:].float(), dim=-1).cpu().numpy()

    def encode(self, image):
        return aggregate_vlad(self.patch_features(image)[0], self.centers)

    def locate(self, image, city_hint=None):
        similarities = self.index["embeddings"] @ self.encode(image)
        ranked = unique_sequence_ranking(similarities, self.index["sequence_ids"])
        city = city_hint
        if city is None:
            city, _ = predict_city(
                ranked, similarities, self.index, self.config["city_k"], self.config["city_weighting"]
            )
        latitude, longitude, selected = predict_coordinates(
            ranked, similarities, self.index, city,
            self.config["location_k"], self.config["location_weighting"],
        )
        return Location(
            city, "Belarus", latitude, longitude,
            matches=sequence_matches(self.index, selected),
        )
