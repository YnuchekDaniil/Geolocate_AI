import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class GeoDescriptor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(12288 + 384, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Dropout(0.15), nn.Linear(256, 128),
        )
        self.city = nn.Linear(128, 2)
        self.coordinates = nn.Linear(128, 2)

    def forward(self, vlad, mean):
        # Give the two frozen DINOv2 descriptors separate contributions.
        inputs = torch.cat((vlad, mean * 0.7), dim=-1)
        encoded = self.encoder(inputs)
        return F.normalize(encoded, dim=-1), self.city(encoded), self.coordinates(encoded)


def encode_index(model, index):
    model.eval()
    embeddings, cities = [], []
    with torch.inference_mode():
        for start in range(0, len(index["embeddings"]), 256):
            vectors, logits, _ = model(
                torch.from_numpy(index["embeddings"][start:start + 256].astype(np.float32, copy=False)),
                torch.from_numpy(index["means"][start:start + 256].astype(np.float32, copy=False)),
            )
            embeddings.append(vectors.numpy())
            cities.append(logits.numpy())
    return np.concatenate(embeddings), np.concatenate(cities)
