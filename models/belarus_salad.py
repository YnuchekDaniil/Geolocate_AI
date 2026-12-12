"""Local inference for the published ViT-B/14 SALAD checkpoint (CVPR 2024)."""

import math

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F
from transformers import Dinov2Config, Dinov2Model

from utils import DATASET

WORK = DATASET / "belarus_salad_v1"
CHECKPOINT = WORK / "dino_salad.ckpt"
SIZE = 224
DIMENSION = 8448


def image_tensor(image):
    image = ImageOps.exif_transpose(image).convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    values = np.asarray(image, dtype=np.float32) / 255.0
    values -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
    values /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return values.transpose(2, 0, 1)


class SaladDescriptor(nn.Module):
    def __init__(self, checkpoint=CHECKPOINT):
        super().__init__()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        source = {key.removeprefix("backbone.model."): value for key, value in state.items()
                  if key.startswith("backbone.model.")}
        config = Dinov2Config(hidden_size=768, image_size=SIZE, patch_size=14, num_attention_heads=12,
                              num_hidden_layers=12, layer_norm_eps=1e-6, mlp_ratio=4)
        self.backbone = Dinov2Model(config)
        self.backbone.set_attn_implementation("eager")
        positions = source["pos_embed"]
        source_size = math.isqrt(positions.shape[1] - 1)
        target = SIZE // 14
        grid = positions[:, 1:].reshape(1, source_size, source_size, 768).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, scale_factor=(target + 0.1) / source_size, mode="bicubic", align_corners=False)
        fixed = torch.cat((positions[:, :1], grid.flatten(2).transpose(1, 2)), dim=1)
        converted = {
            "embeddings.position_embeddings": fixed, "embeddings.cls_token": source["cls_token"],
            "embeddings.mask_token": source["mask_token"],
        }
        for tensor in ("weight", "bias"):
            converted[f"embeddings.patch_embeddings.projection.{tensor}"] = source[f"patch_embed.proj.{tensor}"]
            converted[f"layernorm.{tensor}"] = source[f"norm.{tensor}"]
        for block in range(12):
            native, hf = f"blocks.{block}.", f"encoder.layer.{block}."
            for tensor in ("weight", "bias"):
                for part in ("norm1", "norm2", "mlp.fc1", "mlp.fc2"):
                    converted[f"{hf}{part}.{tensor}"] = source[f"{native}{part}.{tensor}"]
                converted[f"{hf}attention.output.dense.{tensor}"] = source[f"{native}attn.proj.{tensor}"]
                for part, value in zip(("query", "key", "value"), source[f"{native}attn.qkv.{tensor}"].chunk(3), strict=True):
                    converted[f"{hf}attention.attention.{part}.{tensor}"] = value
            for layer in (1, 2):
                converted[f"{hf}layer_scale{layer}.lambda1"] = source[f"{native}ls{layer}.gamma"]
        self.backbone.load_state_dict(converted, strict=True)
        self.global_projection = nn.Sequential(nn.Linear(768, 512), nn.ReLU(), nn.Linear(512, 256))
        self.local_projection = nn.Sequential(nn.Linear(768, 512), nn.ReLU(), nn.Linear(512, 128))
        self.cluster_projection = nn.Sequential(nn.Linear(768, 512), nn.ReLU(), nn.Linear(512, 64))
        for prefix, model, out_layer in (("token_features", self.global_projection, 2),
                                         ("cluster_features", self.local_projection, 3), ("score", self.cluster_projection, 3)):
            parameters = {f"{target_layer}.{kind}": state[f"aggregator.{prefix}.{source_layer}.{kind}"].squeeze((-1, -2))
                          if state[f"aggregator.{prefix}.{source_layer}.{kind}"].ndim == 4
                          else state[f"aggregator.{prefix}.{source_layer}.{kind}"]
                          for target_layer, source_layer in ((0, 0), (2, out_layer)) for kind in ("weight", "bias")}
            model.load_state_dict(parameters, strict=True)
        self.register_buffer("dustbin", state["aggregator.dust_bin"].clone())
        self.register_buffer("mass", torch.tensor([0.] * 64 + [math.log(target**2 - 64)]))
        self.eval()

    def forward(self, pixels):
        tokens = self.backbone(pixel_values=pixels).last_hidden_state
        patches = tokens[:, 1:]
        local = self.local_projection(patches)
        cost = self.cluster_projection(patches).transpose(1, 2)
        dustbin = self.dustbin.expand(cost.shape[0], 1, cost.shape[2])
        cost = torch.cat((cost, dustbin), dim=1)
        columns = torch.zeros_like(cost[:, 0])
        for _ in range(3):
            rows = self.mass - torch.logsumexp(cost + columns[:, None], dim=2)
            columns = -torch.logsumexp(cost + rows[:, :, None], dim=1)
        assignment = torch.exp(cost[:, :64] + rows[:, :64, None] + columns[:, None])
        pooled = F.normalize(assignment @ local, dim=-1).transpose(1, 2).flatten(1)
        scene = F.normalize(self.global_projection(tokens[:, 0]), dim=-1)
        return F.normalize(torch.cat((scene, pooled), dim=-1), dim=-1)
