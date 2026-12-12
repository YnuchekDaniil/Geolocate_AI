import argparse
import sys
import time

import numpy as np
import torch
from PIL import Image
from threadpoolctl import threadpool_limits

from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
from evaluation.city_coverage_features import CACHE, available_inventory, describe_rows, vectors_from_previous_release
from models.geolocator import LocalGeolocator
from utils import ROOT

RUNTIME = ROOT / ".streamlit" / "coverage_runtime"
MODEL_PATH = RUNTIME / "dinov2_patches.xml"
BATCH = 8


class PatchModel(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model

    def forward(self, pixels):
        return self.encoder(pixel_values=pixels).last_hidden_state[:, 1:]


class OpenVinoPatches:
    def __init__(self, original, device):
        sys.path.insert(0, str(RUNTIME))
        import openvino as ov

        self.processor = original.processor
        self.centers = original.centers
        core = ov.Core()
        print(f"OpenVINO available devices: {core.available_devices}", flush=True)
        if device not in core.available_devices:
            raise ValueError(f"OpenVINO device unavailable: {device}")
        if not MODEL_PATH.is_file():
            model = ov.convert_model(
                PatchModel(original.model).eval(),
                input=[BATCH, 3, 224, 224], example_input=torch.zeros(BATCH, 3, 224, 224),
            )
            ov.save_model(model, MODEL_PATH, compress_to_fp16=False)
        config = {"INFERENCE_PRECISION_HINT": "f32", "CACHE_DIR": str(RUNTIME / "cache")}
        if device == "CPU":
            config["INFERENCE_NUM_THREADS"] = 8
        self.compiled = core.compile_model(str(MODEL_PATH), device, config)

    def patch_features(self, images):
        pixels = self.processor(images=images, return_tensors="np")["pixel_values"]
        count = len(pixels)
        if count < BATCH:
            pixels = np.pad(pixels, ((0, BATCH - count), (0, 0), (0, 0), (0, 0)))
        hidden = self.compiled(pixels)[0][:count]
        return hidden / np.linalg.norm(hidden, axis=-1, keepdims=True)


def verify(original, accelerated, rows, benchmark):
    images = []
    for row in rows:
        with Image.open(ROOT / row["path"]) as image:
            images.append(image.convert("RGB"))
    expected = original.patch_features(images)
    computed = accelerated.patch_features(images)
    cosines = [
        float(aggregate_vlad(a, original.centers) @ aggregate_vlad(b, original.centers))
        for a, b in zip(expected, computed, strict=True)
    ]
    print(f"VLAD cosine vs PyTorch: minimum {min(cosines):.6f}", flush=True)
    if min(cosines) < 0.999:
        raise ValueError("OpenVINO descriptors differ from the original")
    models = (("PyTorch", original), ("OpenVINO", accelerated)) if benchmark else ()
    for label, model in models:
        start = time.perf_counter()
        for _ in range(4):
            model.patch_features(images)
        print(f"{label}: {len(images) * 4 / (time.perf_counter() - start):.2f} images/s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="GPU")
    parser.add_argument("--encode", action="store_true")
    parser.add_argument("--shard", type=int, nargs="+", default=[0])
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    original = LocalGeolocator()
    accelerated = OpenVinoPatches(original, args.device)
    inventory = available_inventory()
    inventory = [row for row in inventory if int(row["image_id"]) % args.shards in args.shard]
    with threadpool_limits(limits=4):
        verify(original, accelerated, inventory[:BATCH], benchmark=not args.encode)
        if args.encode:
            completed = {path.stem for path in CACHE.glob("*.npz") if path.stem.isdigit()}
            describe_rows(inventory, vectors_from_previous_release(), accelerated, completed, BATCH)
            print(f"Coverage descriptors complete: {len(completed)}", flush=True)
