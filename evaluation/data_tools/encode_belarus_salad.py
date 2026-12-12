import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile
from threadpoolctl import threadpool_limits

from evaluation.openvino_coverage import RUNTIME
from evaluation.patch_consensus_belarus import saved
from evaluation.train_street_gaps import GALLERY as STREET_GALLERY, publish
from models.belarus_reranker import file_digest
from models.belarus_salad import DIMENSION, SIZE, WORK as DEFAULT_WORK, SaladDescriptor, image_tensor
from models.dense_belarus import RELEASE as DENSE_GALLERY
from models.repeat_drives import GALLERY as REPEAT_GALLERY
from utils import ROOT

BATCH = 8
CHUNK = 128
WORK = Path(os.environ.get("GEOLOCATE_SALAD_CACHE", str(DEFAULT_WORK)))
CHECKPOINT = WORK / "dino_salad.ckpt"


def read_image(path):
    try:
        with Image.open(ROOT / path) as image:
            return image_tensor(image)
    except OSError as error:
        raise OSError(f"Could not decode the archived photo {path}") from error


def model_signature():
    return f"{file_digest(CHECKPOINT)}:{file_digest(ROOT / 'models/belarus_salad.py')}:{SIZE}"


def reference_gallery():
    with (
        np.load(DENSE_GALLERY, allow_pickle=False) as dense,
        np.load(REPEAT_GALLERY, allow_pickle=False) as repeat,
        np.load(STREET_GALLERY, allow_pickle=False) as street,
    ):
        return tuple(np.concatenate((dense[field], repeat[field], street[field])) for field in ("image_ids", "paths"))


def accelerated_engine(model):
    sys.path.insert(0, str(RUNTIME))
    import openvino as ov

    core = ov.Core()
    devices = core.available_devices
    print(f"SALAD OpenVINO devices: {devices}", flush=True)
    if "GPU" not in devices:
        raise ValueError("OpenVINO GPU unavailable")
    path = WORK / f"salad_{SIZE}_{BATCH}.xml"
    if not path.is_file():
        ir = ov.convert_model(model, input=[BATCH, 3, SIZE, SIZE], example_input=torch.zeros(BATCH, 3, SIZE, SIZE))
        ov.save_model(ir, str(path), compress_to_fp16=True)
    compiled = core.compile_model(path, "GPU", {"INFERENCE_PRECISION_HINT": "f16", "CACHE_DIR": str(WORK / "openvino_cache")})
    return lambda batch: compiled(np.pad(batch, ((0, BATCH - len(batch)), (0, 0), (0, 0), (0, 0))))[0][:len(batch)]


def engine(warmup):
    model = SaladDescriptor(CHECKPOINT)

    @torch.inference_mode()
    def cpu(batch):
        return model(torch.from_numpy(batch)).numpy()

    expected = cpu(warmup)
    if expected.shape != (len(warmup), DIMENSION) or not np.isfinite(expected).all():
        raise ValueError("Invalid SALAD descriptors")
    try:
        accelerated = accelerated_engine(model)
        computed = accelerated(warmup).astype(np.float32)
        cosine = np.einsum("nd,nd->n", computed, expected) / np.linalg.norm(computed, axis=1)
        if not (np.isfinite(cosine).all() and cosine.min() >= 0.997):
            raise ValueError(f"OpenVINO differs from PyTorch, minimum cosine {cosine.min()}")
        print(f"SALAD GPU verified against PyTorch: minimum cosine {cosine.min():.6f}", flush=True)
        return accelerated
    except (ImportError, RuntimeError, ValueError, OSError) as error:
        print(f"SALAD CPU fallback: {error}", flush=True)
        return cpu


def write_batch(location, ids, features, signature):
    temporary = location.with_suffix(f".tmp-{os.getpid()}.npz")
    np.savez(temporary, ids=ids, features=features, signature=signature)
    publish(temporary, location)


def encoded(split, ids, signature):
    parts = []
    for start in range(0, len(ids), CHUNK):
        with np.load(WORK / split / f"batch_{start:05}.npz", allow_pickle=False) as previous:
            if previous["signature"].item() != signature or not np.array_equal(previous["ids"], ids[start:start + CHUNK]):
                raise ValueError(f"Stale SALAD batch {split}/{start}")
            parts.append(previous["features"].astype(np.float32))
    return np.concatenate(parts)


def encode(splits):
    # These archived JPEGs can contain incomplete final scanlines.
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    WORK.mkdir(parents=True, exist_ok=True)
    signature = model_signature()
    control = saved("val")
    model = engine(np.stack([read_image(path) for path in control["query_paths"][:BATCH]]))
    with ThreadPoolExecutor(max_workers=7) as pool:
        for split in splits:
            if split == "gallery":
                ids, paths = reference_gallery()
            else:
                plan = saved(split)
                ids, paths = plan["image_ids"], plan["query_paths"]
            folder = WORK / split
            folder.mkdir(exist_ok=True)
            measured = 0
            started = time.perf_counter()
            for offset in range(0, len(ids), CHUNK):
                destination = folder / f"batch_{offset:05}.npz"
                batch_ids = ids[offset:offset + CHUNK]
                if destination.is_file():
                    with np.load(destination, allow_pickle=False) as cached:
                        if cached["signature"].item() == signature and np.array_equal(cached["ids"], batch_ids):
                            continue
                data = list(pool.map(read_image, paths[offset:offset + CHUNK]))
                features = np.concatenate([model(np.stack(data[i:i + BATCH])) for i in range(0, len(data), BATCH)])
                if not np.isfinite(features).all():
                    raise ValueError(f"Invalid SALAD vectors at {split}/{offset}")
                write_batch(destination, batch_ids, features.astype(np.float16), signature)
                measured += len(batch_ids)
                print(f"SALAD {split}: {offset + len(batch_ids)}/{len(ids)} ({measured / (time.perf_counter() - started):.1f} photos/s)", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("split", choices=("gallery", "val", "test"), nargs="+")
    args = cli.parse_args()
    torch.set_num_threads(6)
    with threadpool_limits(limits=6):
        encode(args.split)
