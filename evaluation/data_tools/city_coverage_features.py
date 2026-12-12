import argparse
import time

import numpy as np
import torch
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
from evaluation.belarus_features import FEATURES as PREVIOUS_CACHE
from evaluation.city_coverage import ARCHIVE, INVENTORY, read_rows
from models.belarus_v2 import RELEASE as PREVIOUS_RELEASE, normalized_mean
from models.geolocator import LocalGeolocator
from utils import ROOT

CACHE = ARCHIVE / "features"
FINISHED = ARCHIVE / "downloads_complete"
STORED_FIELDS = (
    "image_ids", "sequence_ids", "cities", "latitudes", "longitudes",
    "grid_cells", "spatial_blocks", "paths",
)


def vectors_from_previous_release():
    with np.load(PREVIOUS_RELEASE, allow_pickle=False) as archive:
        return dict(zip(archive["image_ids"], zip(archive["embeddings"], archive["means"]), strict=True))


def available_inventory():
    return [row for row in read_rows(INVENTORY) if (ROOT / row["path"]).is_file()]


def feature_file(image_id):
    existing = PREVIOUS_CACHE / f"{image_id}.npz"
    return existing if existing.is_file() else CACHE / f"{image_id}.npz"


def describe_rows(rows, reused, model, completed, batch_size):
    missing = [
        row for row in rows
        if row["image_id"] not in completed and row["image_id"] not in reused
        and not feature_file(row["image_id"]).is_file()
    ]
    for start in range(0, len(missing), batch_size):
        batch = missing[start:start + batch_size]
        images = []
        for row in batch:
            with Image.open(ROOT / row["path"]) as image:
                images.append(ImageOps.exif_transpose(image).convert("RGB"))
        patches = model.patch_features(images)
        for row, patches_for_image in zip(batch, patches, strict=True):
            image_id = row["image_id"]
            path = CACHE / f"{image_id}.npz"
            temp = path.with_suffix(".tmp.npz")
            np.savez(temp, vlad=aggregate_vlad(patches_for_image, model.centers), mean=normalized_mean(patches_for_image))
            temp.replace(path)
            completed.add(image_id)
        if len(completed) % 240 < batch_size:
            print(f"Coverage descriptors cached: {len(completed)}", flush=True)


def encode_inventory(follow, threads, batch_size, shard, shards):
    CACHE.mkdir(parents=True, exist_ok=True)
    while not INVENTORY.is_file():
        if not follow:
            raise FileNotFoundError(INVENTORY)
        time.sleep(5)
    model = LocalGeolocator()
    torch.set_num_threads(threads)
    with np.load(PREVIOUS_RELEASE, allow_pickle=False) as previous:
        reused = set(previous["image_ids"])
    completed = {
        path.stem for path in CACHE.glob("*.npz")
        if path.stem.isdigit() and int(path.stem) % shards == shard
    }
    if not 0 <= shard < shards:
        raise ValueError("Shard index is out of range")
    with threadpool_limits(limits=threads):
        while True:
            done = not follow or FINISHED.is_file()
            rows = [row for row in available_inventory() if int(row["image_id"]) % shards == shard]
            describe_rows(rows, reused, model, completed, batch_size)
            if done:
                break
            time.sleep(8)
    print(f"All available reference images have features. New cache entries: {len(completed)}", flush=True)


def load_vectors(rows):
    previous = vectors_from_previous_release()
    vlads, means = [], []
    for row in rows:
        image_id = row["image_id"]
        if image_id in previous:
            vlad, mean = previous[image_id]
        else:
            with np.load(feature_file(image_id), allow_pickle=False) as data:
                vlad, mean = data["vlad"], data["mean"]
        vlads.append(vlad)
        means.append(mean)
    return np.stack(vlads), np.stack(means)


def make_index(rows):
    names = ("image_id", "sequence_id", "city", "latitude", "longitude", "grid_cell_1km", "spatial_block", "path")
    index = {
        name: np.asarray([row[field] for row in rows], dtype=float if name in ("latitudes", "longitudes") else str)
        for name, field in zip(STORED_FIELDS, names, strict=True)
    }
    index["embeddings"], index["means"] = load_vectors(rows)
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    encode_inventory(args.follow, args.threads, args.batch_size, args.shard, args.shards)
