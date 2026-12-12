import argparse
import csv
import numpy as np
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from dataset_builder.dinov2_build_index import normalize_bool
from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
from dataset_builder.dinov2_vlad_retrieval import TRAIN_PATH, load_index
from evaluation.belarus import read_split
from evaluation.expand_belarus import EXPANSION, MANIFEST, local_extras
from models.belarus_v2 import normalized_mean
from models.geolocator import LocalGeolocator
from utils import EXPERIMENTS, ROOT, reference_path

FEATURES = EXPANSION / "features"


def archive_path(row):
    return EXPANSION / "photos" / row["city"].lower() / f"{row['image_id']}.jpg"


def available_training_rows():
    rows = [dict(row, photo_path=reference_path(row["city"], row["image_id"])) for row in local_extras()]
    if MANIFEST.is_file():
        with MANIFEST.open(encoding="utf-8", newline="") as file:
            rows.extend(dict(row, photo_path=archive_path(row)) for row in csv.DictReader(file) if archive_path(row).is_file())
    return sorted(rows, key=lambda row: row["image_id"])


def encode_missing(rows, report):
    FEATURES.mkdir(parents=True, exist_ok=True)
    missing = [row for row in rows if not (FEATURES / f"{row['image_id']}.npz").is_file()]
    if not missing:
        return
    model = LocalGeolocator()
    batch_size = 8
    with threadpool_limits(limits=4):
        for start in range(0, len(missing), batch_size):
            batch = missing[start:start + batch_size]
            images = []
            for row in batch:
                with Image.open(row["photo_path"]) as source:
                    images.append(ImageOps.exif_transpose(source).convert("RGB"))
            for row, patches in zip(batch, model.patch_features(images), strict=True):
                path = FEATURES / f"{row['image_id']}.npz"
                temporary = path.with_suffix(".tmp.npz")
                np.savez_compressed(temporary, vlad=aggregate_vlad(patches, model.centers), mean=normalized_mean(patches))
                temporary.replace(path)
            completed = start + len(batch)
            if completed % 80 == 0 or completed == len(missing):
                print(f"{report}: encoded {completed}/{len(missing)}", flush=True)


def photos(split):
    return [
        dict(row, photo_path=reference_path(row["city"], row["image_id"]))
        for row in read_split(split) if not normalize_bool(row["is_pano"])
    ]


def load_split_features(split):
    if split == "test":
        return join_rows(photos(split))
    index = load_index(TRAIN_PATH.with_name(f"{split}_flat_embeddings.npz"))
    source = EXPERIMENTS / "dinov2_local_features" / split
    index["means"] = np.stack([stored_mean(source / f"{image_id}.npz") for image_id in index["image_ids"]])
    if split == "train":
        index["paths"] = np.asarray([
            reference_path(str(city), str(image_id)).relative_to(ROOT).as_posix()
            for city, image_id in zip(index["cities"], index["image_ids"], strict=True)
        ])
        extras = available_training_rows()
        if extras:
            extra_index = join_rows(extras)
            for key in extra_index:
                index[key] = np.concatenate((index[key], extra_index[key]))
    return index


def stored_mean(path):
    with np.load(path, allow_pickle=False) as data:
        return normalized_mean(data["features"])


def join_rows(rows):
    columns = {
        "image_ids": "image_id", "sequence_ids": "sequence_id", "cities": "city",
        "latitudes": "latitude", "longitudes": "longitude",
        "grid_cells": "grid_cell_1km", "spatial_blocks": "spatial_block",
    }
    dataset = {
        key: np.asarray([row[field] for row in rows], dtype=float if key in ("latitudes", "longitudes") else str)
        for key, field in columns.items()
    }
    vlads, means = [], []
    for row in rows:
        with np.load(FEATURES / f"{row['image_id']}.npz", allow_pickle=False) as data:
            vlads.append(data["vlad"])
            means.append(data["mean"])
    dataset["embeddings"] = np.stack(vlads)
    dataset["means"] = np.stack(means)
    dataset["paths"] = np.asarray([row["photo_path"].relative_to(ROOT).as_posix() for row in rows])
    return dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("extra", "test"))
    args = parser.parse_args()
    rows = available_training_rows() if args.split == "extra" else photos("test")
    encode_missing(rows, args.split)
