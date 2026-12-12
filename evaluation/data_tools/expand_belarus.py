import argparse
import csv
import time
from concurrent.futures import ThreadPoolExecutor
from threading import local

import numpy as np
import pandas as pd
import requests
from dotenv import dotenv_values

from dataset_builder.dataset_sampler import create_transformer
from utils import DATASET, ROOT

EXPANSION = DATASET / "expansion_v2"
MANIFEST = EXPANSION / "candidates.csv"
FIELDS = ("image_id", "sequence_id", "city", "latitude", "longitude", "grid_cell_1km", "spatial_block")
WORKER = local()


def local_extras():
    from evaluation.belarus import read_split

    splits = {split: read_split(split) for split in ("train", "val", "test")}
    reserved = splits["val"] + splits["test"]
    held_sequences = {row["sequence_id"] for row in reserved}
    held_blocks = {row["spatial_block"] for row in reserved}
    held_ids = {row["image_id"] for rows in splits.values() for row in rows}
    with (DATASET / "metadata/images.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            block = "_".join(str(int(n) // 5) for n in row["grid_cell_1km"].split("_"))
            if (
                row["is_pano"].lower() == "false"
                and row["image_id"] not in held_ids
                and row["sequence_id"] not in held_sequences
                and block not in held_blocks
            ):
                yield {**{key: row[key] for key in FIELDS[:-1]}, "spatial_block": block}


def prepare(per_city):
    from evaluation.belarus import read_split

    splits = {split: read_split(split) for split in ("train", "val", "test")}
    reserved = splits["val"] + splits["test"]
    held_sequences = {row["sequence_id"] for row in reserved}
    held_blocks = {row["spatial_block"] for row in reserved}
    with (DATASET / "metadata/images.csv").open(encoding="utf-8-sig", newline="") as file:
        known = {row["image_id"] for row in csv.DictReader(file)}
    train_cells = pd.Series([row["grid_cell_1km"] for row in splits["train"]] +
                            [row["grid_cell_1km"] for row in local_extras()]).value_counts()
    selected = []
    for city in ("Minsk", "Grodno"):
        source = ROOT / "data" / "coverage" / f"images_{city.lower()}_v3_full.csv"
        data = pd.read_csv(
            source, dtype={"image_id": str, "sequence_id": str},
            usecols=["image_id", "sequence_id", "city", "latitude", "longitude", "is_pano"],
        )
        data = data.loc[
            ~data["is_pano"] & ~data["image_id"].isin(known) & ~data["sequence_id"].isin(held_sequences)
        ].dropna(subset=["sequence_id", "latitude", "longitude"]).copy()
        east, north = create_transformer(city).transform(data["longitude"].to_numpy(), data["latitude"].to_numpy())
        x, y = np.floor(np.array([east, north]) / 1000).astype(int)
        data["grid_cell_1km"] = [f"{a}_{b}" for a, b in zip(x, y)]
        data["spatial_block"] = [f"{a // 5}_{b // 5}" for a, b in zip(x, y)]
        data = data.loc[~data["spatial_block"].isin(held_blocks)].copy()
        data["coverage"] = data["grid_cell_1km"].map(train_cells).fillna(0)
        data = data.sample(frac=1, random_state=713).drop_duplicates(["grid_cell_1km", "sequence_id"])
        data = data.sort_values("coverage", kind="stable")
        data["round"] = data.groupby("grid_cell_1km").cumcount()
        data = data.sort_values(["round", "coverage"], kind="stable")
        data = data.loc[data.groupby("sequence_id").cumcount() < 6].head(per_city)
        selected.extend(data.loc[:, list(FIELDS)].to_dict("records"))

    EXPANSION.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        writer.writerows(selected)
    print(f"Planned {len(selected)} new images", flush=True)


def download(row, token, output=None, *, thumbnail="thumb_1024_url"):
    from io import BytesIO
    from urllib.parse import urlsplit

    from PIL import Image

    from utils import reference_path

    image_id = row["image_id"]
    path = output if output is not None else EXPANSION / "photos" / row["city"].lower() / f"{image_id}.jpg"
    if path.is_file() or reference_path(row["city"], image_id).is_file():
        return "existing"
    if not hasattr(WORKER, "session"):
        WORKER.session = requests.Session()
    session = WORKER.session
    for attempt in range(2):
        try:
            reply = session.get(
                f"https://graph.mapillary.com/{image_id}", params={"fields": f"id,sequence,{thumbnail}"},
                headers={"Authorization": f"OAuth {token}"}, timeout=12,
            )
            if reply.status_code == 429 or reply.status_code >= 500:
                time.sleep(2 * (attempt + 1))
                continue
            if not reply.ok:
                return f"metadata HTTP {reply.status_code}"
            payload = reply.json()
            if str(payload.get("id")) != image_id or payload.get("sequence") != row["sequence_id"]:
                return "identity mismatch"
            url = payload.get(thumbnail, "")
            host = urlsplit(url)
            if host.scheme != "https" or not host.hostname or not host.hostname.endswith((".fbcdn.net", ".mapillary.com")):
                return "thumbnail unavailable"
            reply = session.get(url, timeout=18)
            if not reply.ok:
                return f"thumbnail HTTP {reply.status_code}"
            with Image.open(BytesIO(reply.content), formats=["JPEG"]) as image:
                image.verify()
            temp = path.with_suffix(".part")
            temp.write_bytes(reply.content)
            temp.replace(path)
            return "downloaded"
        except (requests.RequestException, ValueError, OSError):
            time.sleep(attempt + 1)
    return "request failed"


def fetch():
    from collections import Counter

    token = dotenv_values(ROOT / ".env").get("MAPILLARY_ACCESS_TOKEN")
    if not token:
        raise RuntimeError("Mapillary token is unavailable")
    with MANIFEST.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    for city in ("minsk", "grodno"):
        (EXPANSION / "photos" / city).mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, state in enumerate(pool.map(lambda row: download(row, token), rows), 1):
            counts[state] += 1
            if i % 50 == 0 or i == len(rows):
                print(f"{i}/{len(rows)}: {dict(counts)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=int)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.plan:
        prepare(args.plan)
    if args.download:
        fetch()
