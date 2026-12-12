import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from PIL import ImageOps, Image
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
from evaluation.city_coverage import read_rows, reserved_sequences
from evaluation.finetune_belarus import coordinates_in_meters
from evaluation.mine_geometric_pairs import confirmed, index_and_teacher
from evaluation.repeat_drives import LOG, PLAN, REPORT, WORK, reserved_images
from models.belarus_geometry import geometric_evidence, reference_features, write_features
from models.belarus_v2 import normalized_mean
from models.geolocator import LocalGeolocator
from utils import ROOT

FEATURES = WORK / "features"
NEW_PAIRS = WORK / "confirmed_pairs.npz"


def downloaded(plan=PLAN):
    rows = [row for row in read_rows(plan) if (ROOT / row["path"]).is_file()]
    held = reserved_sequences()
    held_images = reserved_images()
    if any(row["sequence_id"] in held or row["image_id"] in held_images for row in rows):
        raise ValueError("Reserved image or capture series in downloaded images")
    return rows


def read(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def encode(follow, device, *, plan=PLAN, log=LOG, features=FEATURES):
    count = len(read_rows(plan))
    until = time.monotonic() + 40 * 60
    features.mkdir(parents=True, exist_ok=True)
    original = LocalGeolocator()
    model = original
    if device != "torch":
        try:
            from evaluation.openvino_coverage import OpenVinoPatches, verify

            while len(sample := downloaded(plan)) < 8 and time.monotonic() < until:
                time.sleep(10)
            if not sample:
                raise ValueError("No repeat-drive images to check")
            model = OpenVinoPatches(original, device)
            verify(original, model, sample[:8], benchmark=False)
        except (ImportError, RuntimeError, ValueError, OSError) as error:
            print(f"OpenVINO unavailable: {type(error).__name__}; using PyTorch", flush=True)
            model = original
    torch.set_num_threads(5)
    with ThreadPoolExecutor(max_workers=6) as workers:
        while True:
            rows = downloaded(plan)
            missing = [r for r in rows if not (features / f"{r['image_id']}.npz").is_file()]
            for start in range(0, len(missing), 8):
                entries = missing[start:start + 8]
                images = list(workers.map(read, (ROOT / r["path"] for r in entries)))
                vectors = model.patch_features(images)
                for entry, tokens in zip(entries, vectors, strict=True):
                    image_id = entry["image_id"]
                    file = features / f"{image_id}.npz"
                    tmp = file.with_suffix(".tmp.npz")
                    np.savez(tmp, vlad=aggregate_vlad(tokens, model.centers), mean=normalized_mean(tokens))
                    tmp.replace(file)
                completed = len(rows) - len(missing) + start + len(entries)
                if completed % 160 < 8 or start + len(entries) == len(missing):
                    print(f"DINOv2: {completed} repeat-drive frames", flush=True)
            if not follow or (log.is_file() and len(read_rows(log)) == count):
                if not rows:
                    raise ValueError("No repeat-drive images are available")
                if len(downloaded(plan)) == len(rows):
                    break
            if time.monotonic() >= until:
                raise TimeoutError("Waited for the repeat-drive download")
            time.sleep(10)


def combined_metadata(index, rows):
    mapping = dict(image_ids="image_id", paths="path", cities="city", sequence_ids="sequence_id",
                   latitudes="latitude", longitudes="longitude", grid_cells="grid_cell_1km", spatial_blocks="spatial_block")
    return {key: np.concatenate((index[key], [float(r[field]) if key in ("latitudes", "longitudes") else r[field]
                                             for r in rows])) for key, field in mapping.items()}


def new_pair_candidates(meta, rows):
    positions = coordinates_in_meters(meta)
    first = len(positions) - len(rows)
    lookup = {key: i for i, key in enumerate(meta["image_ids"])}
    tree = cKDTree(positions)
    subsets = tree.query_ball_point(positions[first:], 125)
    combinations = set()
    for i, (row, nearby) in enumerate(zip(rows, subsets, strict=True), first):
        options = np.asarray(nearby, dtype=int)
        eligibility = (meta["sequence_ids"][options] != meta["sequence_ids"][i]) & (meta["cities"][options] == meta["cities"][i])
        options = options[eligibility]
        distance = np.linalg.norm(positions[options] - positions[i], axis=1)
        valid = options[np.argsort(distance, kind="stable")]
        anchor = lookup[row["anchor_id"]]
        options = np.concatenate(([anchor], valid)) if np.linalg.norm(positions[anchor] - positions[i]) <= 125 else valid
        per_group = Counter()
        used = set()
        for j in options:
            series = meta["sequence_ids"][j]
            is_new = j >= first
            limit = 3 if is_new else 5
            if (series in used or per_group[is_new] == limit or series == meta["sequence_ids"][i]):
                continue
            used.add(series)
            per_group[is_new] += 1
            combinations.add((min(i, int(j)), max(i, int(j))))
            if per_group[True] == 3 and per_group[False] == 5:
                break
    return np.asarray(sorted(combinations), dtype=np.int32)


def geometry(*, index=None, plan=PLAN, work=WORK, report=REPORT, output=NEW_PAIRS):
    if index is None:
        index, _ = index_and_teacher()
    rows = downloaded(plan)
    if not rows:
        raise ValueError("No images have been downloaded")
    meta = combined_metadata(index, rows)
    pairs = new_pair_candidates(meta, rows)
    if not len(pairs):
        raise ValueError("No cross-sequence pairs in the repeat-drive sample")

    def compute(pair):
        values = [reference_features(str(meta["image_ids"][i]), ROOT / meta["paths"][i]) for i in pair]
        return geometric_evidence(*values, use_blas=True)

    directory = work / "geometry"
    directory.mkdir(exist_ok=True)
    print(f"Repeat-drive geometry: {len(pairs)} pairs from {len(rows)} new photos", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for n, _ in enumerate(pool.map(lambda row: write_features(row["image_id"], ROOT / row["path"]), rows), 1):
            if n % 400 == 0 or n == len(rows):
                print(f"SIFT: {n}/{len(rows)}", flush=True)
        evidence = []
        for start in range(0, len(pairs), 750):
            batch = pairs[start:start + 750]
            ids = meta["image_ids"][batch]
            out = directory / f"batch_{start:05}.npz"
            previous = None
            if out.is_file():
                with np.load(out, allow_pickle=False) as archive:
                    if np.array_equal(archive["ids"], ids):
                        previous = archive["evidence"]
            if previous is None:
                previous = np.asarray(list(pool.map(compute, batch)), dtype=np.float32)
                temp = out.with_suffix(".tmp.npz")
                np.savez_compressed(temp, ids=ids, evidence=previous)
                temp.replace(out)
            evidence.append(previous)
            print(f"Geometry: {start + len(batch)}/{len(pairs)}, verified in batch: {confirmed(previous).sum()}", flush=True)
    signals = np.concatenate(evidence)
    selected = confirmed(signals)
    verified = pairs[selected]
    temporary = output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, ids=meta["image_ids"], edges=verified, strength=signals[selected, 0])
    temporary.replace(output)
    before = len(index["image_ids"])
    summary = {"downloaded": len(rows), "pairs_checked": len(pairs), "new_verified_pairs": int(selected.sum()),
               "new_photos_in_verified_pairs": int((np.unique(verified) >= before).sum()), "by_city": {}}
    for city in ("Grodno", "Minsk"):
        local = verified[meta["cities"][verified[:, 0]] == city]
        summary["by_city"][city] = dict(downloaded=sum(row["city"] == city for row in rows),
                                      verified_pairs=len(local), new_verified_photos=int((np.unique(local) >= before).sum()),
                                      series=len({r["sequence_id"] for r in rows if r["city"] == city}))
    (report / "dataset.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("encode", "geometry"))
    parser.add_argument("--device", choices=("GPU", "CPU", "torch"), default="GPU")
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1 if args.stage == "geometry" else 4):
        geometry() if args.stage == "geometry" else encode(args.follow, args.device)
