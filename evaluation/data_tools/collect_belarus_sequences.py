"""Collect a few nearby views for separate validation and test drives."""
import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import cos, radians

import numpy as np
import pandas as pd
from dotenv import dotenv_values

from evaluation.city_coverage import CITIES, FRESH_TEST_SAMPLE, read_rows, write_rows
from evaluation.expand_belarus import download
from models.coverage_25 import RELEASE as EXTRA
from models.dense_belarus import RELEASE as DENSE
from models.fused_belarus_geolocator import REPEAT_GALLERY, STREET_GALLERY
from utils import DATASET, ROOT, reference_path

FOLDER = DATASET / "belarus_sequence_holdout_v1"
MANIFEST = FOLDER / "manifest.csv"
FIELDS = ("split", "city", "sequence_id", "spatial_block", "position", "image_id", "latitude", "longitude", "path")
TARGET = {"val": 18, "test": 32}


def gallery_fields():
    ids, drives = set(), set()
    for path in (DENSE, REPEAT_GALLERY, STREET_GALLERY, EXTRA):
        with np.load(path, allow_pickle=False) as index:
            ids.update(map(str, index["image_ids"]))
            drives.update(map(str, index["sequence_ids"]))
    return ids, drives


def companions(anchor, drive):
    a = drive[drive["image_id"] == anchor["image_id"]]
    if a.empty:
        return []
    timestamp = a.iloc[0]["captured_at_ms"]
    lat, lon = float(anchor["latitude"]), float(anchor["longitude"])
    points = drive[["latitude", "longitude"]].to_numpy(dtype=float)
    scale = np.array([111195., 111195. * cos(radians(lat))])
    delta = (points - [lat, lon]) * scale
    meter = np.linalg.norm(delta, axis=1)
    time = (drive["captured_at_ms"].to_numpy(dtype=float) - timestamp) / 1000
    same = drive["may_use"].to_numpy()
    proposals = []
    for sign in (-1, 1):
        candidates = same & (time * sign > 0) & (time * sign <= 120)
        first = np.flatnonzero(candidates & (meter >= 15) & (meter <= 75))
        second = np.flatnonzero(candidates & (meter >= 38) & (meter <= 145))
        if not len(first) or not len(second):
            continue
        distance = np.linalg.norm(delta[first, None] - delta[second], axis=2)
        allowed = (distance >= 16) & (distance <= 105) & (np.abs(time[first, None]) < np.abs(time[second]))
        cost = np.abs(meter[first, None] - 33) + np.abs(meter[second] - 69) + .1 * (
            np.abs(time[first, None]) + np.abs(time[second]))
        candidate = np.argmin(np.where(allowed, cost, np.inf))
        i, j = np.unravel_index(candidate, allowed.shape)
        if allowed[i, j]:
            proposals.append((cost[i, j], drive.iloc[[first[i], second[j]]].to_dict("records")))
    return min(proposals, key=lambda x: x[0])[1] if proposals else []


def skeleton():
    reference_ids, reference_drives = gallery_fields()
    val = ROOT / "data/dataset/spatial_splits_v2/val.csv"
    candidates = {"val": read_rows(val), "test": read_rows(FRESH_TEST_SAMPLE)}
    for row in candidates["val"]:
        row["path"] = reference_path(row["city"], row["image_id"]).relative_to(ROOT).as_posix()
    all_anchors = {row["image_id"] for rows in candidates.values() for row in rows}
    protected = reference_ids | all_anchors
    for city in CITIES:
        source = pd.read_csv(ROOT / "data/coverage" / f"images_{city.lower()}_v3_full.csv",
                             dtype={"image_id": str, "sequence_id": str},
                             usecols=("image_id", "sequence_id", "latitude", "longitude", "captured_at_ms", "is_pano"))
        eligible = {r["sequence_id"] for rows in candidates.values() for r in rows if r["city"] == city}
        source = source.loc[source["sequence_id"].isin(eligible) & ~source["is_pano"]].dropna()
        source["may_use"] = ~source["image_id"].isin(protected)
        drives = dict(tuple(source.drop_duplicates("image_id").groupby("sequence_id", sort=False)))
        for split, rows in candidates.items():
            groups, seen = [], set()
            ordered = sorted((r for r in rows if r["city"] == city),
                             key=lambda r: hashlib.blake2b(r["image_id"].encode(), digest_size=8).digest())
            for row in ordered:
                drive = row["sequence_id"]
                if drive in reference_drives or drive in seen or drive not in drives or not (ROOT / row["path"]).is_file():
                    continue
                if row["image_id"] in reference_ids:
                    continue
                neighbors = companions(row, drives[drive])
                if not neighbors:
                    continue
                seen.add(drive)
                group = [dict(row, split=split, position=0)]
                for position, near in enumerate(neighbors, 1):
                    dest = FOLDER / "photos" / f"{near['image_id']}.jpg"
                    group.append(dict(near, split=split, city=city, spatial_block=row["spatial_block"],
                                      position=position, path=dest.relative_to(ROOT).as_posix()))
                groups.append(group)
            blocks = Counter()
            ordered = []
            for group in groups:
                block = group[0]["spatial_block"]
                ordered.append((blocks[block], group))
                blocks[block] += 1
            yield split, city, [group for _, group in sorted(ordered, key=lambda x: x[0])]


def main():
    token = dotenv_values(ROOT / ".env").get("MAPILLARY_ACCESS_TOKEN")
    (FOLDER / "photos").mkdir(parents=True, exist_ok=True)
    plan = FOLDER / "plan.csv"
    groups = list(skeleton())
    write_rows(plan, FIELDS, (row for _, _, items in groups for group in items for row in group))
    print("Available drives:", [(split, city, len(items)) for split, city, items in groups], flush=True)
    if not token:
        raise RuntimeError("The Mapillary token is unavailable")
    rows = read_rows(MANIFEST) if MANIFEST.is_file() else []
    selected = {r["sequence_id"] for r in rows}
    fingerprints = {hashlib.sha256((ROOT / r["path"]).read_bytes()).digest() for r in rows}

    def fetch_group(group):
        for row in group[1:]:
            download(row, token, output=ROOT / row["path"])
        if all((ROOT / row["path"]).is_file() for row in group):
            hashes = {hashlib.sha256((ROOT / row["path"]).read_bytes()).digest() for row in group}
            if len(hashes) == 3:
                return group, hashes
        return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        for split, city, available in groups:
            count = sum(r["split"] == split and r["city"] == city and str(r["position"]) == "0" for r in rows)
            available = [g for g in available if g[0]["sequence_id"] not in selected]
            cursor = 0
            while count < TARGET[split] and cursor < len(available):
                requested = min(12, TARGET[split] - count)
                end = cursor + requested
                for outcome in pool.map(fetch_group, available[cursor:end]):
                    if outcome is None:
                        continue
                    group, hashes = outcome
                    drive = group[0]["sequence_id"]
                    if drive in selected or fingerprints.intersection(hashes):
                        continue
                    rows.extend(group)
                    fingerprints.update(hashes)
                    selected.add(drive)
                    count += 1
                cursor = end
                write_rows(MANIFEST, FIELDS, rows)
            print(f"{split} {city}: {count}/{TARGET[split]} complete drives ({len(available)} candidates)", flush=True)
            if count != TARGET[split]:
                raise RuntimeError(f"Too few complete drives for {split} {city}")


if __name__ == "__main__":
    main()
