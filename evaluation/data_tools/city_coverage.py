import argparse
import csv
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain

import numpy as np
import pandas as pd
import shapely
from dotenv import dotenv_values
from shapely.geometry import box, shape

from dataset_builder.dataset_sampler import create_transformer
from evaluation.expand_belarus import EXPANSION, FIELDS, MANIFEST, download
from utils import DATASET, ROOT, reference_path

ARCHIVE = DATASET / "city_coverage_v1"
FRESH_TEST_SAMPLE = DATASET / "fresh_belarus_test_v1" / "sample.csv"
PLAN = ARCHIVE / "download_plan.csv"
INVENTORY = ARCHIVE / "inventory.csv"
ATTEMPTS = ARCHIVE / "download_attempts.csv"
REPORT = ROOT / "output" / "city_coverage"
CITIES = ("Minsk", "Grodno")
TARGET = 15
ROW_FIELDS = (*FIELDS, "path")
SOURCE_FIELDS = ("image_id", "sequence_id", "latitude", "longitude", "is_pano")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_rows(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def reserved_sequences():
    directory = DATASET / "spatial_splits_v2"
    sources = [directory / f"{split}.csv" for split in ("val", "test")]
    if FRESH_TEST_SAMPLE.is_file():
        sources.append(FRESH_TEST_SAMPLE)
    return {row["sequence_id"] for path in sources for row in read_rows(path)}


def projected_boundary(city):
    source = ROOT / "data" / "boundaries" / f"{city.lower()}.geojson"
    features = json.loads(source.read_text(encoding="utf-8"))["features"]
    boundary = shapely.union_all([shapely.make_valid(shape(feature["geometry"])) for feature in features])
    converter = create_transformer(city)
    return shapely.transform(boundary, converter.transform, interleaved=False), converter


def city_grid(boundary):
    x1, y1, x2, y2 = boundary.bounds
    cells = {}
    for x in range(math.floor(x1 / 1000), math.ceil(x2 / 1000)):
        for y in range(math.floor(y1 / 1000), math.ceil(y2 / 1000)):
            square = box(x * 1000, y * 1000, (x + 1) * 1000, (y + 1) * 1000)
            area = boundary.intersection(square).area
            if area > 0:
                cells[f"{x}_{y}"] = area / 1_000_000
    return cells


def attach_grid(frame, city, boundary, converter):
    data = frame.copy()
    x, y = converter.transform(data["longitude"].to_numpy(), data["latitude"].to_numpy())
    mask = shapely.intersects_xy(boundary, x, y)
    data = data.loc[mask].copy()
    x, y = x[mask], y[mask]
    ix, iy = np.floor(x / 1000).astype(int), np.floor(y / 1000).astype(int)
    data["city"] = city
    data["grid_cell_1km"] = [f"{a}_{b}" for a, b in zip(ix, iy)]
    data["spatial_block"] = [f"{a // 5}_{b // 5}" for a, b in zip(ix, iy)]
    data["subcell"] = (x % 1000 // 200).astype(int) * 5 + (y % 1000 // 200).astype(int)
    return data


def available_rows():
    legacy = [
        (row, reference_path(row["city"], row["image_id"]))
        for row in read_rows(DATASET / "metadata/images.csv")
        if row["city"] in CITIES and row["is_pano"].lower() == "false"
    ]
    extra = [
        (row, EXPANSION / "photos" / row["city"].lower() / f"{row['image_id']}.jpg")
        for row in read_rows(MANIFEST)
    ]
    coverage = [
        (row, ARCHIVE / "photos" / row["city"].lower() / f"{row['image_id']}.jpg")
        for row in (read_rows(INVENTORY) if INVENTORY.is_file() else [])
    ]
    for row, path in chain(legacy, extra, coverage):
        if path.is_file():
            yield {
                **{key: row[key] for key in ("image_id", "sequence_id", "city")},
                "latitude": float(row["latitude"]), "longitude": float(row["longitude"]),
                "path": path.relative_to(ROOT).as_posix(),
            }


def prioritize(frame, old, target):
    old_subcells = old.groupby(["grid_cell_1km", "subcell"]).size().to_dict()
    old_sequences = old.groupby(["grid_cell_1km", "sequence_id"]).size().to_dict()
    old_counts = old.groupby("grid_cell_1km").size().to_dict()
    frame = frame.sample(frac=1, random_state=451)
    frame = frame.groupby(["grid_cell_1km", "sequence_id", "subcell"], sort=False).head(target)
    for cell, group in frame.groupby("grid_cell_1km", sort=False):
        deficit = target - old_counts.get(cell, 0)
        if deficit <= 0:
            continue
        subcells = Counter({bucket: old_subcells.get((cell, bucket), 0) for bucket in range(25)})
        sequences = Counter()
        pool = group.to_dict("records")
        for number in range(min(deficit, len(pool))):
            best = min(range(len(pool)), key=lambda i: (
                old_sequences.get((cell, pool[i]["sequence_id"]), 0) + sequences[pool[i]["sequence_id"]],
                subcells[pool[i]["subcell"]],
            ))
            row = pool.pop(best)
            subcells[row["subcell"]] += 1
            sequences[row["sequence_id"]] += 1
            yield old_counts.get(cell, 0) + number, row


def plan(target):
    if not 10 <= target <= 25:
        raise ValueError("Target must be between 10 and 25")
    held = reserved_sequences()
    existing = pd.DataFrame(list(available_rows())).drop_duplicates("image_id")
    permanent = {"metadata HTTP 400", "metadata HTTP 404", "identity mismatch", "thumbnail unavailable"}
    bad = {
        row["image_id"] for row in read_rows(ATTEMPTS)
        if row["status"] in permanent
    } if ATTEMPTS.is_file() else set()
    selected, statistics, inventory = [], [], []
    previous = read_rows(INVENTORY) if INVENTORY.is_file() else []
    prior_plan = read_rows(PLAN) if PLAN.is_file() else []
    for city in CITIES:
        boundary, converter = projected_boundary(city)
        grid = city_grid(boundary)
        full_local = attach_grid(existing.loc[existing["city"] == city], city, boundary, converter)
        local = full_local.loc[~full_local["sequence_id"].isin(held)]
        inventory.extend(local.loc[:, list(ROW_FIELDS)].to_dict("records"))
        source = ROOT / "data" / "coverage" / f"images_{city.lower()}_v3_full.csv"
        candidates = pd.read_csv(source, dtype={"image_id": str, "sequence_id": str}, usecols=SOURCE_FIELDS)
        refreshed = ARCHIVE / "catalog_refresh.csv"
        if refreshed.is_file():
            latest = pd.read_csv(refreshed, dtype={"image_id": str, "sequence_id": str})
            candidates = pd.concat([candidates, latest.loc[latest["city"] == city, list(SOURCE_FIELDS)]], ignore_index=True)
        candidates = candidates.dropna(subset=["image_id", "sequence_id", "latitude", "longitude"])
        candidates = candidates.loc[
            ~candidates["is_pano"] & ~candidates["sequence_id"].isin(held)
        ].drop_duplicates("image_id")
        candidates = attach_grid(candidates, city, boundary, converter)
        known = set(existing["image_id"])
        options = candidates.loc[~candidates["image_id"].isin(known | bad)].copy()
        downloaded = local["grid_cell_1km"].value_counts()
        all_downloaded = full_local["grid_cell_1km"].value_counts()
        series_per_cell = local.groupby("grid_cell_1km")["sequence_id"].nunique()
        catalogued = candidates["grid_cell_1km"].value_counts()
        remaining = options["grid_cell_1km"].value_counts()
        options = options.loc[options["grid_cell_1km"].map(downloaded).fillna(0) < target]
        selected.extend(prioritize(options, local, target))
        for cell, portion in grid.items():
            n = int(downloaded.get(cell, 0))
            statistics.append({
                "city": city, "grid_cell_1km": cell, "fraction_inside_boundary": round(portion, 6),
                "available_in_catalog": int(catalogued.get(cell, 0)), "available_for_download": int(remaining.get(cell, 0)),
                "all_downloaded_images": int(all_downloaded.get(cell, 0)),
                "downloaded_reference_images": n, "reference_sequences": int(series_per_cell.get(cell, 0)),
                "short_of_10": max(10 - n, 0), "short_of_target": max(target - n, 0),
            })
        city_stats = [row for row in statistics if row["city"] == city]
        print(f"{city}: cells={len(grid)}, local={len(local)}, "
              f"cells with >=10={sum(not row['short_of_10'] for row in city_stats)}, "
              f"catalog has fewer than 10 including local in "
              f"{sum(row['downloaded_reference_images'] + row['available_for_download'] < 10 for row in city_stats)} cells",
              flush=True)

    rows = [row for _, row in sorted(selected, key=lambda item: item[0])]
    staged = []
    for row in rows:
        path = ARCHIVE / "photos" / row["city"].lower() / f"{row['image_id']}.jpg"
        staged.append(dict(row, path=path.relative_to(ROOT).as_posix()))
    archive_rows = {
        row["image_id"]: row for row in chain(previous, prior_plan, inventory, staged)
    }
    write_rows(INVENTORY, ROW_FIELDS, archive_rows.values())
    write_rows(PLAN, ROW_FIELDS, staged)
    write_rows(REPORT / "coverage_by_cell.csv", list(statistics[0]), statistics)
    print(f"Planned {len(staged)} downloads, starting with the least-covered cells", flush=True)


def fetch():
    token = dotenv_values(ROOT / ".env").get("MAPILLARY_ACCESS_TOKEN")
    if not token:
        raise RuntimeError("Mapillary token is unavailable")
    rows = read_rows(PLAN)
    for city in CITIES:
        (ARCHIVE / "photos" / city.lower()).mkdir(parents=True, exist_ok=True)
    counts = Counter()
    new_report = not ATTEMPTS.exists()
    with ATTEMPTS.open("a", encoding="utf-8", newline="") as log, ThreadPoolExecutor(max_workers=12) as pool:
        writer = csv.writer(log)
        if new_report:
            writer.writerow(["image_id", "status"])
        for i, (row, status) in enumerate(zip(
            rows, pool.map(lambda row: download(row, token, output=ROOT / row["path"]), rows), strict=True
        ), 1):
            writer.writerow((row["image_id"], status))
            counts[status] += 1
            if i % 250 == 0 or i == len(rows):
                log.flush()
                print(f"{i}/{len(rows)}: {dict(counts)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("plan", "download"))
    parser.add_argument("--target", type=int, default=TARGET)
    args = parser.parse_args()
    plan(args.target) if args.stage == "plan" else fetch()
