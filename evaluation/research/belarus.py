import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from dataset_builder.dinov2_build_index import SPLITS_DIR, normalize_bool
from dataset_builder.dinov2_vlad_retrieval import TRAIN_PATH, haversine_m, spherical_centroid
from models.geolocator import VOCABULARY, LocalGeolocator
from utils import CITY_LABELS, ROOT, reference_path

OUTPUT = ROOT / "output" / "belarus_test"
THRESHOLDS_M = (100, 500, 1000, 2000, 5000, 10000)
SPLIT_FIELDS = ("image_id", "sequence_id", "grid_cell_1km", "spatial_block")


def read_split(name):
    with (SPLITS_DIR / f"{name}.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    ids = [row["image_id"] for row in rows]
    if not rows or len(set(ids)) != len(ids):
        raise ValueError(f"{name}: empty split or duplicate image IDs")
    for row in rows:
        if row["split"] != name or row["city"] not in CITY_LABELS:
            raise ValueError(f"{name}: invalid split/city for {row['image_id']}")
        if any(not row[field].strip() for field in SPLIT_FIELDS):
            raise ValueError(f"{name}: missing split identifier for {row['image_id']}")
        lat, lon = float(row["latitude"]), float(row["longitude"])
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError(f"{name}: invalid coordinates for {row['image_id']}")
    return rows


def check_isolation(test, splits):
    overlaps = {}
    for name, reference in splits.items():
        overlaps[name] = {}
        for field in SPLIT_FIELDS:
            shared = {row[field] for row in test} & {row[field] for row in reference}
            overlaps[name][field] = len(shared)
            if shared:
                raise ValueError(f"Test/{name} overlap in {field}: {len(shared)}")
    return overlaps


def validate_index(index, train):
    rows = {row["image_id"]: row for row in train if not normalize_bool(row["is_pano"])}
    if set(index["image_ids"]) != rows.keys():
        raise ValueError("Index IDs differ from the flat train split")
    for i, image_id in enumerate(index["image_ids"]):
        row = rows[image_id]
        for column, field in (
            ("cities", "city"), ("sequence_ids", "sequence_id"),
            ("grid_cells", "grid_cell_1km"), ("spatial_blocks", "spatial_block"),
        ):
            if index[column][i] != row[field]:
                raise ValueError(f"Index metadata mismatch for {image_id}: {column}")
        if not np.allclose(
            [index["latitudes"][i], index["longitudes"][i]],
            [float(row["latitude"]), float(row["longitude"])],
            rtol=0, atol=1e-9,
        ):
            raise ValueError(f"Index coordinates differ for {image_id}")


def error_summary(errors):
    errors = np.asarray(errors, dtype=float)
    if errors.size == 0:
        return None
    return {
        "mean_m": float(errors.mean()),
        "median_m": float(np.median(errors)),
        "p90_m": float(np.percentile(errors, 90)),
        "within": {
            str(limit): int(np.count_nonzero(errors <= limit))
            for limit in THRESHOLDS_M
        },
    }


def summarize(rows):
    correct = [row for row in rows if row["true_city"] == row["predicted_city"]]
    return {
        "images": len(rows),
        "sequences": len({row["sequence_id"] for row in rows}),
        "blocks": len({row["spatial_block"] for row in rows}),
        "city_correct": len(correct),
        "errors": error_summary([row["error_m"] for row in rows]),
        "correct_city_errors": error_summary([row["error_m"] for row in correct]),
        "center_baseline_errors": error_summary([row["center_error_m"] for row in rows]),
        "center_baseline_correct_city_errors": error_summary([row["center_error_m"] for row in correct]),
    }


def benchmark():
    splits = {name: read_split(name) for name in ("train", "val")}
    test = read_split("test")
    overlaps = check_isolation(test, splits)
    photos = [row for row in test if not normalize_bool(row["is_pano"])]
    if not photos:
        raise ValueError("No flat test images")
    paths = [reference_path(row["city"], row["image_id"]) for row in photos]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing flat test photos. First: {missing[0]}")

    geolocator = LocalGeolocator()
    validate_index(geolocator.index, splits["train"])
    index = geolocator.index
    centers = {}
    for city in CITY_LABELS:
        mask = index["cities"] == city
        centers[city] = spherical_centroid(index["latitudes"][mask], index["longitudes"][mask], np.ones(mask.sum()))

    results = []
    with threadpool_limits(limits=4):
        for number, (row, path) in enumerate(zip(photos, paths), 1):
            with Image.open(path, formats=["JPEG", "PNG"]) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            result = geolocator.locate(image)
            predicted = (result.latitude, result.longitude)
            actual = (float(row["latitude"]), float(row["longitude"]))
            if not (-90 <= predicted[0] <= 90 and -180 <= predicted[1] <= 180):
                raise ValueError(f"Invalid prediction: {row['image_id']}")
            results.append({
                "image_id": row["image_id"],
                "sequence_id": row["sequence_id"],
                "spatial_block": row["spatial_block"],
                "true_city": row["city"],
                "predicted_city": result.city,
                "true_latitude": actual[0],
                "true_longitude": actual[1],
                "predicted_latitude": predicted[0],
                "predicted_longitude": predicted[1],
                "error_m": haversine_m(*actual, *predicted),
                "center_error_m": haversine_m(*actual, *centers[result.city]),
                "gallery_images": len(result.matches),
                "mapillary_url": f"https://www.mapillary.com/app/?pKey={row['image_id']}",
            })
            if number % 25 == 0 or number == len(photos):
                print(f"Processed {number}/{len(photos)}", flush=True)

    confusion = Counter((row["true_city"], row["predicted_city"]) for row in results)
    summary = {
        "split": str((SPLITS_DIR / "test.csv").relative_to(ROOT).as_posix()),
        "train_images": len(index["image_ids"]),
        "test_rows": len(test),
        "excluded_panoramas": len(test) - len(photos),
        "overlap_counts": overlaps,
        "configuration": geolocator.config,
        "overall": summarize(results),
        "by_city": {city: summarize([row for row in results if row["true_city"] == city]) for city in CITY_LABELS},
        "confusion": {
            actual: {predicted: confusion[actual, predicted] for predicted in CITY_LABELS}
            for actual in CITY_LABELS
        },
        "inputs_sha256": {
            str(path.relative_to(ROOT).as_posix()): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (SPLITS_DIR / "test.csv", TRAIN_PATH, VOCABULARY)
        },
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    (OUTPUT / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["overall"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    benchmark()
