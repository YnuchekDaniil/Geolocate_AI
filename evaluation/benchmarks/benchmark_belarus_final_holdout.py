"""Replay the released local pipeline on new, sequence-disjoint street photos."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
from dataset_builder.dinov2_vlad_retrieval import haversine_m
from evaluation.city_coverage import read_rows
from evaluation.collect_belarus_final_holdout import FOLDER
from evaluation.train_belarus import distances
from models.belarus_v2 import normalized_mean
from models.fused_belarus_geolocator import FusedBelarusGeolocator
from utils import ROOT


def metrics(rows, field):
    errors = np.asarray([row[field] for row in rows])
    return dict(photos=len(rows), median_m=float(np.median(errors)),
                p90_m=float(np.percentile(errors, 90)), within_1km=int((errors <= 1000).sum()))


def describe_coverage(rows, galleries):
    closest = []
    for row in rows:
        nearest = np.inf
        for gallery in galleries:
            mask = gallery["cities"] == row["city"]
            coords = np.column_stack((gallery["latitudes"][mask], gallery["longitudes"][mask]))
            actual = np.broadcast_to((row["latitude"], row["longitude"]), coords.shape)
            errors = distances(actual, coords)
            nearest = min(nearest, errors.min(initial=np.inf))
        closest.append(nearest)
    return dict(closest_reference_median_m=float(np.median(closest)),
                closest_reference_within_100m=sum(d <= 100 for d in map(float, closest)),
                closest_reference_within_1km=sum(d <= 1000 for d in map(float, closest)),
                misses_with_reference_within_100m=sum(float(d) <= 100 and r["automatic_m"] > 1000
                                                       for r, d in zip(rows, closest, strict=True)))


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    rows = read_rows(FOLDER / "manifest.csv")
    if len(rows) != 60 or len({row["sequence_id"] for row in rows}) != len(rows):
        raise ValueError("Expected 60 independent series")
    model = FusedBelarusGeolocator()
    if model.salad is None or model.coverage_25 is None:
        raise RuntimeError("The complete local pipeline is unavailable")
    for index in (model.gallery, model.coverage_25.index):
        for field in ("image_id", "sequence_id"):
            if {r[field] for r in rows}.intersection(index[field + "s"]):
                raise ValueError(f"{field} overlaps the reference gallery")
    results = []
    for start in range(0, len(rows), 6):
        chunk = rows[start:start + 6]
        photos = []
        for row in chunk:
            with Image.open(ROOT / Path(row["path"])) as photo:
                photos.append(ImageOps.exif_transpose(photo).convert("RGB"))
        for row, image, patches in zip(chunk, photos, model.patch_features(photos), strict=True):
            vlad = aggregate_vlad(patches, model.centers)
            mean = normalized_mean(patches)
            automatic = model.locate_encoded(image, vlad, mean)
            city = row["city"]
            guided = automatic if automatic.city == city else model.locate_encoded(image, vlad, mean, city)
            lat, lon = float(row["latitude"]), float(row["longitude"])
            results.append(dict(image_id=row["image_id"], city=city, automatic_city=automatic.city,
                                latitude=lat, longitude=lon, predicted_latitude=automatic.latitude,
                                predicted_longitude=automatic.longitude,
                                automatic_m=float(haversine_m(lat, lon, automatic.latitude, automatic.longitude)),
                                guided_m=float(haversine_m(lat, lon, guided.latitude, guided.longitude)),
                                geometrically_verified=bool(automatic.geometrically_verified)))
        print(f"Local holdout: {len(results)}/{len(rows)}", flush=True)
    groups = {"all": results, **{c: [r for r in results if r["city"] == c] for c in ("Minsk", "Grodno")}}
    summary = {k: dict(automatic=metrics(v, "automatic_m"), guided=metrics(v, "guided_m"),
                       correct_city=sum(r["city"] == r["automatic_city"] for r in v),
                       coverage=describe_coverage(v, (model.gallery, model.coverage_25.index))) for k, v in groups.items()}
    report = ROOT / "output/belarus_expanded_salad/fresh_holdout.json"
    report.write_text(json.dumps(dict(summary=summary, predictions=results), indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
