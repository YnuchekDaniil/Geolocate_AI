"""Verify the geometry-cap correction through normal image inference."""
import json
import os

import cv2
import numpy as np
import torch
from PIL import Image, ImageFile, ImageOps
from threadpoolctl import threadpool_limits

from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
from evaluation.benchmark_belarus_districts import MANIFEST, OUT as DISTRICT_RESULTS
from evaluation.benchmark_belarus_geometry_cap import OUTPUT
from evaluation.benchmark_belarus_geometry_consensus import comparison
from evaluation.city_coverage import read_rows
from evaluation.patch_consensus_belarus import saved
from evaluation.train_belarus import distances
from models.belarus_v2 import normalized_mean
from models.fused_belarus_geolocator import FusedBelarusGeolocator
from utils import ROOT


def save(name, value):
    (OUTPUT / f"{name}.json").write_text(json.dumps(value, indent=2), encoding="utf-8")


def photos(rows):
    result = []
    for row in rows:
        with Image.open(ROOT / row["path"]) as opened:
            result.append(ImageOps.exif_transpose(opened).convert("RGB"))
    return result


def point(value):
    return (value.latitude, value.longitude)


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    test = json.loads((OUTPUT / "test.json").read_text(encoding="utf-8"))
    cases = []
    for split in ("val", "test"):
        plan = saved(split)
        by_id = {key: i for i, key in enumerate(plan["image_ids"])}
        for item in test[split]["cases"]:
            case = by_id[item["image_id"]]
            cases.append(dict(image_id=item["image_id"], path=plan["query_paths"][case],
                              truth=plan["truth"][case].tolist(), split=split))
    engine = FusedBelarusGeolocator()
    images = photos(cases)
    live = []
    for row, image, patches in zip(cases, images, engine.patch_features(images), strict=True):
        vlad, mean = aggregate_vlad(patches, engine.centers), normalized_mean(patches)
        os.environ["GEOLOCATE_PRESERVE_GEOMETRY"] = "0"
        baseline = engine.locate_encoded(image, vlad, mean)
        os.environ["GEOLOCATE_PRESERVE_GEOMETRY"] = "1"
        revised = engine.locate_encoded(image, vlad, mean)
        coordinates = np.array([point(baseline), point(revised)])
        before, after = distances(np.broadcast_to(row["truth"], coordinates.shape), coordinates)
        live.append(dict(image_id=row["image_id"], split=row["split"], before_m=before, after_m=after,
                         geometrically_verified=revised.geometrically_verified, matches=len(revised.matches)))
        print(f"{row['image_id']}: {before:.0f} to {after:.0f} m", flush=True)
    save("recovered_live_cases", live)
    rows = read_rows(MANIFEST)
    records = json.loads((DISTRICT_RESULTS / "new_predictions.json").read_text(encoding="utf-8"))["predictions"]
    if set(records) != {row["image_id"] for row in rows} or len(rows) != 60:
        raise ValueError("No matching archived visual baseline for the 60 sealed photos")
    base = np.asarray([records[row["image_id"]]["base"] for row in rows])
    revised = []
    manual = []
    for start in range(0, len(rows), 6):
        chunk = rows[start:start + 6]
        images = photos(chunk)
        for i, (row, image, patches) in enumerate(zip(chunk, images, engine.patch_features(images), strict=True), start):
            vlad, mean = aggregate_vlad(patches, engine.centers), normalized_mean(patches)
            os.environ["GEOLOCATE_PRESERVE_GEOMETRY"] = "1"
            answer = engine.locate_encoded(image, vlad, mean)
            current = point(answer)
            # Reproduce the baseline independently whenever the live point differs.
            if distances(base[i:i + 1], np.asarray([current]))[0] > 4:
                os.environ["GEOLOCATE_PRESERVE_GEOMETRY"] = "0"
                old = engine.locate_encoded(image, vlad, mean)
                base[i] = point(old)
                manual.append(row["image_id"])
            revised.append(current)
        print(f"Fresh: {len(revised)}/60", flush=True)
    plan = dict(city=np.asarray([r["city"] for r in rows]), spatial_blocks=[r["spatial_block"] for r in rows],
                truth=np.asarray([(float(r["latitude"]), float(r["longitude"])) for r in rows]))
    found = comparison(plan, base, np.asarray(revised))
    found.update(photos=len(rows), baseline_replayed=manual)
    save("fresh_live", found)
    print(f"Fresh: {found['rescued']} recovered, {found['lost']} lost", flush=True)


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
