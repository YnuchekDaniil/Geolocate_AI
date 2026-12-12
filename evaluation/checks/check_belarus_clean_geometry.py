"""Replay the fixed regression suite against the pre-veto single-photo coordinates."""

import argparse
import json

import cv2
import numpy as np
import torch
from PIL import Image, ImageFile, ImageOps
from threadpoolctl import threadpool_limits

from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
from evaluation.check_belarus_dual_city import MANIFEST, OUT
from evaluation.check_belarus_fragment_search import MANIFEST as FRAGMENT_MANIFEST
from evaluation.benchmark_belarus_fragment_search import OUT as FRAGMENT_REPORTS
from evaluation.city_coverage import read_rows
from evaluation.train_belarus import distances
from evaluation.train_belarus_dual_city import summary
from models.belarus_v2 import normalized_mean
from models.fused_belarus_geolocator import FusedBelarusGeolocator
from utils import ROOT


@torch.inference_mode()
def main(independent=False):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    source = FRAGMENT_REPORTS if independent else OUT
    previous = json.loads((source / "fresh.json").read_text(encoding="utf-8"))["predictions"]
    rows = read_rows(FRAGMENT_MANIFEST if independent else MANIFEST)
    if [r["image_id"] for r in rows] != [p["image_id"] for p in previous]:
        raise ValueError("The regression data do not match the recorded baseline")
    engine = FusedBelarusGeolocator()
    engine.dual_city = engine.fragment_search = engine.minsk_reranker = engine.spatial_cell_settings = None
    engine.geometry_area_evidence = False
    cases = []
    for start in range(0, len(rows), 6):
        batch, images = rows[start:start + 6], []
        for row in batch:
            with Image.open(ROOT / row["path"]) as photo:
                images.append(ImageOps.exif_transpose(photo).convert("RGB"))
        for old, image, patches in zip(previous[start:start + 6], images, engine.patch_features(images), strict=True):
            result = engine.locate_encoded(image, aggregate_vlad(patches, engine.centers), normalized_mean(patches))
            cases.append(dict(image_id=old["image_id"], city=old["city"], before=old["before"],
                              after=[result.latitude, result.longitude], verified=result.geometrically_verified,
                              before_city=old.get("before_city"), after_city=result.city, gps=old["gps"]))
        print(f"Dashboard regression: {len(cases)}/{len(rows)}", flush=True)
    plan = dict(city=np.asarray([r["city"] for r in rows]), spatial_blocks=[r["spatial_block"] for r in rows],
                truth=np.asarray([r["gps"] for r in cases]))
    old, new = (np.asarray([r[key] for r in cases]) for key in ("before", "after"))
    results = summary(plan, old, new)
    for row, before, after in zip(cases, distances(plan["truth"], old), distances(plan["truth"], new), strict=True):
        row.update(before_m=float(before), after_m=float(after))
    results.update(cases=cases, photos=len(cases))
    name = "clean_geometry_independent.json" if independent else "clean_geometry_replay.json"
    (OUT / name).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Regression over 200 km: {results['over_200km']}; 1 km: {results['rescued']} rescued / {results['lost']} lost", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--independent", action="store_true", help="Use the separately archived fragment holdout")
    args = parser.parse_args()
    with threadpool_limits(4):
        main(args.independent)
