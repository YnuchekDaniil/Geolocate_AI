"""Check district consensus on archived rankings and a separate series holdout."""

import argparse
import json
from itertools import product
from unittest.mock import patch

import cv2
import numpy as np
import torch
from PIL import Image, ImageFile, ImageOps
from threadpoolctl import threadpool_limits

from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
from evaluation.benchmark_belarus_dense_geometry_recheck import OUT as LATE, read
from evaluation.benchmark_belarus_geometry_consensus import comparison
from evaluation.benchmark_belarus_spatial_ranking import gallery_fields, quality
from evaluation.check_belarus_minsk_reranker import MANIFEST
from evaluation.check_belarus_spatial_cells import MANIFEST as PRIOR, audit
from evaluation.city_coverage import read_rows
from evaluation.train_belarus import distances
from models.belarus_geometry_areas import merge_geometry_areas, refine, supported_areas
from models.belarus_spatial_ranking import coordinates
from models.belarus_v2 import normalized_mean
from models.dense_belarus import RELEASE as DENSE
from models.fused_belarus_geolocator import FusedBelarusGeolocator
from utils import ROOT

OUT = ROOT / "output/belarus_geometry_areas"


def archived():
    gallery, extension, config = gallery_fields()
    points = coordinates(gallery)
    with np.load(DENSE, allow_pickle=False) as index:
        start = len(index["image_ids"])
    recovered = json.loads((LATE / "late_geometry_live.json").read_text())
    result = {}
    settings = None
    for split in ("val", "test"):
        plan, base, places, inputs, _ = read(split, extension, config, gallery, start)
        ids = list(plan["image_ids"])
        for case in recovered[split]:
            loc = case["candidate"]
            base[ids.index(case["image_id"])] = loc["latitude"], loc["longitude"]
        signals = []
        for city, item in zip(places, inputs, strict=True):
            if item is None:
                signals.append([])
            else:
                rows, weights = item
                same = gallery["cities"][rows] == city
                picked = rows[same]
                signals.append(supported_areas(points[picked], gallery["sequence_ids"][picked], weights[same]))
        if split == "val":
            error = distances(plan["truth"], base)
            best = quality(error)
            masks = [plan["city"] == city for city in np.unique(plan["city"])]
            for candidate in product((19., 24., 30., 38.), (4., 8., 13.), (8., 14., 18.), (2500., 7000., 14000.), (.65, 1.)):
                updated = np.asarray([refine(p, rows, candidate) for p, rows in zip(base, signals, strict=True)])
                estimate = distances(plan["truth"], updated)
                if (quality(estimate) > best and np.median(estimate) <= np.median(error)
                        and all((estimate[m] <= 1000).sum() >= (error[m] <= 1000).sum() for m in masks)):
                    settings, best = candidate, quality(estimate)
            print(f"Frozen first-point rule: {settings}", flush=True)
        revised = np.asarray([refine(p, rows, settings) for p, rows in zip(base, signals, strict=True)]) if settings else base
        result[split] = comparison(plan, base, revised)
        print(f"{split}: rescued {result[split]['rescued']}; lost {result[split]['lost']}", flush=True)
    result["settings"] = settings
    (OUT / "archived.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


@torch.inference_mode()
def replay():
    engine = FusedBelarusGeolocator()
    rows = read_rows(MANIFEST)
    audit(rows, engine, exclusions=(PRIOR,))
    engine.geometry_area_evidence = True
    engine.spatial_cell_settings = engine.minsk_reranker = None
    results = []
    visual = None

    def trace(base, areas, geometric):
        nonlocal visual
        visual = tuple(areas)
        return merge_geometry_areas(base, areas, geometric)

    with patch("models.belarus_geometry_areas.merge_geometry_areas", trace):
        for start in range(0, len(rows), 6):
            group, photos = rows[start:start + 6], []
            for row in group:
                with Image.open(ROOT / row["path"]) as opened:
                    photos.append(ImageOps.exif_transpose(opened).convert("RGB"))
            for row, photo, tokens in zip(group, photos, engine.patch_features(photos), strict=True):
                visual = None
                vlad, mean = aggregate_vlad(tokens, engine.centers), normalized_mean(tokens)
                new = engine.locate_encoded(photo, vlad, mean)
                point = (new.latitude, new.longitude)
                before, old_areas = point, visual or ()
                truth = (float(row["latitude"]), float(row["longitude"]))
                results.append(dict(image_id=row["image_id"], city=row["city"], block=row["spatial_block"], truth=truth,
                                    before=before, after=point, old_areas=old_areas, new_areas=new.alternative_areas))
            print(f"Independent replay: {len(results)}/{len(rows)}", flush=True)
    plan = dict(city=np.asarray([r["city"] for r in results]), spatial_blocks=[r["block"] for r in results],
                truth=np.asarray([r["truth"] for r in results]))
    main = comparison(plan, np.asarray([r["before"] for r in results]), np.asarray([r["after"] for r in results]))
    for row in results:
        for tag, labels in (("before", "old_areas"), ("after", "new_areas")):
            points = np.asarray([row[tag], *row[labels]])
            row[f"best_{tag}_m"] = float(distances(np.broadcast_to(row["truth"], points.shape), points).min())
    area_counts = {city: [sum(r[f"best_{tag}_m"] <= 1000 for r in results if city == "all" or r["city"] == city)
                         for tag in ("before", "after")] for city in ("all", "Minsk", "Grodno")}
    print(area_counts, flush=True)
    (OUT / "independent_replay.json").write_text(json.dumps(dict(main=main, area_counts=area_counts, predictions=results),
                                                           indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    with threadpool_limits(4):
        replay() if args.replay else archived()
