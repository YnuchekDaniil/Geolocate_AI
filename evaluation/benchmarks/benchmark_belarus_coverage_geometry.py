"""Test SIFT verification against the expanded reference gallery."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import cv2
import numpy as np
from PIL import Image, ImageFile, ImageOps
from threadpoolctl import threadpool_limits

from evaluation.belarus import error_summary
from evaluation.benchmark_belarus_spatial_ranking import baseline_inputs, quality
from evaluation.train_belarus import distances
from models.belarus_coverage_geometry import evidence, verify
from models.belarus_geometry import local_features
from models.coverage_25 import Coverage25Refinement
from utils import ROOT

OUTPUT = ROOT / "output/belarus_coverage_geometry"


def batch(split, coverage):
    index = coverage.index
    plan, base, scores, cities = baseline_inputs(split, index, coverage.settings)
    ids = plan["image_ids"]
    cache = OUTPUT / f"{split}_evidence.json"
    if cache.is_file():
        archived = json.loads(cache.read_text(encoding="utf-8"))
        if archived["ids"] == ids.tolist() and archived["gallery_ids"] == index["image_ids"].tolist():
            return plan, base, archived["signals"]
    signals = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, (path, city, paused) in enumerate(zip(plan["query_paths"], cities, plan["paused"], strict=True)):
            signal = None
            if not paused:
                with Image.open(ROOT / str(path)) as image:
                    query = local_features(ImageOps.exif_transpose(image))
                candidates, support = evidence(index, query, scores[i], city, pool)
                signal = candidates.tolist(), support.tolist()
            signals.append(signal)
            if (i + 1) % 50 == 0:
                print(f"{split} geometry: {i + 1}/{len(base)}", flush=True)
    cache.write_text(json.dumps(dict(ids=ids.tolist(), gallery_ids=index["image_ids"].tolist(), signals=signals)),
                     encoding="utf-8")
    return plan, base, signals


def apply(index, base, signals, settings):
    result = base.copy()
    if settings:
        for i, signal in enumerate(signals):
            if signal and (update := verify(index, tuple(np.asarray(x) for x in signal), *settings)) is not None:
                result[i] = update[1]
    return result


def fresh(coverage):
    import torch

    from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
    from evaluation.city_coverage import read_rows
    from evaluation.collect_belarus_final_holdout import MANIFEST
    from models.belarus_v2 import normalized_mean
    from models.coverage_25 import describe_scores
    from models.geolocator import LocalGeolocator

    local = ROOT / "output/belarus_expanded_salad/fresh_holdout.json"
    rows = json.loads(local.read_text(encoding="utf-8"))["predictions"]
    paths = {r["image_id"]: ROOT / r["path"] for r in read_rows(MANIFEST)}
    figures = OUTPUT / "fresh_evidence.json"
    ids = [row["image_id"] for row in rows]
    if figures.is_file():
        archived = json.loads(figures.read_text(encoding="utf-8"))
        if archived["ids"] == ids and archived["gallery_ids"] == coverage.index["image_ids"].tolist():
            return rows, archived["signals"]
    torch.set_num_threads(4)
    model = LocalGeolocator()
    signals = [None] * len(rows)
    active = [i for i, row in enumerate(rows) if not row["geometrically_verified"]]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(active), 6):
            batch = active[start:start + 6]
            photos = []
            for i in batch:
                with Image.open(paths[ids[i]]) as opened:
                    photos.append(ImageOps.exif_transpose(opened).convert("RGB"))
            for i, photo, patches in zip(batch, photos, model.patch_features(photos), strict=True):
                dino = describe_scores(aggregate_vlad(patches, model.centers), normalized_mean(patches), coverage.index)
                shortlist, strength = evidence(coverage.index, local_features(photo), dino, rows[i]["automatic_city"], pool)
                signals[i] = shortlist.tolist(), strength.tolist()
    figures.write_text(json.dumps(dict(ids=ids, gallery_ids=coverage.index["image_ids"].tolist(), signals=signals)),
                       encoding="utf-8")
    return rows, signals


def compare_fresh(coverage):
    rows, signals = fresh(coverage)
    report = OUTPUT / "test.json"
    if not report.is_file():
        print("Fresh geometry evidence saved; validation settings are pending", flush=True)
        return
    settings = json.loads(report.read_text(encoding="utf-8"))["settings"]
    truth = np.asarray([(r["latitude"], r["longitude"]) for r in rows])
    base = np.asarray([(r["predicted_latitude"], r["predicted_longitude"]) for r in rows])
    updated = apply(coverage.index, base, signals, settings)
    before, after = (distances(truth, points) for points in (base, updated))
    summary = dict(settings=settings, changed=int(np.any(base != updated, axis=1).sum()),
                   rescued=int(((before > 1000) & (after <= 1000)).sum()),
                   lost=int(((before <= 1000) & (after > 1000)).sum()),
                   before=error_summary(before), after=error_summary(after))
    (OUTPUT / "fresh.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary, flush=True)


def main():
    cv2.setNumThreads(1)
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    OUTPUT.mkdir(exist_ok=True)
    coverage = Coverage25Refinement()
    if "--fresh" in sys.argv[1:]:
        compare_fresh(coverage)
        return
    plan, base, signals = batch("val", coverage)
    best, settings = quality(distances(plan["truth"], base)), None
    for candidate in product((12., 16., 20., 24., 28.), (4., 7., 10.)):
        errors = distances(plan["truth"], apply(coverage.index, base, signals, candidate))
        if quality(errors) > best:
            best, settings = quality(errors), candidate
    print(f"Validation geometry settings: {settings}", flush=True)
    if settings:
        plan, base, signals = batch("test", coverage)
    else:
        plan, base, _, _ = baseline_inputs("test", coverage.index, coverage.settings)
        signals = []
    updated = apply(coverage.index, base, signals, settings)
    before, after = (distances(plan["truth"], point) for point in (base, updated))
    summary = dict(settings=settings, changed=int(np.any(base != updated, axis=1).sum()),
                   rescued=int(((before > 1000) & (after <= 1000)).sum()),
                   lost=int(((before <= 1000) & (after > 1000)).sum()),
                   before=error_summary(before), after=error_summary(after),
                   by_city={str(city): dict(before=error_summary(before[plan["city"] == city]),
                                           after=error_summary(after[plan["city"] == city]))
                            for city in np.unique(plan["city"])})
    (OUTPUT / "test.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
