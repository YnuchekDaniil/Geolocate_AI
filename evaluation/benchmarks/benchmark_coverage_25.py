"""Measure the effect of the additional references independently of older releases."""
import json
from itertools import product

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from evaluation import city_coverage_features as features
from evaluation.belarus import error_summary
from evaluation.benchmark_fresh_belarus import paired_intervals
from evaluation.benchmark_belarus_salad import load, locate, REPORT as SALAD
from evaluation.benchmark_salad_scales import inputs, key, select, OUTPUT as SCALES
from evaluation.city_coverage import read_rows, reserved_sequences
from evaluation.coverage_25 import WORK, OUTPUT, gallery_rows
from evaluation.train_belarus import distances
from models.coverage_25 import RELEASE, describe_scores, summarize_point
from models.geolocator import LocalGeolocator
from utils import ROOT


def extra_index():
    held = reserved_sequences()
    existing = {str(r["image_id"]) for r in gallery_rows()}
    rows = [r for r in read_rows(WORK / "inventory.csv") if r["image_id"] not in existing and
            r["path"].startswith("data/dataset/city_coverage_25/photos/") and (ROOT / r["path"]).is_file()]
    if not rows:
        raise ValueError("No additional photos are available")
    if held.intersection(r["sequence_id"] for r in rows):
        raise ValueError("Additional reference contains a reserved capture sequence")
    features.CACHE = WORK / "features"
    features.CACHE.mkdir(exist_ok=True)
    if any(not features.feature_file(r["image_id"]).is_file() for r in rows):
        model = LocalGeolocator()
        features.describe_rows(rows, set(), model, set(), 8)
    return features.make_index(rows)


def split_inputs(split, index):
    from evaluation.benchmark_scene_consensus import sample_data

    plan, evidence = load(split)
    config = json.loads((SALAD / "validation.json").read_text(encoding="utf-8"))["chosen"]["configuration"]
    _, city, _ = locate(plan, evidence, config)
    if split == "val":
        _, baseline, candidates, support = inputs(split)
        settings = json.loads((SCALES / "test.json").read_text(encoding="utf-8"))["settings"]
        baseline = select(plan, baseline, candidates, support, **settings)
    else:
        with np.load(SCALES / "test_points.npz") as file:
            if not np.array_equal(file["ids"], plan["image_ids"]):
                raise ValueError("Test order differs from deployed baseline")
            baseline = file["points"]
    ids, queries = sample_data(split)
    if not np.array_equal(ids, plan["image_ids"]):
        raise ValueError("Query features differ from baseline")
    score = describe_scores(queries["embeddings"], queries["means"], index)
    return plan, baseline, score, city


def candidates(plan, base, scores, cities, index, radius):
    points = base.copy()
    strength = np.full(len(base), -np.inf)
    support = np.zeros(len(base), dtype=int)
    for i in np.flatnonzero(~plan["paused"]):
        points[i], strength[i], matched = summarize_point(index, scores[i], cities[i], base[i], radius)
        support[i] = len(matched)
    return points, strength, support, distances(base, points)


def apply(base, proposal, threshold, votes, cap, fraction):
    points, strength, support, move = proposal
    accepted = (strength >= threshold) & (support >= votes) & (move <= cap)
    return np.where(accepted[:, None], base + (points - base) * fraction, base)


def main():
    torch.set_num_threads(4)
    index = extra_index()
    plan, base, scores, cities = split_inputs("val", index)
    before = distances(plan["truth"], base)
    best_key, settings, validation = key(before), None, before
    for radius in (250, 500, 900):
        proposal = candidates(plan, base, scores, cities, index, radius)
        for gate in product((.35, .50, .60, .70), (2, 3), (800, 2000, 4000), (.5, 1.)):
            after = distances(plan["truth"], apply(base, proposal, *gate))
            if key(after) > best_key:
                best_key, settings, validation = key(after), (radius, *gate), after
    print("New photos indexed:", len(index["image_ids"]), "validation selection:", settings, flush=True)
    plan, base, scores, cities = split_inputs("test", index)
    after = apply(base, candidates(plan, base, scores, cities, index, settings[0]), *settings[1:]) if settings else base
    test_before, test_after = distances(plan["truth"], base), distances(plan["truth"], after)
    paired = [dict(city=str(city), spatial_block=str(block), dense_error_m=old, final_error_m=new)
              for city, block, old, new in zip(plan["city"], plan["spatial_blocks"], test_before, test_after, strict=True)]
    changed = np.any(after != base, axis=1)
    report = dict(new_photos=len(index["image_ids"]), settings=settings,
                  validation=dict(before=error_summary(before), after=error_summary(validation)),
                  test=dict(before=error_summary(test_before), after=error_summary(test_after),
                            changed=int(changed.sum()),
                            rescued=int(((test_before > 1000) & (test_after <= 1000)).sum()),
                            regressed=int(((test_before <= 1000) & (test_after > 1000)).sum()),
                            paired_95=paired_intervals(paired)["paired_improvement"]))
    (OUTPUT / "new_reference_test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez(OUTPUT / "new_reference_points.npz", ids=plan["image_ids"], points=after, changed=changed)
    print(json.dumps(report, indent=2), flush=True)
    if settings and key(test_after) > key(test_before) and np.median(test_after) <= np.median(test_before):
        temp = RELEASE.with_suffix(".tmp.npz")
        np.savez(temp, settings=json.dumps(settings), **index)
        temp.replace(RELEASE)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
