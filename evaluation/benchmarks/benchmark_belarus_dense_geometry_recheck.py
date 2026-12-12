"""Check if an original-gallery match was lost during late geometry verification."""
import json
from itertools import product

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from evaluation.benchmark_belarus_extended_words import recovered_baseline
from evaluation.benchmark_belarus_geometry_consensus import comparison
from evaluation.benchmark_belarus_spatial_ranking import baseline_inputs, gallery_fields, quality
from evaluation.benchmark_repeat_drives import extra
from evaluation.benchmark_street_gaps import geometry_path
from evaluation.train_belarus import distances
from evaluation.train_belarus_reranker import records
from models.belarus_geometry_recheck import dense_match
from models.dense_belarus import RELEASE as DENSE
from models.finetuned_retrieval import verified_position
from utils import ROOT

OUT = ROOT / "output/belarus_dense_geometry_recheck"


def read(split, extension, config, gallery, dense_end):
    plan, base, _, places = baseline_inputs(split, extension, config)
    baseline = recovered_baseline(split, plan["image_ids"], base)
    ordered = {r["image_id"]: (r, q) for r, q in records(split)}
    same = [ordered[key] for key in plan["image_ids"]]
    original = extra(split, same)
    inputs = []
    conflicts = []
    for i, (row, old) in enumerate(same):
        if old.geometry_verified:
            inputs.append(None)
            continue
        previous, confidence = original[i]
        with np.load(geometry_path(split, row["image_id"]), allow_pickle=False) as latest:
            rows, support = np.r_[previous, latest["rows"]], np.r_[confidence, latest["support"]]
        early = verified_position(gallery, previous, confidence, 16., 4.)
        final = verified_position(gallery, rows, support, 16., 4.)
        if early is not None and early[2][0] >= dense_end and final is None:
            error = distances(plan["truth"][i:i + 1], np.asarray([early[1]]))[0]
            conflicts.append(dict(image_id=str(row["image_id"]), kept_error_m=float(error)))
        inputs.append(None if plan["paused"][i] else (rows, support))
    return plan, baseline, places, inputs, conflicts


def results(gallery, dense_end, sample, settings):
    plan, base, places, inputs, conflicts = sample
    updated = base.copy()
    if settings:
        for i, item in enumerate(inputs):
            if item is not None:
                choice = dense_match(gallery, dense_end, *item, base[i], places[i], settings)
                if choice is not None:
                    updated[i] = choice[1]
    return updated, distances(plan["truth"], updated)


def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    gallery, extension, config = gallery_fields()
    with np.load(DENSE, allow_pickle=False) as archive:
        dense_end = len(archive["image_ids"])
    validation = read("val", extension, config, gallery, dense_end)
    val, base, *_ = validation
    before = distances(val["truth"], base)
    by_city = [val["city"] == city for city in np.unique(val["city"])]
    best, choice = (quality(before), 0), None
    for settings in product((16., 18., 20.), (4., 7., 10.), (4000., 12000., 30000.), (True, False)):
        updated, after = results(gallery, dense_end, validation, settings)
        key = quality(after), -int(np.any(base != updated, axis=1).sum())
        if (key > best and np.median(after) <= np.median(before)
                and all((after[m] <= 1000).sum() >= (before[m] <= 1000).sum() for m in by_city)):
            best, choice = key, settings
    print(f"Frozen validation policy: {choice}", flush=True)
    reports = {}
    for split, data in (("val", validation), ("test", read("test", extension, config, gallery, dense_end))):
        plan, base, _, _, conflicts = data
        updated, after = results(gallery, dense_end, data, choice)
        record = comparison(plan, base, updated)
        record.update(late_conflicts=conflicts, predictions=[
            dict(image_id=str(plan["image_ids"][i]), city=str(plan["city"][i]),
                 before_m=float(error), after_m=float(after[i]))
            for i, error in enumerate(distances(plan["truth"], base)) if np.any(base[i] != updated[i])])
        reports[split] = record
        print(f"{split}: {record['rescued']} recovered; {record['lost']} lost; "
              f"median {record['after']['median_m']:.0f} m; {len(conflicts)} late conflicts", flush=True)
    (OUT / "test.json").write_text(json.dumps(dict(settings=choice, **reports), indent=2), encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
