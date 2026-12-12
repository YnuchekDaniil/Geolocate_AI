"""Calibrate stronger global estimates and measure their precision separately."""
import json
from itertools import product

import numpy as np
import torch

from evaluation.benchmark_streetclip_alternatives import full_baseline
from evaluation.benchmark_streetclip_context import correct
from evaluation.benchmark_streetclip_country_ranking import OUTPUT as COUNTRY_REPORT, calibration, query_for, saved_vectors
from evaluation.city_coverage import read_rows
from evaluation.collect_world_streets_holdout import MANIFEST as WORLD
from evaluation.global_street_samples import samples
from models.streetclip_support import classify, score_margins
from utils import ROOT, StreetGeolocator

OUTPUT = ROOT / "output/streetclip_support"
NAMES = ("country", "city")
TARGETS = {"country": .85, "city": .70}


def evidence(model, cases, geometry=(), previous=None):
    result = []
    for key, expected, vector in cases:
        if key in geometry:
            continue
        query = query_for(vector)
        place = full_baseline(model, query, vector)
        if previous is not None and [place.city, place.country] != previous[key]["new"]:
            raise ValueError(f"{key}: the production baseline has changed")
        margins = score_margins(model, query, place)
        if margins is not None:
            result.append(dict(image_id=key, expected=expected, named=[place.city, place.country],
                               margins=margins, correct=correct(place, expected)))
    return result


def metrics(rows, level, threshold):
    j = NAMES.index(level)
    marked = [r for r in rows if classify(r["margins"], {level: threshold})[level]]
    baseline = sum(r["correct"][j] for r in rows)
    successes = sum(r["correct"][j] for r in marked)
    return dict(eligible=len(rows), eligible_correct=baseline, strong=len(marked), strong_correct=successes,
                weak=len(rows) - len(marked), weak_correct=baseline - successes,
                strong_precision=round(successes / len(marked), 4) if marked else 0.,
                overall_precision=round(baseline / len(rows), 4))


def fit(rows):
    settings = {}
    for level in NAMES:
        best = (0, 0)
        options = [(t,) for t in (0., .2, .4, .65, .9, 1.2, 1.6, 2.2, 3.2)]
        if level == "city":
            options = product((.15, .4, .7, 1.1, 1.6), (.1, .25, .5, .8, 1.3, 2.))
        for threshold in options:
            result = metrics(rows, level, threshold)
            precision = result["strong_precision"]
            if result["strong"] < 15 or precision < max(TARGETS[level], result["overall_precision"] + .08):
                continue
            score = result["strong"], precision
            if score > best:
                best, settings[level] = score, threshold
    return settings


@torch.inference_mode()
def main():
    model = StreetGeolocator()
    old = [(r["image_id"], r["expected"], vector) for r, _, vector in samples()]
    training = list(calibration(model, {str(key) for key, _, _ in old}))
    train = evidence(model, ((str(i), gold, vec) for i, (gold, vec) in enumerate(training)))
    settings = fit(train)
    print(f"Frozen thresholds: {settings} on {len(train)} text decisions", flush=True)
    current = read_rows(WORLD)
    fixed = [(r["image_id"], [r["city"], r["country"]], vec)
             for r, vec in zip(current, saved_vectors("holdout", current), strict=True)]
    previous = json.loads((COUNTRY_REPORT / "test_guarded.json").read_text(encoding="utf-8"))["predictions"]
    prior = {group: {x["image_id"]: x for x in rows} for group, rows in previous.items()}
    archive = ROOT / "output/streetclip_country_confirmation/pipeline_overlay_test.json"
    geometry = {r["image_id"] for r in json.loads(archive.read_text(encoding="utf-8"))["predictions"]
                if r["geometry_after"]}
    datasets = {"validation": train, "world": evidence(model, fixed, previous=prior["world"]),
                "earlier_world": evidence(model, old, geometry, prior["earlier_world"])}
    result = {key: {level: metrics(rows, level, cfg) for level, cfg in settings.items()}
              for key, rows in datasets.items()}
    passed = {}
    for level in settings:
        passed[level] = all(result[group][level]["strong"] >= 8
                            and result[group][level]["strong_precision"] >= max(
                                TARGETS[level] - .07, result[group][level]["overall_precision"] + .08
                            ) for group in ("world", "earlier_world"))
    report = dict(settings=settings, passes_comparison=passed, metrics=result)
    OUTPUT.mkdir(exist_ok=True)
    for rows in datasets.values():
        for row in rows:
            row["support"] = classify(row["margins"], settings)
            row["margins"] = [round(x, 6) if np.isfinite(x) else None for x in row["margins"]]
    (OUTPUT / "test.json").write_text(json.dumps(dict(**report, predictions=datasets), indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
