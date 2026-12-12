"""Calibrate region pooling and evaluate it without changing primary coordinates."""
import json
from itertools import product

import numpy as np
import torch

from evaluation.audit_current_world_regions import catalog_regions
from evaluation.benchmark_global_course import region_key
from evaluation.benchmark_streetclip_alternatives import full_baseline
from evaluation.benchmark_streetclip_country_ranking import OUTPUT as COUNTRY_REPORT, calibration, query_for, saved_vectors
from evaluation.city_coverage import read_rows
from evaluation.collect_world_streets_holdout import MANIFEST as WORLD
from evaluation.compare_global_search import city_key
from evaluation.global_street_samples import samples
from models.streetclip_regions import RegionRanking
from utils import ROOT, StreetGeolocator

OUTPUT = ROOT / "output/streetclip_regions"


def matching(country, region, expected_country, expected_region):
    return country == expected_country and bool(region) and region_key(region) == region_key(expected_region)


def prepare(model, ranker, cases, truth, geometry=(), previous=None):
    rows = []
    for key, gold, vector in cases:
        expected = truth.get((gold[1], city_key(gold[0])))
        if not expected:
            continue
        if key in geometry:
            city, nation = previous[key]["new"]
            outcome = model.catalog[nation][city]
            rows.append((key, gold, expected, outcome, None))
            continue
        query = query_for(vector)
        outcome = full_baseline(model, query, vector)
        if previous is not None and [outcome.city, outcome.country] != previous[key]["new"]:
            raise ValueError(f"{key}: the production baseline has changed")
        rows.append((key, gold, expected, outcome, ranker.evidence(query, outcome)))
    return rows


def evaluate(ranker, rows, settings):
    report = []
    for key, gold, expected, before, signs in rows:
        outcome = ranker.rank(before, signs, **settings) if settings else before
        prediction = outcome.region_estimate or outcome.region
        report.append(dict(image_id=key, expected=gold, expected_region=expected,
                           city=before.city, country=before.country, city_region=before.region, region=prediction,
                           before=matching(before.country, before.region, gold[1], expected),
                           after=matching(outcome.country, prediction, gold[1], expected)))
    return report


def fit(ranker, rows):
    countries = [gold[1] for _, gold, _, _, _ in rows]
    weights = np.array([1. / countries.count(country) for country in countries])
    weights /= weights.sum()
    before = np.array([r["before"] for r in evaluate(ranker, rows, None)], dtype=float)
    best, choice = (0., 0, 0), None
    for temp, density, text, margin, maximum in product(
        (.65, 1.15), (0., .45, .8), (0., .20, .5, .8), (.2, .5, .9), (.55, 1.1, 2.0)
    ):
        config = dict(temperature=temp, density=density, direct_weight=text, margin=margin, max_city_lead=maximum)
        predictions = evaluate(ranker, rows, config)
        after = np.array([r["after"] for r in predictions], dtype=float)
        changes = sum(r["city_region"] != r["region"] for r in predictions)
        score = float(weights @ (after - before)), int(after.sum() - before.sum()), -changes
        if after.sum() >= before.sum() and score > best:
            best, choice = score, config
    return choice


def summarize(rows):
    return dict(images=len(rows), before=sum(r["before"] for r in rows), after=sum(r["after"] for r in rows),
                changed=sum(r["city_region"] != r["region"] for r in rows),
                rescued=sum(r["after"] and not r["before"] for r in rows),
                lost=sum(r["before"] and not r["after"] for r in rows))


@torch.inference_mode()
def main():
    model = StreetGeolocator()
    ranker = RegionRanking(model)
    truth = catalog_regions()
    old = [(r["image_id"], r["expected"], vector) for r, _, vector in samples()]
    source = list(calibration(model, {str(key) for key, _, _ in old}))
    train = prepare(model, ranker, ((str(i), g, v) for i, (g, v) in enumerate(source)), truth)
    settings = fit(ranker, train)
    print(f"Frozen validation policy: {settings}", flush=True)
    current = read_rows(WORLD)
    fixed = [(r["image_id"], [r["city"], r["country"]], vec)
             for r, vec in zip(current, saved_vectors("holdout", current), strict=True)]
    previous = json.loads((COUNTRY_REPORT / "test_guarded.json").read_text(encoding="utf-8"))["predictions"]
    prior = {group: {x["image_id"]: x for x in rows} for group, rows in previous.items()}
    archive = ROOT / "output/streetclip_country_confirmation/pipeline_overlay_test.json"
    geometry = {r["image_id"] for r in json.loads(archive.read_text(encoding="utf-8"))["predictions"]
                if r["geometry_after"]}
    datasets = {"validation": train, "world": prepare(model, ranker, fixed, truth, previous=prior["world"]),
                "earlier_world": prepare(model, ranker, old, truth, geometry, prior["earlier_world"])}
    predictions = {group: evaluate(ranker, rows, settings) for group, rows in datasets.items()}
    result = {key: summarize(rows) for key, rows in predictions.items()}
    if result["world"]["before"] != 35 or result["earlier_world"]["before"] != 52:
        raise ValueError("The region audit baseline has changed")
    passed = (settings is not None and result["world"]["after"] > result["world"]["before"]
              and result["earlier_world"]["after"] >= result["earlier_world"]["before"])
    report = dict(settings=settings, passes_comparison=passed, metrics=result)
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "test.json").write_text(json.dumps(dict(**report, predictions=predictions), indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
