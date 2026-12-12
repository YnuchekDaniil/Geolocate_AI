"""Fit the alternative list on separate drives and audit the frozen world tests."""
import json
import sys
from itertools import product

import numpy as np
import torch

from dataset_builder.dinov2_vlad_retrieval import haversine_m
from evaluation.benchmark_streetclip_country_ranking import (
    OUTPUT as COUNTRY_REPORT, baseline, calibration, query_for, saved_vectors,
)
from evaluation.city_coverage import read_rows
from evaluation.collect_world_streets_holdout import MANIFEST as WORLD
from evaluation.compare_global_search import city_key
from evaluation.global_street_samples import samples
from models.streetclip_alternatives import AlternativeRanking, resolve
from utils import ROOT, StreetGeolocator

OUTPUT = ROOT / "output/streetclip_alternatives"


def hits(location, gold):
    labels = [(location.city, location.country),
              *(label.rsplit(", ", 1) for label in location.alternatives)]
    return any(city_key(city) == city_key(gold[0]) and country == gold[1] for city, country in labels)


def closest(model, location, row):
    origin = float(row["latitude"]), float(row["longitude"])
    candidates = [location, *(place for label in location.alternatives if (place := resolve(model, label)))]
    return float(min(haversine_m(*origin, place.latitude, place.longitude) for place in candidates) / 1000)


def full_baseline(model, query, vector):
    return model.refine_country(query, baseline(model, query, vector))


def fit(ranker, data, protected):
    prepared = []
    for gold, vector in data:
        query = query_for(vector)
        place = full_baseline(ranker.encoder, query, vector)
        prepared.append((gold, place, ranker.evidence(query, place)))
    nations = [gold[1] for gold, _, _ in prepared]
    weights = np.array([1. / nations.count(country) for country in nations])
    weights /= weights.sum()
    before = np.array([hits(place, gold) for gold, place, _ in prepared], dtype=float)
    best, champion, champion_total = (0., 0, 0.), None, int(before.sum())
    for city, normalize, keep, distance, first in product(
        (.35, .75, 1.3, 2.), (0., .5, 1.), (0., .5, 1.2, 2.), (0., .6, 1.3, 2.5),
        (False, True) if protected else (False,)
    ):
        settings = dict(city_weight=city, normalize=normalize, keep=keep, distance_penalty=distance,
                        protect=protected, keep_first=first)
        after = np.array([hits(ranker.rank(place, evidence, **settings), gold)
                          for gold, place, evidence in prepared], dtype=float)
        if after.sum() < before.sum():
            continue
        metric = float(weights @ (after - before)), int(after.sum() - before.sum()), -distance
        if metric > best:
            best, champion, champion_total = metric, settings, int(after.sum())
    return champion, dict(images=len(prepared), before=int(before.sum()), after=champion_total,
                          macro_gain=best[0])


def trials(model, ranker, settings):
    previous = json.loads((COUNTRY_REPORT / "test_guarded.json").read_text(encoding="utf-8"))["predictions"]
    prior = {group: {x["image_id"]: x for x in rows} for group, rows in previous.items()}
    archived = ROOT / "output/streetclip_country_confirmation/pipeline_overlay_test.json"
    geometry = {r["image_id"] for r in json.loads(archived.read_text(encoding="utf-8"))["predictions"]
                if r["geometry_after"]}
    new = read_rows(WORLD)
    rows = {
        "world": [(row["image_id"], [row["city"], row["country"]], vec, row)
                  for row, vec in zip(new, saved_vectors("holdout", new), strict=True)],
        "earlier_world": [(r["image_id"], r["expected"], vec, None) for r, _, vec in samples()],
    }
    results = {}
    for group, cases in rows.items():
        predictions = []
        for key, gold, vector, gps in cases:
            archived_row = prior[group][key]
            if group == "earlier_world" and key in geometry:
                predictions.append(dict(image_id=key, expected=gold, primary=archived_row["new"], protected=True,
                                        before=archived_row["after"]["top3"], after=archived_row["after"]["top3"]))
                continue
            query = query_for(vector)
            place = full_baseline(model, query, vector)
            if [place.city, place.country] != archived_row["new"] or hits(place, gold) != archived_row["after"]["top3"]:
                raise ValueError(f"{key}: the production baseline does not match the previous benchmark")
            new_place = ranker.rank(place, ranker.evidence(query, place), **settings) if settings else place
            output = dict(image_id=key, expected=gold, primary=[place.city, place.country],
                          before=hits(place, gold), after=hits(new_place, gold),
                          old_alternatives=place.alternatives, new_alternatives=new_place.alternatives)
            if gps:
                output.update(closest_before_km=closest(model, place, gps), closest_after_km=closest(model, new_place, gps))
            predictions.append(output)
        results[group] = predictions
        print(f"{group}: {len(predictions)} photos", flush=True)
    return results


def summarize(rows):
    summary = dict(photos=len(rows), before=sum(r["before"] for r in rows), after=sum(r["after"] for r in rows),
                   rescued=sum(r["after"] and not r["before"] for r in rows),
                   lost=sum(r["before"] and not r["after"] for r in rows))
    for phase in ("before", "after"):
        distances = [r[f"closest_{phase}_km"] for r in rows if f"closest_{phase}_km" in r]
        if distances:
            summary[f"within_50_km_{phase}"] = sum(d <= 50 for d in distances)
            summary[f"closest_median_km_{phase}"] = round(float(np.median(distances)), 2)
    return summary


@torch.inference_mode()
def main():
    model = StreetGeolocator()
    ranker = AlternativeRanking(model)
    earlier_ids = {str(r["image_id"]) for r, _, _ in samples()}
    protected = "--protected" in sys.argv[1:]
    settings, validation = fit(ranker, list(calibration(model, earlier_ids)), protected)
    print(f"Frozen validation: {settings}, {validation}", flush=True)
    rows = trials(model, ranker, settings)
    summary = {k: summarize(v) for k, v in rows.items()}
    world, earlier = summary["world"], summary["earlier_world"]
    passed = (settings is not None and world["after"] > world["before"]
              and earlier["after"] >= earlier["before"]
              and world["within_50_km_after"] >= world["within_50_km_before"])
    result = dict(settings=settings, passes_comparison=passed, validation=validation, metrics=summary)
    OUTPUT.mkdir(exist_ok=True)
    filename = "protected_test.json" if protected else "test.json"
    (OUTPUT / filename).write_text(json.dumps(dict(**result, predictions=rows), indent=2, ensure_ascii=False),
                                   encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
