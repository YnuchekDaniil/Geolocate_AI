"""Fit on separate cities and compare the selected StreetCLIP rule on frozen tests."""
import json
from itertools import product

import numpy as np
import torch
from PIL import Image, ImageOps

from dataset_builder.dinov2_vlad_retrieval import haversine_m
from evaluation.benchmark_streetclip_context import correct, top3
from evaluation.benchmark_world_streets_holdout import verify_split
from evaluation.city_coverage import read_rows
from evaluation.collect_world_streets_holdout import MANIFEST as WORLDS
from evaluation.collect_world_streets_validation import MANIFEST as VALIDATION, PER_CITY, PLACES
from evaluation.fit_streetclip_regional import encode
from evaluation.global_street_samples import samples
from models.streetclip_geographic_city import GeographicCityRanking
from utils import ROOT, StreetGeolocator

OUTPUT = ROOT / "output/streetclip_geographic_city"
PARAMETERS = ("population", "radius", "caption", "margin")


def vectors(model, rows, split):
    cache = OUTPUT / f"{split}_vectors.npz"
    ids = np.array([r["image_id"] for r in rows])
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as data:
            if np.array_equal(data["ids"], ids):
                return data["vectors"]
    chunks = []
    for start in range(0, len(rows), 12):
        batch = rows[start:start + 12]
        chunks.append(encode(model, [ROOT / r["path"] for r in batch]))
        print(f"{split} embeddings {start + len(batch)}/{len(rows)}", flush=True)
    array = np.concatenate(chunks)
    np.savez_compressed(cache, ids=ids, vectors=array)
    return array


def street_records(model, rows, split):
    for row, vector in zip(rows, vectors(model, rows, split), strict=True):
        query = torch.from_numpy(vector)[None]
        with Image.open(ROOT / row["path"]) as raw:
            photo = ImageOps.exif_transpose(raw).convert("RGB")
        previous, _ = model.locate_query(photo, query)
        yield row, query, previous


def outcomes(row, location):
    gold = row["city"], row["country"]
    coordinates = float(row["latitude"]), float(row["longitude"])
    country, city = correct(location, gold)
    return dict(country=country, city=city, top3=top3(location, gold),
                km=float(haversine_m(*coordinates, location.latitude, location.longitude) / 1000))


def measures(rows):
    def summary(key):
        distances = [r[key]["km"] for r in rows if "km" in r[key]]
        result = {field: sum(r[key][field] for r in rows) for field in ("city", "country", "top3")}
        if distances:
            result.update(within_10_km=sum(x <= 10 for x in distances), within_50_km=sum(x <= 50 for x in distances),
                          median_km=round(float(np.median(distances)), 2),
                          mean_log_km=float(np.log1p(distances).mean()))
        return result
    return dict(photos=len(rows), before=summary("before"), after=summary("after"))


def fit(ranker, calibration):
    prepared = []
    for row, query, previous in calibration:
        evidence = tuple(scores[0] for scores in ranker.evidence(query, previous.country))
        prepared.append((row, previous, evidence, outcomes(row, previous)))
    best = None
    champion = dict(population=0., radius=0, caption=0., margin=.2)
    for combination in product((0., .12, .25, .4, .6), (0, 35, 100), (0., .28), (.12, .42)):
        settings = dict(zip(PARAMETERS, combination, strict=True))
        supplied = []
        for row, previous, evidence, before in prepared:
            place = previous if previous.method or previous.regional_retrieval else ranker.select(
                previous.country, previous.city, evidence, settings)
            supplied.append(dict(before=before, after=outcomes(row, place)))
        summary = measures(supplied)
        pre, post = summary["before"], summary["after"]
        if post["city"] < pre["city"] or post["within_50_km"] < pre["within_50_km"]:
            continue
        metric = (post["city"] + post["within_50_km"], post["within_10_km"], -post["mean_log_km"],
                  -settings["population"], -settings["radius"], -settings["caption"], settings["margin"])
        if best is None or metric > best:
            champion, best = settings, metric
    return champion


def compare_streets(ranker, records, settings):
    predictions = []
    for row, query, old in records:
        new = ranker.rank(query, old, settings)
        predictions.append(dict(image_id=row["image_id"], expected=[row["city"], row["country"]],
                                old=[old.city, old.country], new=[new.city, new.country],
                                before=outcomes(row, old), after=outcomes(row, new)))
    return predictions


def previous_comparison(model, ranker, settings):
    path = ROOT / "output/streetclip_country_confirmation/pipeline_overlay_test.json"
    archived = {r["image_id"]: r for r in json.loads(path.read_text(encoding="utf-8"))["predictions"]}
    results = []
    for row, _, vector in samples():
        key, gold = row["image_id"], row["expected"]
        comparison = archived[key]
        if comparison["geometry_after"]:
            old = new = comparison["new"]
            values = dict(zip(("country", "city", "top3"), comparison["after"], strict=True))
            before = after = values
        else:
            query = torch.from_numpy(vector.astype(np.float32))[None]
            text = model.rank_query(query)
            original = model.multinational_location(vector, model.regional_location(vector, text))
            original = model.confirm_reference_country(vector, text, original)
            candidate = ranker.rank(query, original, settings)
            old, new = [original.city, original.country], [candidate.city, candidate.country]
            if old != comparison["new"]:
                raise ValueError(f"{key}: the earlier production baseline could not be reproduced")
            before = dict(zip(("country", "city"), correct(original, gold), strict=True), top3=top3(original, gold))
            after = dict(zip(("country", "city"), correct(candidate, gold), strict=True), top3=top3(candidate, gold))
        results.append(dict(image_id=key, expected=gold, old=old, new=new, before=before, after=after))
    return results


@torch.inference_mode()
def main():
    OUTPUT.mkdir(exist_ok=True)
    model = StreetGeolocator()
    ranker = GeographicCityRanking(model)
    validation, holdout = read_rows(VALIDATION), read_rows(WORLDS)
    expected = {(country, city) for _, country, city in PLACES}
    for field in ("image_id", "sequence_id"):
        keys = {row[field] for row in validation}
        if len(keys) != len(validation) or keys.intersection(row[field] for row in holdout):
            raise ValueError(f"Calibration and test drives overlap in {field}")
    if (len(validation) != len(PLACES) * PER_CITY
            or {(row["country"], row["city"]) for row in validation} != expected
            or expected.intersection((row["country"], row["city"]) for row in holdout)):
        raise ValueError("Calibration must use a complete set of other cities")
    verify_split(holdout, model)
    calibration = list(street_records(model, validation, "validation"))
    settings = fit(ranker, calibration)
    val = compare_streets(ranker, calibration, settings)
    print(f"Frozen calibration {settings}: {measures(val)}", flush=True)
    world = compare_streets(ranker, street_records(model, holdout, "holdout"), settings)
    legacy = previous_comparison(model, ranker, settings)
    print("Both independent comparisons completed", flush=True)
    groups = {c: measures([r for r in world if r["expected"][1] == c])
              for c in sorted({r["expected"][1] for r in world})}
    current, old = measures(world), measures(legacy)
    if (current["before"]["country"], current["before"]["city"], current["before"]["top3"]) != (47, 18, 24):
        raise ValueError("Frozen 60-photo baseline could not be reproduced")
    passes = (current["after"]["city"] > current["before"]["city"]
              and all(current["after"][field] >= current["before"][field]
                      for field in ("country", "top3", "within_50_km"))
              and current["after"]["median_km"] <= current["before"]["median_km"]
              and all(old["after"][field] >= old["before"][field] for field in ("country", "city", "top3")))
    report = dict(settings=settings, calibration=measures(val), world=current, earlier_world=old, countries=groups,
                  passes_comparison=passes, world_predictions=world, earlier_predictions=legacy)
    (OUTPUT / "test.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if not key.endswith("_predictions")},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
