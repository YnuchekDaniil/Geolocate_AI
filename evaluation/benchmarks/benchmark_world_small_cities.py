"""Tune a population-prior adjustment on calibration only and audit both holdouts."""
import json
from itertools import product

import numpy as np
import torch
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from dataset_builder.dinov2_vlad_retrieval import haversine_m
from evaluation.benchmark_streetclip_alternatives import full_baseline, hits
from evaluation.benchmark_streetclip_country_ranking import query_for, saved_vectors
from evaluation.city_coverage import read_rows
from evaluation.collect_world_small_cities import CALIBRATION, TEST
from evaluation.collect_world_streets_holdout import MANIFEST as FROZEN
from evaluation.collect_world_streets_validation import MANIFEST as EXISTING_CALIBRATION
from evaluation.compare_global_search import city_key
from evaluation.fit_streetclip_regional import encode
from models.streetclip_geographic_city import CITY_RANKING_SETTINGS
from models.streetclip_population_ranking import evidence, rank
from utils import ROOT, StreetGeolocator

OUTPUT = ROOT / "output/streetclip_small_cities"


def prepare(model, rows, vectors, *, fresh):
    result = []
    for row, vector in zip(rows, vectors, strict=True):
        query = query_for(vector)
        if fresh:
            with Image.open(ROOT / row["path"]) as photo:
                image = ImageOps.exif_transpose(photo).convert("RGB")
            place, _ = model.locate_query(image, query)
            place = model.geographic_city_ranking.rank(query, place, CITY_RANKING_SETTINGS)
            place = model.refine_country(query, place)
        else:
            place = full_baseline(model, query, vector)
        place = model.refine_alternatives(query, place)
        signal = evidence(model.geographic_city_ranking, query, place)
        result.append((row, place, signal))
    return result


def correct(row, location):
    return location.country == row["country"] and city_key(location.city) == city_key(row["city"])


def fit(small, existing):
    champion, best = None, (0, 0, 0)
    before = [sum(correct(row, p) for row, p, _ in data) for data in (small, existing)]
    for population, visual, prompt in product((0., .15, .3, .45, .8, 1.0), (.1, .3, .6, 1.), (-.25, 0., .3)):
        settings = dict(population_weight=population, visual_margin=visual, prompt_margin=prompt)
        outputs = [[rank(p, signal, **settings) for _, p, signal in data] for data in (small, existing)]
        gains = [sum(correct(row, new) for (row, _, _), new in zip(data, out, strict=True)) - count
                 for data, out, count in zip((small, existing), outputs, before, strict=True)]
        changes = sum(p.city != new.city for data, out in zip((small, existing), outputs, strict=True)
                      for (_, p, _), new in zip(data, out, strict=True))
        key = *gains, -changes
        if min(gains) >= 0 and key > best:
            champion, best = settings, key
    return champion


def measure(data, settings):
    predictions = []
    for row, previous, signal in data:
        candidate = rank(previous, signal, **settings) if settings else previous
        gold = row["city"], row["country"]
        details = dict(image_id=row["image_id"], expected=gold)
        for label, place in (("current", previous), ("candidate", candidate)):
            error = haversine_m(float(row["latitude"]), float(row["longitude"]), place.latitude, place.longitude)
            details[label] = dict(city=place.city, country=place.country, city_correct=correct(row, place),
                                  country_correct=place.country == row["country"], top3=hits(place, gold),
                                  distance_km=float(error / 1000))
        predictions.append(details)
    summary = {}
    for key in ("current", "candidate"):
        estimates = [r[key] for r in predictions]
        distances = np.array([r["distance_km"] for r in estimates])
        summary[key] = dict(photos=len(estimates), country=sum(r["country_correct"] for r in estimates),
                            city=sum(r["city_correct"] for r in estimates), top3=sum(r["top3"] for r in estimates),
                            within_50km=int((distances <= 50).sum()), median_km=float(np.median(distances)))
    changes = sum(r["current"]["city"] != r["candidate"]["city"] for r in predictions)
    return dict(summary=summary, changes=changes, predictions=predictions)


def fresh(model, rows, name):
    path = OUTPUT / f"{name}_vectors.npz"
    ids = [row["image_id"] for row in rows]
    if path.is_file():
        with np.load(path, allow_pickle=False) as archive:
            if np.array_equal(archive["ids"], ids):
                return archive["vectors"]
    vectors = encode(model, [ROOT / row["path"] for row in rows])
    np.savez_compressed(path, ids=ids, vectors=vectors)
    return vectors


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    OUTPUT.mkdir(exist_ok=True)
    val, test, existing, frozen = map(read_rows, (CALIBRATION, TEST, EXISTING_CALIBRATION, FROZEN))
    if len(val) != 24 or len(test) != 24:
        raise ValueError("Both small-city splits must have 24 independent series")
    for key in ("image_id", "sequence_id", "city"):
        if {r[key] for r in test} & {r[key] for r in (*val, *existing, *frozen)}:
            raise ValueError(f"{key} overlap in small-city benchmark")
    model = StreetGeolocator()
    a = prepare(model, val, fresh(model, val, "calibration"), fresh=True)
    b = prepare(model, existing, saved_vectors("validation", existing), fresh=False)
    settings = fit(a, b)
    print(f"Calibration selected: {settings}", flush=True)
    c = prepare(model, test, fresh(model, test, "holdout"), fresh=True)
    d = prepare(model, frozen, saved_vectors("holdout", frozen), fresh=False)
    results = {label: measure(data, settings) for label, data in
               (("small_calibration", a), ("earlier_calibration", b), ("small_holdout", c), ("frozen_world", d))}
    (OUTPUT / "test.json").write_text(json.dumps(dict(settings=settings, results=results), indent=2),
                                     encoding="utf-8")
    print({key: value["summary"] for key, value in results.items()}, flush=True)


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
