"""Fit country reranking on calibration drives and replay both frozen suites."""
import json
import sys
from itertools import product

import numpy as np
import torch

from evaluation.benchmark_geographic_city_ranking import OUTPUT as CITY_REPORT, measures, outcomes
from evaluation.benchmark_streetclip_context import correct, top3
from evaluation.benchmark_streetclip_country_confirmation import commons_training
from evaluation.city_coverage import read_rows
from evaluation.collect_world_streets_holdout import MANIFEST as WORLD
from evaluation.collect_world_streets_validation import MANIFEST as VALIDATION
from evaluation.global_street_samples import samples
from models.streetclip_country_ranking import CountryRanking
from models.streetclip_geographic_city import CITY_RANKING_SETTINGS
from utils import EXPERIMENTS, ROOT, StreetGeolocator

OUTPUT = ROOT / "output/streetclip_country_ranking"


def saved_vectors(name, rows):
    with np.load(CITY_REPORT / f"{name}_vectors.npz", allow_pickle=False) as data:
        if not np.array_equal(data["ids"], [r["image_id"] for r in rows]):
            raise ValueError(f"{name} descriptor IDs do not match the manifest")
        return data["vectors"]


def calibration(model, old_ids):
    sources = read_rows(VALIDATION)
    heldout = read_rows(WORLD)
    for field in ("image_id", "sequence_id"):
        if {r[field] for r in sources}.intersection(r[field] for r in heldout):
            raise ValueError(f"Overlap in {field}")
    for row, vector in zip(sources, saved_vectors("validation", sources), strict=True):
        yield (row["city"], row["country"]), vector
    for gold, _, vector in commons_training(model, old_ids):
        yield gold, vector
    with np.load(EXPERIMENTS / "streetclip_retrieval/val_flat_embeddings.npz", allow_pickle=False) as data:
        for city in ("Minsk", "Grodno"):
            indices = np.flatnonzero(data["cities"] == city)
            _, distinct = np.unique(data["sequence_ids"][indices], return_index=True)
            selected = np.random.default_rng(413).permutation(indices[distinct])[:18]
            for idx in selected:
                yield ("Hrodna" if city == "Grodno" else city, "Belarus"), data["embeddings"][idx]


def query_for(vector):
    return torch.from_numpy(vector.astype(np.float32, copy=False))[None]


def raw_prediction(model, query):
    location = model.rank_query(query)
    return model.geographic_city_ranking.rank(query, location, CITY_RANKING_SETTINGS)


def baseline(model, query, vector):
    text = model.rank_query(query)
    place = model.multinational_location(vector, model.regional_location(vector, text))
    place = model.confirm_reference_country(vector, text, place)
    return model.geographic_city_ranking.rank(query, place, CITY_RANKING_SETTINGS)


def fit(model, data, guarded):
    countries = sorted({gold[1] for gold, _ in data})
    means = {country: np.stack([v for gold, v in data if gold[1] == country]).mean(axis=0)
             for country in countries}
    contexts = {country: CountryRanking(model, query_for(np.stack([v for key, v in means.items()
                                                                   if key != country]).mean(0)))
                for country in countries}
    prepared = []
    for gold, v in data:
        query = query_for(v)
        place = raw_prediction(model, query)
        prepared.append((gold, place, contexts[gold[1]].evidence(query, place)))
    print(f"Calibration evidence ready: {len(prepared)} photos", flush=True)
    counts = {country: sum(gold[1] == country for gold, _ in data) for country in countries}
    weights = np.array([1 / counts[gold[1]] for gold, _, _ in prepared])
    before = np.array([correct(place, gold) for gold, place, _ in prepared], dtype=float)
    best_key, best_config = (0., 0., 0.), None
    city_limits = (.45, .85, 1.4) if guarded else (None,)
    for city, centered, margin, max_lead, city_lead in product(
        (0., .3, .65, 1.), (0., .35, .7), (.2, .65), (1., 2.5), city_limits
    ):
        settings = dict(city_weight=city, centering=centered, margin=margin, max_lead=max_lead)
        if guarded:
            settings.update(require_alternative=True, max_city_lead=city_lead)
        after = np.array([correct(CountryRanking.rank(place, signal, **settings), gold)
                          for gold, place, signal in prepared], dtype=float)
        country_gain, city_gain = weights @ (after - before)
        if (after.sum(axis=0) < before.sum(axis=0)).any() or city_gain < 0:
            continue
        key = country_gain, city_gain, -city - centered
        if key > best_key:
            best_key, best_config = key, settings
    background = np.stack(list(means.values())).mean(0)
    return best_config, tuple(float(value / len(countries)) for value in best_key[:2]), background


def metrics(place, gold):
    country, city = correct(place, gold)
    return dict(country=country, city=city, top3=top3(place, gold))


@torch.inference_mode()
def main():
    guarded = "--guarded" in sys.argv[1:]
    model = StreetGeolocator()
    old = list(samples())
    settings, gain, background = fit(model, list(calibration(model, {str(r["image_id"]) for r, _, _ in old})), guarded)
    print(f"Frozen policy: {settings}, balanced gains: {gain}", flush=True)
    ranker = CountryRanking(model, query_for(background))

    def update(place, query):
        if not settings or place.method or place.regional_retrieval:
            return place
        return ranker.rank(place, ranker.evidence(query, place), **settings)

    archived = ROOT / "output/streetclip_country_confirmation/pipeline_overlay_test.json"
    geometry = {r["image_id"] for r in json.loads(archived.read_text(encoding="utf-8"))["predictions"]
                if r["geometry_after"]}
    previous = json.loads((CITY_REPORT / "test.json").read_text(encoding="utf-8"))
    old_reference = {r["image_id"]: r for r in previous["earlier_predictions"]}
    world_reference = {r["image_id"]: r for r in previous["world_predictions"]}
    world = read_rows(WORLD)
    results = {"world": [], "earlier_world": []}
    for row, vector in zip(world, saved_vectors("holdout", world), strict=True):
        query = query_for(vector)
        place = baseline(model, query, vector)
        if [place.city, place.country] != world_reference[row["image_id"]]["new"]:
            raise ValueError(f"Current world prediction mismatch for {row['image_id']}")
        candidate = update(place, query)
        results["world"].append(dict(image_id=row["image_id"], expected=[row["city"], row["country"]],
                                     old=[place.city, place.country], new=[candidate.city, candidate.country],
                                     before=outcomes(row, place), after=outcomes(row, candidate)))
    print("60 street photos evaluated", flush=True)
    for row, _, vector in old:
        key, gold = row["image_id"], row["expected"]
        record = old_reference[key]
        if key in geometry:
            old_place = new_place = record["new"]
            before = after = record["after"]
        else:
            query = query_for(vector)
            place = baseline(model, query, vector)
            candidate = update(place, query)
            old_place, new_place = [place.city, place.country], [candidate.city, candidate.country]
            if old_place != record["new"]:
                raise ValueError(f"Current baseline mismatch for {key}")
            before, after = metrics(place, gold), metrics(candidate, gold)
        results["earlier_world"].append(dict(image_id=key, expected=gold, old=old_place, new=new_place,
                                             before=before, after=after))
    summaries = {key: measures(rows) for key, rows in results.items()}
    world_metrics = summaries["world"]
    approved = (settings is not None and world_metrics["after"]["country"] > world_metrics["before"]["country"]
                and all(group["after"][metric] >= group["before"][metric] for group in summaries.values()
                        for metric in ("country", "city", "top3"))
                and world_metrics["after"]["within_50_km"] >= world_metrics["before"]["within_50_km"]
                and world_metrics["after"]["median_km"] <= world_metrics["before"]["median_km"])
    report = dict(settings=settings, calibration_macro_gain=gain, metrics=summaries, passes_comparison=approved)
    OUTPUT.mkdir(exist_ok=True)
    suffix = "_guarded" if guarded else ""
    np.save(OUTPUT / f"background{suffix}.npy", background)
    (OUTPUT / f"test{suffix}.json").write_text(
        json.dumps(dict(**report, predictions=results), indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
