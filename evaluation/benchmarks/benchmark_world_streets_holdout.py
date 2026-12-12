"""Audit the production world search on separate, GPS-labelled street drives."""
import json
from collections import Counter

import numpy as np
import torch
from PIL import Image, ImageOps

from dataset_builder.dinov2_vlad_retrieval import haversine_m
from evaluation.benchmark_streetclip_context import correct, top3
from evaluation.city_coverage import read_rows, write_rows
from evaluation.collect_world_streets_holdout import MANIFEST, PER_CITY, PLACES
from evaluation.compare_global_search import city_key
from models.streetclip_semantics import script_country_scores
from utils import ROOT, StreetGeolocator

OUTPUT = ROOT / "output/world_streets_holdout"


def verify_split(rows, model):
    observed = Counter((r["region"], r["country"], r["city"]) for r in rows)
    if observed != Counter({place: PER_CITY for place in PLACES}):
        raise ValueError(f"Incomplete or unbalanced evaluation set: {observed}")
    for field in ("image_id", "sequence_id"):
        ids = {r[field] for r in rows}
        if len(ids) != len(rows):
            raise ValueError(f"Repeated {field} in the test set")
        for index in (model.visual_index, model.multinational_index):
            if index is not None and ids.intersection(map(str, index[f"{field}s"])):
                raise ValueError(f"Evaluation overlaps the application index in {field}")


def summarize(rows):
    count = len(rows)
    return {
        "photos": count,
        **{field: sum(row[field] for row in rows) for field in (
            "country_correct", "city_correct", "top3_correct", "country_in_text_top3", "text_country_correct",
            "text_city_correct", "bare_country_correct", "city_correct_given_true_country", "geometry_override",
            "correct_country_lost_after_text", "wrong_country_rescued_after_text",
            "correct_country_lost_by_script", "wrong_country_rescued_by_script",
        )},
        "median_error_km": round(float(np.median([row["error_km"] for row in rows])), 1),
        "within_50_km": sum(row["error_km"] <= 50 for row in rows),
    }


def country_pairs(rows):
    counts = Counter((r["country"], r["prediction_country"]) for r in rows if not r["country_correct"])
    return [dict(expected=src, predicted=dst, count=n) for (src, dst), n in
            sorted(counts.items(), key=lambda item: (-item[1], item[0]))]


@torch.inference_mode()
def main():
    model = StreetGeolocator()
    sources = read_rows(MANIFEST)
    verify_split(sources, model)
    rows = []
    for source in sources:
        country, city = source["country"], source["city"]
        gold = city, country
        with Image.open(ROOT / source["path"]) as raw:
            photo = ImageOps.exif_transpose(raw).convert("RGB")
        result, vector = model.locate(photo)
        query = torch.from_numpy(vector)[None]
        text = model.rank_query(query)
        country_scores = script_country_scores(model, query, model.legacy_features, model.legacy_countries)
        bare_country = model.legacy_countries[int((query @ model.legacy_features.T).argmax())]
        position = int((country_scores > country_scores[model.legacy_countries.index(country)]).sum()) + 1
        # This isolates city ranking from errors made when choosing the country.
        true_city_guess = tuple(model.catalog[country])[int((query @ model.names_features(country).T).argmax())]
        country_correct, city_correct = correct(result, gold)
        text_country_correct, text_city_correct = correct(text, gold)
        error_km = haversine_m(float(source["latitude"]), float(source["longitude"]),
                              result.latitude, result.longitude) / 1000
        rows.append(dict(**source, source_url=f"https://www.mapillary.com/app/?pKey={source['image_id']}",
                         prediction_country=result.country, prediction_city=result.city,
                         prediction_latitude=result.latitude, prediction_longitude=result.longitude,
                         text_country=text.country, text_city=text.city, bare_country=bare_country,
                         true_country_text_rank=position, city_guess_when_country_known=true_city_guess,
                         alternatives=list(result.alternatives), country_correct=country_correct, city_correct=city_correct,
                         top3_correct=top3(result, gold), country_in_text_top3=position <= 3,
                         text_country_correct=text_country_correct, text_city_correct=text_city_correct,
                         bare_country_correct=bare_country == country,
                         correct_country_lost_by_script=bare_country == country and not text_country_correct,
                         wrong_country_rescued_by_script=bare_country != country and text_country_correct,
                         city_correct_given_true_country=city_key(true_city_guess) == city_key(city),
                         geometry_override=bool(result.method),
                         correct_country_lost_after_text=text_country_correct and not country_correct,
                         wrong_country_rescued_after_text=country_correct and not text_country_correct,
                         error_km=round(float(error_km), 3)))
        if len(rows) % PER_CITY == 0:
            print(f"{country} / {city}: {len(rows)}/{len(sources)}", flush=True)
    groups = {country: summarize([r for r in rows if r["country"] == country])
              for country in sorted({r["country"] for r in rows})}
    cities = {f"{city}, {country}": summarize([r for r in rows if r["city"] == city and r["country"] == country])
              for _, country, city in PLACES}
    report = dict(overall=summarize(rows), countries=groups, cities=cities, country_confusions=country_pairs(rows))
    OUTPUT.mkdir(exist_ok=True)
    write_rows(OUTPUT / "predictions.csv", tuple(rows[0]), rows)
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "cities"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
