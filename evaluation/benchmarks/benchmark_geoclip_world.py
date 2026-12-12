"""Compare GeoCLIP and a fixed GeoCLIP–StreetCLIP fusion on the same global queries."""
import json

import numpy as np
import torch
from PIL import Image, ImageOps

from evaluation.compare_global_search import city_key
from evaluation.global_street_samples import samples
from models.geoclip_world import GeoCLIPWorld, RELEASE, SETTINGS, guarded_prediction
from utils import ROOT, StreetGeolocator

OUTPUT = ROOT / "output/geoclip_world"


def describe(geoclip, rows):
    cache = OUTPUT / "embeddings"
    cache.mkdir(parents=True, exist_ok=True)
    pending = [(row["image_id"], path) for row, path, _ in rows
               if not (cache / f"{row['image_id']}.npy").is_file()]
    for start in range(0, len(pending), 8):
        batch, images = pending[start:start + 8], []
        for _, path in batch:
            with Image.open(path) as source:
                images.append(ImageOps.exif_transpose(source).convert("RGB"))
        for (key, _), vector in zip(batch, geoclip.describe(images).numpy(), strict=True):
            target = cache / f"{key}.npy"
            temp = target.with_suffix(".tmp.npy")
            np.save(temp, vector)
            temp.replace(target)
        if start % 24 == 0:
            print(f"GeoCLIP: {start + len(batch)}/{len(pending)} new descriptors", flush=True)
    return torch.from_numpy(np.stack([np.load(cache / f"{row['image_id']}.npy") for row, _, _ in rows]))


def counts(rows, field):
    country = sum(r[field][1] == r["expected"][1] for r in rows)
    city = sum(r[field][1] == r["expected"][1] and city_key(r[field][0]) == city_key(r["expected"][0]) for r in rows)
    return dict(country=country, city=city)


def top3(location, expected):
    expected_city, expected_country = expected
    keys = [f"{location.city}, {location.country}", *location.alternatives]
    return any(country == expected_country and city_key(city) == city_key(expected_city)
               for city, country in (candidate.split(", ", 1) for candidate in keys))


def main():
    torch.set_num_threads(4)
    model = StreetGeolocator()
    geoclip = GeoCLIPWorld(model.catalog)
    photos = list(samples())
    geo_scores = geoclip.score(describe(geoclip, photos))
    rows = []
    for i, ((prior, _, vector), evidence) in enumerate(zip(photos, geo_scores, strict=True), 1):
        only_geo = geoclip.strongest(evidence)
        query = torch.from_numpy(vector.astype(np.float32))[None]
        combined = geoclip.rank(model, query, evidence, **SETTINGS)
        current = model.rank_query(query)
        current = model.multinational_location(vector, model.regional_location(vector, current))
        if [current.city, current.country] != prior["new"]:
            raise ValueError(f"{prior['image_id']}: archived result differs from the current baseline")
        guarded = guarded_prediction(current, only_geo, combined)
        rows.append(dict(image_id=prior["image_id"], dataset=prior["dataset"], expected=prior["expected"],
                         current=prior["new"], geoclip=[only_geo.city, only_geo.country],
                         combined=[combined.city, combined.country], alternatives=combined.alternatives,
                         guarded=[guarded.city, guarded.country], guarded_alternatives=guarded.alternatives,
                         current_top3=top3(current, prior["expected"]),
                         combined_top3=top3(combined, prior["expected"]),
                         guarded_top3=top3(guarded, prior["expected"])))
        if i % 25 == 0:
            print(f"World ranking: {i}/{len(photos)}", flush=True)
    metrics = {}
    for name in ("all", "new_streets", "commons", "belarus"):
        sample = [r for r in rows if name == "all" or r["dataset"] == name]
        metrics[name] = dict(images=len(sample), **{field: counts(sample, field)
                              for field in ("current", "geoclip", "combined", "guarded")})
        for field in ("current", "combined", "guarded"):
            metrics[name][field]["top3"] = sum(r[f"{field}_top3"] for r in sample)
    all_scores = metrics["all"]
    publish = (all_scores["guarded"]["city"] > all_scores["current"]["city"] and
               all_scores["guarded"]["top3"] >= all_scores["current"]["top3"] and
               all(metrics[group]["guarded"][metric] >= metrics[group]["current"][metric]
                   for group in ("new_streets", "commons", "belarus") for metric in ("country", "city")))
    report = dict(settings=SETTINGS, metrics=metrics, published=publish, guarded_retrospective=True, predictions=rows)
    (OUTPUT / "guarded_test.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if publish:
        RELEASE.parent.mkdir(exist_ok=True)
        temporary = RELEASE.with_suffix(".tmp")
        temporary.write_text(json.dumps(SETTINGS, indent=2), encoding="utf-8")
        temporary.replace(RELEASE)
    print(json.dumps(dict(metrics=metrics, published=publish), indent=2), flush=True)


if __name__ == "__main__":
    main()
