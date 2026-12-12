"""Evaluate the production global mode by scene, country, region and city."""
import csv
import json
from collections import Counter
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps, TiffImagePlugin

from evaluation.compare_global_search import city_key
from evaluation.global_course_dataset import FOLDER
from evaluation.global_examples import FOLDER as LANDMARKS
from utils import EXPERIMENTS, ROOT, StreetGeolocator, get_exif_coords, reference_path

OUTPUT = ROOT / "output/global_course"
REGIONS = {
    "Paris": "Île-de-France", "Berlin": "Berlin", "London": "London, City of",
    "Tokyo": "Tōkyō", "New York": "New York", "Melbourne": "Victoria",
    "Rome": "Lazio", "Mexico City": "Ciudad de México", "Kolkata": "West Bengal",
    "Istanbul": "İstanbul", "Madrid": "Madrid", "Porto": "Porto", "Sydney": "New South Wales",
    "Milan": "Lombardy", "Osaka": "Ōsaka", "Helsinki": "Uusimaa",
    "Stockholm": "Stockholm", "Amsterdam": "Noord-Holland", "Seattle": "Washington",
    "Lisbon": "Lisboa", "Zaragoza": "Aragon", "Prague": "Praha",
    "Warsaw": "Mazowieckie", "Minsk": "Minsk", "Grodno": "Hrodzyenskaya Voblasts’",
}
# Recognize the same administrative area despite spelling or boundary conventions.
REGION_ALIASES = {"greater london": "london, city of", "london": "london, city of",
                  "north holland": "noord-holland", "lombardia": "lombardy", "ile-de-france": "ile-de-france"}


def corpus(index):
    for row in json.loads((FOLDER / "reviewed.json").read_text(encoding="utf-8")):
        yield dict(row, scene="street", dataset="Commons", path=FOLDER / row["file"])
    rows = json.loads((LANDMARKS / "manifest.json").read_text(encoding="utf-8"))
    for row in rows:
        yield dict(row, image_id=row["file"], scene="landmark", dataset="Commons",
                   source=row["image_page"], path=LANDMARKS / row["file"])
    with np.load(EXPERIMENTS / "streetclip_retrieval/test_flat_embeddings.npz") as archive:
        for field in ("image_ids", "sequence_ids"):
            if np.intersect1d(archive[field], index[field]).size:
                raise ValueError(f"StreetCLIP gallery and test overlap in {field}")
        for city in ("Minsk", "Grodno"):
            eligible = np.flatnonzero(archive["cities"] == city)
            _, distinct = np.unique(archive["sequence_ids"][eligible], return_index=True)
            selected = np.random.default_rng(216).permutation(eligible[distinct])[:22]
            for idx in selected:
                image_id = str(archive["image_ids"][idx])
                yield dict(image_id=image_id, city=city, country="Belarus", scene="street",
                           dataset="Mapillary", source=f"https://www.mapillary.com/app/?pKey={image_id}",
                           path=reference_path(city, image_id))


def region_key(name):
    key = city_key(name)
    return REGION_ALIASES.get(key, key)


def gps_check(model, photo, expected):
    exif = Image.Exif()
    rational = TiffImagePlugin.IFDRational
    exif[34853] = {1: "N", 2: (rational(10), rational(30), rational(0)),
                   3: "W", 4: (rational(20), rational(15), rational(0))}
    image = BytesIO()
    photo.save(image, format="PNG", exif=exif)
    with Image.open(image) as tagged:
        gps = get_exif_coords(tagged)
        prediction, _ = model.locate(ImageOps.exif_transpose(tagged).convert("RGB"))
    if gps != (10.5, -20.25) or prediction != expected:
        raise AssertionError("EXIF altered visual location or failed to decode")
    return dict(injected_gps=gps, visual_answer_unchanged=True, format="PNG, identical pixels")


def summarize(rows):
    counts = Counter()
    for row in rows:
        for field in ("country", "region", "city", "city_top3", "catalog_has_city", "verified", "gps_present"):
            counts[field] += int(row[field])
    return {"photos": len(rows), **counts}


def main():
    model = StreetGeolocator()
    rows = []
    gps = None
    for source in corpus(model.visual_index):
        country, city = source["country"], source["city"]
        with Image.open(source["path"]) as raw:
            metadata = get_exif_coords(raw)
            photo = ImageOps.exif_transpose(raw).convert("RGB")
        prediction, _ = model.locate(photo)
        if gps is None:
            gps = gps_check(model, photo, prediction)
        region = REGIONS[city]
        correct_country = prediction.country == country
        correct_city = correct_country and city_key(city) == city_key(prediction.city)
        candidates = [answer.rsplit(", ", 1) for answer in prediction.alternatives]
        expected = any(city_key(label) == city_key(city) and nation == country for label, nation in candidates)
        rows.append(dict(image_id=source["image_id"], dataset=source["dataset"], scene=source["scene"],
                         source=source["source"], expected_country=country, expected_region=region, expected_city=city,
                         predicted_country=prediction.country, predicted_region=prediction.region, predicted_city=prediction.city,
                         latitude=prediction.latitude, longitude=prediction.longitude,
                         country=correct_country, region=correct_country and region_key(region) == region_key(prediction.region),
                         city=correct_city, city_top3=correct_city or expected,
                         catalog_has_city=any(city_key(x) == city_key(city) for x in model.catalog.get(country, {})),
                         gps_present=metadata is not None, verified=bool(prediction.method),
                         alternatives=" | ".join(prediction.alternatives)))
        if len(rows) % 10 == 0:
            print(f"GeoLocate AI: {len(rows)} photos", flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    groups = {"all": rows, "landmark": [r for r in rows if r["scene"] == "landmark"],
              "street": [r for r in rows if r["scene"] == "street"],
              "street_commons": [r for r in rows if r["scene"] == "street" and r["dataset"] == "Commons"],
              "street_belarus": [r for r in rows if r["dataset"] == "Mapillary"]}
    report = dict(metrics={k: summarize(v) for k, v in groups.items()}, gps_counterfactual=gps)
    (OUTPUT / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
