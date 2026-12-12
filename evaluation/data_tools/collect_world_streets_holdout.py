"""Build a small, geographically balanced Mapillary set for evaluation only."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import blake2b
from itertools import product
from math import cos, radians

import requests
from dotenv import dotenv_values

from evaluation.city_coverage import read_rows, write_rows
from evaluation.expand_belarus import download
from utils import DATASET, ROOT, load_city_catalog

FOLDER = DATASET / "world_streets_holdout_v1"
MANIFEST = FOLDER / "manifest.csv"
PLACES = (
    ("East Asia", "Japan", "Tokyo"), ("East Asia", "Japan", "Ōsaka"),
    ("South Asia", "India", "Delhi"), ("South Asia", "India", "Bangalore"),
    ("Africa", "South Africa", "Cape Town"), ("Africa", "South Africa", "Johannesburg"),
    ("South America", "Brazil", "São Paulo"), ("South America", "Brazil", "Rio de Janeiro"),
    ("North America", "United States", "Seattle"), ("North America", "United States", "Chicago"),
    ("Oceania", "Australia", "Sydney"), ("Oceania", "Australia", "Melbourne"),
)
PER_CITY = 5
RADIUS_M = 4000
MIN_SPACING_M = 450
FIELDS = ("image_id", "sequence_id", "region", "country", "city", "latitude", "longitude", "path")


def priority(row):
    return blake2b(row["image_id"].encode(), digest_size=8).digest()


def nearby_images(bounds, token):
    params = dict(bbox=",".join(f"{coordinate:.6f}" for coordinate in bounds),
                  fields="id,sequence,computed_geometry,is_pano", limit=45)
    for _ in range(2):
        try:
            response = requests.get("https://graph.mapillary.com/images", params=params,
                                    headers={"Authorization": f"OAuth {token}"}, timeout=15)
            if response.ok:
                return response.json().get("data", [])
        except (requests.RequestException, ValueError):
            continue
    return None


def city_candidates(region, place, token, folder, *, additional_boxes=False):
    latitude, longitude = place.latitude, place.longitude
    dy = RADIUS_M / 111195
    dx = dy / cos(radians(latitude))
    centers = product((-.53, 0, .53), repeat=2)
    if additional_boxes:
        centers = product((-.7, -.26, .26, .7), repeat=2)
    boxes = [(longitude + (u - .16) * dx, latitude + (v - .16) * dy,
              longitude + (u + .16) * dx, latitude + (v + .16) * dy)
             for u, v in centers]
    rows = {}
    accessible = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for images in pool.map(lambda bounds: nearby_images(bounds, token), boxes):
            if images is None:
                continue
            accessible += 1
            for data in images:
                key, sequence = str(data.get("id", "")), str(data.get("sequence") or "")
                point = data.get("computed_geometry") or {}
                if not key.isdigit() or not sequence or data.get("is_pano") or point.get("type") != "Point":
                    continue
                x, y = point["coordinates"]
                if ((x - longitude) / dx) ** 2 + ((y - latitude) / dy) ** 2 > 1:
                    continue
                path = folder / "photos" / f"{key}.jpg"
                row = dict(image_id=key, sequence_id=sequence, region=region, country=place.country,
                           city=place.city, latitude=y, longitude=x, path=path.relative_to(ROOT).as_posix())
                old = rows.get(sequence)
                if old is None or priority(row) < priority(old):
                    rows[sequence] = row
    if not accessible:
        raise RuntimeError(f"No Mapillary search box could be read for {place.city}")
    return sorted(rows.values(), key=priority)


def spaced(candidate, selections):
    y = float(candidate["latitude"])
    x = float(candidate["longitude"])
    scale = cos(radians(y))
    return all(((y - float(r["latitude"])) ** 2 + ((x - float(r["longitude"])) * scale) ** 2)
               >= (MIN_SPACING_M / 111195) ** 2 for r in selections)


def collect(folder, places, per_city, *, excluded=()):
    token = dotenv_values(ROOT / ".env").get("MAPILLARY_ACCESS_TOKEN")
    if not token:
        raise RuntimeError("The Mapillary token is unavailable")
    manifest = folder / "manifest.csv"
    (folder / "photos").mkdir(parents=True, exist_ok=True)
    rows = read_rows(manifest) if manifest.is_file() else []
    if any(not (ROOT / r["path"]).is_file() for r in rows):
        raise RuntimeError("The existing manifest points to a missing photograph")
    catalog = load_city_catalog()
    errors = []
    for region, country, city in places:
        chosen = [r for r in rows if r["city"] == city and r["country"] == country]
        if len(chosen) == per_city:
            continue
        try:
            candidates = city_candidates(region, catalog[country][city], token, folder, additional_boxes=bool(chosen))
        except RuntimeError as error:
            errors.append(str(error))
            print(error, flush=True)
            if len(errors) == 3 and not rows:
                break
            continue
        sequences = {r["sequence_id"] for r in (*rows, *excluded)}
        ids = {r["image_id"] for r in (*rows, *excluded)}
        attempted = 0
        for row in candidates:
            if row["image_id"] in ids or row["sequence_id"] in sequences or not spaced(row, chosen):
                continue
            attempted += 1
            path = ROOT / row["path"]
            download(row, token, output=path)
            if path.is_file():
                chosen.append(row)
                rows.append(row)
                sequences.add(row["sequence_id"])
                ids.add(row["image_id"])
            if len(chosen) == per_city or attempted >= 18:
                break
        print(f"{country} / {city}: {len(chosen)}/{per_city} from {len(candidates)} candidates", flush=True)
        if rows:
            write_rows(manifest, FIELDS, rows)
    if len(rows) != len(places) * per_city:
        raise RuntimeError(f"Collected {len(rows)}/{len(places) * per_city} photos; rerun to fill missing cities")


if __name__ == "__main__":
    collect(FOLDER, PLACES, PER_CITY)
