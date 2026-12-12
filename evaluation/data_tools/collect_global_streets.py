"""Collect a reference and holdout set from distinct Mapillary drives in nearby cities."""
from concurrent.futures import ThreadPoolExecutor
from math import cos, radians

import mercantile
from dotenv import dotenv_values

from evaluation.city_coverage import read_rows, write_rows
from evaluation.expand_belarus import download
from evaluation.refresh_city_coverage import fetch_tile
from utils import DATASET, ROOT, load_city_catalog

WORK = DATASET / "global_street_references_v1"
CITIES = (("Poland", "Warsaw"), ("Lithuania", "Vilnius"), ("Latvia", "Riga"),
          ("Poland", "Białystok"), ("Ukraine", "Kyiv"), ("Estonia", "Tallinn"))
FIELDS = ("image_id", "sequence_id", "city", "country", "latitude", "longitude", "split", "path", "status")
RADIUS = 3800


def collect_city(country, city, place, token):
    latitude, longitude = place.latitude, place.longitude
    dy = RADIUS / 111195
    dx = dy / cos(radians(latitude))
    tiles = list(mercantile.tiles(longitude - dx, latitude - dy, longitude + dx, latitude + dy, 14))
    records = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for status, features in pool.map(lambda tile: fetch_tile(tile, token), tiles):
            if status != "ok":
                continue
            for feature in features:
                x, y = feature["geometry"]["coordinates"]
                data = feature["properties"]
                image_id, sequence = str(data.get("id", "")), str(data.get("sequence_id") or "")
                if not image_id.isdigit() or not sequence or str(data.get("is_pano", "")).lower() in ("true", "1"):
                    continue
                if ((x-longitude)/dx)**2 + ((y-latitude)/dy)**2 > 1:
                    continue
                records[image_id] = (sequence, x, y)
    sequences = {}
    for image_id, (sequence, x, y) in sorted(records.items()):
        sequences.setdefault(sequence, []).append((image_id, x, y))
    # Spread the chosen sequences spatially across the available streets.
    order = sorted(sequences, key=lambda seq: sequences[seq][len(sequences[seq]) // 2][1:])
    step = max(1, len(order) // 24)
    chosen = order[::step][:24]
    rows = []
    folder = WORK / "photos" / place.city
    folder.mkdir(parents=True, exist_ok=True)
    for i, sequence in enumerate(chosen):
        image_id, x, y = sequences[sequence][len(sequences[sequence]) // 2]
        path = folder / f"{image_id}.jpg"
        rows.append(dict(image_id=image_id, sequence_id=sequence, city=city, country=country,
                         latitude=y, longitude=x, split="test" if i % 4 == 0 else "gallery",
                         path=path.relative_to(ROOT).as_posix()))
    with ThreadPoolExecutor(max_workers=6) as pool:
        for row, status in zip(rows, pool.map(lambda row: download(row, token, output=ROOT / row["path"]), rows), strict=True):
            row["status"] = status
    print(city, len(sequences), {split: sum(r["split"] == split and (ROOT / r["path"]).is_file() for r in rows)
                                 for split in ("gallery", "test")}, flush=True)
    return rows


def main():
    token = dotenv_values(ROOT / ".env").get("MAPILLARY_ACCESS_TOKEN")
    if not token:
        raise RuntimeError("Mapillary token unavailable")
    catalog = load_city_catalog()
    manifest = WORK / "manifest.csv"
    rows = read_rows(manifest) if manifest.is_file() else []
    completed = {row["city"] for row in rows}
    for country, city in CITIES:
        if city in completed:
            continue
        place = catalog.get(country, {}).get(city)
        if place is None:
            print(f"{country}: {city} missing from WorldCities", flush=True)
            continue
        rows.extend(collect_city(country, city, place, token))
        write_rows(manifest, FIELDS, rows)


if __name__ == "__main__":
    main()
