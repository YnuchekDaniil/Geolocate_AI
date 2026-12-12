from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import mercantile
import requests
import shapely
from dotenv import dotenv_values
from pyproj.enums import TransformDirection
from shapely.geometry import box
from vt2geojson.tools import vt_bytes_to_geojson

from evaluation.city_coverage import ARCHIVE, CITIES, REPORT, projected_boundary, read_rows, write_rows
from utils import ROOT

REFRESH = ARCHIVE / "catalog_refresh.csv"


def deficient_cells(rows, city, boundary, converter, target=15):
    cells = {}
    for row in rows:
        if row["city"] != city or int(row["downloaded_reference_images"]) + int(row["available_for_download"]) >= target:
            continue
        x, y = map(int, row["grid_cell_1km"].split("_"))
        in_city = boundary.intersection(box(x * 1000, y * 1000, (x + 1) * 1000, (y + 1) * 1000))
        geographic = shapely.transform(
            in_city, lambda east, north: converter.transform(east, north, direction=TransformDirection.INVERSE),
            interleaved=False,
        )
        cells[(x, y)] = set(mercantile.tiles(*geographic.bounds, zooms=14))
    return cells


def fetch_tile(tile, token):
    for _ in range(2):
        try:
            response = requests.get(
                f"https://tiles.mapillary.com/maps/vtp/mly1_public/2/{tile.z}/{tile.x}/{tile.y}/",
                params={"access_token": token}, timeout=20,
            )
            if response.status_code in (204, 404):
                return "empty", []
            if response.ok:
                decoded = vt_bytes_to_geojson(response.content, tile.x, tile.y, tile.z, layer="image")
                return "ok", decoded.get("features", [])
        except (requests.RequestException, ValueError, KeyError):
            continue
    return "error", []


def refresh(target=15):
    token = dotenv_values(ROOT / ".env").get("MAPILLARY_ACCESS_TOKEN")
    if not token:
        raise RuntimeError("Mapillary token is unavailable")
    rows = read_rows(REPORT / "coverage_by_cell.csv")
    records, tile_status, cell_status = {}, [], []
    for city in CITIES:
        boundary, converter = projected_boundary(city)
        cells = deficient_cells(rows, city, boundary, converter, target)
        tiles = sorted(set().union(*cells.values()) if cells else set())
        statuses = {}
        found = Counter()
        print(f"{city}: checking {len(cells)} low-coverage cells in {len(tiles)} Mapillary tiles", flush=True)
        with ThreadPoolExecutor(max_workers=6) as pool:
            for tile, (status, features) in zip(tiles, pool.map(lambda tile: fetch_tile(tile, token), tiles), strict=True):
                statuses[tile] = status
                tile_status.append(dict(city=city, z=tile.z, x=tile.x, y=tile.y, status=status, images=len(features)))
                if not features:
                    continue
                points = [feature["geometry"]["coordinates"] for feature in features]
                lons, lats = zip(*points)
                east, north = converter.transform(lons, lats)
                inside = shapely.intersects_xy(boundary, east, north)
                for lon, lat, x, y, allowed, feature in zip(lons, lats, east, north, inside, features, strict=True):
                    cell = (int(x // 1000), int(y // 1000))
                    prop = feature.get("properties", {})
                    image_id, sequence = str(prop.get("id", "")), prop.get("sequence_id")
                    is_pano = str(prop.get("is_pano", False)).lower() in ("true", "1")
                    if not allowed or cell not in cells or not image_id.isdigit() or not sequence or image_id in records:
                        continue
                    records[image_id] = dict(image_id=image_id, sequence_id=sequence, city=city,
                                             latitude=lat, longitude=lon, is_pano=is_pano)
                    found[cell, is_pano] += 1
        for (x, y), tile_set in cells.items():
            cell_status.append(dict(city=city, grid_cell_1km=f"{x}_{y}", checked_tiles=len(tile_set),
                                    failed_tiles=sum(statuses[tile] == "error" for tile in tile_set),
                                    current_flat=found[(x, y), False], current_panorama=found[(x, y), True]))
        print(f"{city}: live tile status {dict(Counter(statuses.values()))}", flush=True)

    write_rows(REFRESH, ("image_id", "sequence_id", "city", "latitude", "longitude", "is_pano"), records.values())
    write_rows(REPORT / "live_tile_checks.csv", ("city", "z", "x", "y", "status", "images"), tile_status)
    write_rows(REPORT / "live_cell_checks.csv", ("city", "grid_cell_1km", "checked_tiles",
                                              "failed_tiles", "current_flat", "current_panorama"), cell_status)


if __name__ == "__main__":
    refresh()
