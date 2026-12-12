"""Prepare a small, isolated Mapillary expansion focused on new capture sequences."""
import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from dotenv import dotenv_values

from evaluation.city_coverage import (ARCHIVE, CITIES, ROW_FIELDS, SOURCE_FIELDS, attach_grid, available_rows,
                                      city_grid, projected_boundary, read_rows, reserved_sequences, write_rows)
from evaluation.expand_belarus import download
from models.dense_belarus import RELEASE as DENSE
from models.repeat_drives import GALLERY as REPEAT
from utils import DATASET, ROOT

DESTINATION = DATASET / "diverse_coverage_pilot"
STREET = DATASET / "belarus_street_gaps_v1/gallery.npz"


def plan():
    fields = ("image_ids", "cities", "latitudes", "longitudes", "sequence_ids")
    with np.load(DENSE) as dense, np.load(REPEAT) as repeat, np.load(STREET) as street:
        gallery = pd.DataFrame({field: np.concatenate([source[field] for source in (dense, repeat, street)])
                                for field in fields})
    gallery.columns = ["image_id", "city", "latitude", "longitude", "sequence_id"]
    held = reserved_sequences()
    existing_ids = set(gallery["image_id"]) | {r["image_id"] for r in available_rows()}
    records, cells = [], []
    refresh = pd.read_csv(ARCHIVE / "catalog_refresh.csv", dtype={"image_id": str, "sequence_id": str})
    if (DESTINATION / "live_catalog.csv").is_file():
        fresh = pd.read_csv(DESTINATION / "live_catalog.csv", dtype={"image_id": str, "sequence_id": str})
        refresh = pd.concat([refresh, fresh])
    for city in CITIES:
        boundary, converter = projected_boundary(city)
        grid = city_grid(boundary)
        active = attach_grid(gallery.loc[gallery["city"] == city], city, boundary, converter)
        catalog = pd.read_csv(ROOT / "data/coverage" / f"images_{city.lower()}_v3_full.csv",
                              dtype={"image_id": str, "sequence_id": str}, usecols=SOURCE_FIELDS)
        catalog = pd.concat([catalog, refresh.loc[refresh["city"] == city, list(SOURCE_FIELDS)]])
        catalog = catalog.dropna(subset=list(SOURCE_FIELDS)).drop_duplicates("image_id")
        catalog = catalog.loc[~catalog["is_pano"].astype(bool) & ~catalog["sequence_id"].isin(held) &
                              ~catalog["image_id"].isin(existing_ids)]
        catalog = attach_grid(catalog, city, boundary, converter)
        catalog_by_cell = dict(tuple(catalog.groupby("grid_cell_1km")))
        active_by_cell = dict(tuple(active.groupby("grid_cell_1km")))
        for cell in grid:
            if grid[cell] < .25:
                continue
            present = active_by_cell.get(cell, active.iloc[:0])
            candidates = catalog_by_cell.get(cell, catalog.iloc[:0])
            old_series = set(present["sequence_id"])
            if len(old_series) >= 3:
                continue
            remaining = candidates.loc[~candidates["sequence_id"].isin(old_series)].copy()
            usage = present["subcell"].value_counts()
            remaining["subcell_load"] = remaining["subcell"].map(usage).fillna(0)
            keep = remaining.sort_values(["subcell_load", "image_id"]).drop_duplicates("sequence_id").head(3-len(old_series))
            new_series = len(keep)
            # A new position on an existing drive can still cover an unsampled street segment.
            if keep.empty and not present.empty and not candidates.empty:
                options = candidates.loc[~candidates["subcell"].isin(usage.index)].copy()
                if not options.empty:
                    longitude_scale = 111195 * np.cos(np.radians(present["latitude"].mean()))
                    lat = (options["latitude"].to_numpy()[:, None] - present["latitude"].to_numpy()) * 111195
                    lon = (options["longitude"].to_numpy()[:, None] - present["longitude"].to_numpy()) * longitude_scale
                    options["nearest_m"] = np.hypot(lat, lon).min(axis=1)
                    keep = options.loc[options["nearest_m"] >= 120].nlargest(1, "nearest_m")
            cells.append(dict(city=city, grid_cell_1km=cell, existing_series=len(old_series),
                              new_series=new_series, photos=len(keep),
                              available_new_series=remaining["sequence_id"].nunique()))
            for row in keep.to_dict("records"):
                row["path"] = (DESTINATION / "photos" / city.lower() / f"{row['image_id']}.jpg").relative_to(ROOT).as_posix()
                records.append(row)
    write_rows(DESTINATION / "plan.csv", ROW_FIELDS, records)
    write_rows(DESTINATION / "cells.csv", ("city", "grid_cell_1km", "existing_series", "new_series",
                                          "photos", "available_new_series"), cells)
    print(f"Planned {len(records)} photos; {len(cells)} cells have fewer than three reference sequences", flush=True)


def refresh():
    from evaluation import refresh_city_coverage as live

    targets = [dict(row, downloaded_reference_images=0, available_for_download=0)
               for row in read_rows(DESTINATION / "cells.csv") if int(row["new_series"]) == 0]
    archive = DESTINATION / "live"
    write_rows(archive / "coverage_by_cell.csv", (
        "city", "grid_cell_1km", "downloaded_reference_images", "available_for_download"), targets)
    live.REPORT = archive
    live.REFRESH = DESTINATION / "live_catalog.csv"
    live.refresh()


def fetch():
    token = dotenv_values(ROOT / ".env").get("MAPILLARY_ACCESS_TOKEN")
    if not token:
        raise RuntimeError("Mapillary token is unavailable")
    rows = read_rows(DESTINATION / "plan.csv")
    for city in CITIES:
        (DESTINATION / "photos" / city.lower()).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(lambda row: download(row, token, output=ROOT / row["path"]), rows))
    for row, status in zip(rows, results, strict=True):
        row["status"] = status
    write_rows(DESTINATION / "downloads.csv", (*ROW_FIELDS, "status"), rows)
    print(pd.Series(results).value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stages", choices=("plan", "refresh", "download"), nargs="+")
    for stage in cli.parse_args().stages:
        {"plan": plan, "refresh": refresh, "download": fetch}[stage]()
