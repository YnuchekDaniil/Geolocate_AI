"""Expand the production reference coverage to 25 photos per cell in a separate archive."""
import argparse
import json
from itertools import chain

import numpy as np

from evaluation import city_coverage as coverage
from evaluation import refresh_city_coverage as live
from models.dense_belarus import RELEASE as DENSE
from models.repeat_drives import GALLERY as REPEAT
from utils import DATASET, ROOT

WORK = DATASET / "city_coverage_25"
OUTPUT = ROOT / "output/city_coverage_25"
STREET = DATASET / "belarus_street_gaps_v1/gallery.npz"
TARGET = 25


def gallery_rows():
    fields = ("image_ids", "sequence_ids", "cities", "latitudes", "longitudes", "paths")
    names = ("image_id", "sequence_id", "city", "latitude", "longitude", "path")
    for path in (DENSE, REPEAT, STREET):
        with np.load(path, allow_pickle=False) as index:
            for values in zip(*(index[field] for field in fields), strict=True):
                row = dict(zip(names, values, strict=True))
                if (ROOT / row["path"]).is_file():
                    yield row


def configure():
    WORK.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    old_attempts = coverage.ATTEMPTS
    old_rows = list(coverage.available_rows())
    old_rows.extend(gallery_rows())
    sources = (coverage.ARCHIVE / "catalog_refresh.csv",
               DATASET / "diverse_coverage_pilot/live_catalog.csv", WORK / "live_catalog.csv")
    by_id = {}
    for path in sources:
        if path.is_file():
            by_id.update((row["image_id"], row) for row in coverage.read_rows(path))
    coverage.write_rows(WORK / "catalog_refresh.csv", ("image_id", "sequence_id", "city",
                                                        "latitude", "longitude", "is_pano"), by_id.values())
    coverage.ARCHIVE = WORK
    coverage.REPORT = OUTPUT
    coverage.PLAN = WORK / "download_plan.csv"
    coverage.INVENTORY = WORK / "inventory.csv"
    coverage.ATTEMPTS = WORK / "download_attempts.csv"
    if old_attempts.is_file() and not coverage.ATTEMPTS.is_file():
        rows = [r for r in coverage.read_rows(old_attempts) if r["status"] in
                {"metadata HTTP 400", "metadata HTTP 404", "identity mismatch", "thumbnail unavailable"}]
        coverage.write_rows(coverage.ATTEMPTS, ("image_id", "status"), rows)

    def available():
        pilots = WORK.parent / "diverse_coverage_pilot/downloads.csv"
        manifests = [coverage.read_rows(path) for path in (coverage.INVENTORY, pilots) if path.is_file()]
        for row in chain(old_rows, *manifests):
            if (ROOT / row["path"]).is_file():
                yield dict(row, latitude=float(row["latitude"]), longitude=float(row["longitude"]))

    coverage.available_rows = available
    live.REPORT = OUTPUT
    live.REFRESH = WORK / "live_catalog.csv"


def refresh():
    live.refresh(target=TARGET)
    existing = {r["image_id"]: r for r in coverage.read_rows(WORK / "catalog_refresh.csv")}
    existing.update((r["image_id"], r) for r in coverage.read_rows(live.REFRESH))
    coverage.write_rows(WORK / "catalog_refresh.csv", ("image_id", "sequence_id", "city",
                                                        "latitude", "longitude", "is_pano"), existing.values())


def summarize():
    rows = coverage.read_rows(OUTPUT / "coverage_by_cell.csv")
    summary = {}
    for city in coverage.CITIES:
        group = [r for r in rows if r["city"] == city]
        summary[city] = dict(cells=len(group), zero=sum(int(r["downloaded_reference_images"]) == 0 for r in group),
                             reached_25=sum(int(r["downloaded_reference_images"]) >= TARGET for r in group),
                             available_photos=sum(int(r["downloaded_reference_images"]) for r in group),
                             cells_with_insufficient_catalog=sum(
                                 int(r["downloaded_reference_images"]) + int(r["available_for_download"]) < TARGET for r in group))
    summary["new_downloads"] = sum(1 for path in (WORK / "photos").glob("*/*.jpg") if path.is_file())
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stages", choices=("plan", "refresh", "download", "summary"), nargs="+")
    configure()
    for stage in cli.parse_args().stages:
        {"plan": lambda: coverage.plan(TARGET), "refresh": refresh,
         "download": coverage.fetch, "summary": summarize}[stage]()
