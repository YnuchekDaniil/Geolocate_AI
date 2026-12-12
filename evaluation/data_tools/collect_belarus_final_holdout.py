"""Reserve new street series for the release check, with no gallery additions."""
import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from dotenv import dotenv_values

from evaluation.city_coverage import CITIES, SOURCE_FIELDS, attach_grid, projected_boundary, read_rows, write_rows
from evaluation.collect_belarus_sequences import MANIFEST as SEQUENCES, gallery_fields
from evaluation.expand_belarus import download
from evaluation.fresh_belarus_sample import PLAN as PREVIOUS_PLAN, previous_rows
from utils import DATASET, ROOT

FOLDER = DATASET / "belarus_final_holdout_v1"
MANIFEST = FOLDER / "manifest.csv"
TARGET = 30
FIELDS = ("image_id", "sequence_id", "city", "latitude", "longitude", "grid_cell_1km", "spatial_block", "path")


def plan(folder=FOLDER, target=TARGET, seed=608213, exclusions=()):
    ids, drives = gallery_fields()
    existing = previous_rows() + read_rows(PREVIOUS_PLAN) + read_rows(SEQUENCES)
    existing.extend(row for source in exclusions for row in read_rows(source))
    ids.update(r["image_id"] for r in existing)
    drives.update(r["sequence_id"] for r in existing)
    for city in CITIES:
        source = ROOT / "data/coverage" / f"images_{city.lower()}_v3_full.csv"
        data = pd.read_csv(source, usecols=SOURCE_FIELDS, dtype={"image_id": str, "sequence_id": str}).dropna()
        data = data.loc[~data["is_pano"] & ~data["image_id"].isin(ids) & ~data["sequence_id"].isin(drives)]
        boundary, converter = projected_boundary(city)
        grid = attach_grid(data, city, boundary, converter)
        grid = grid.sample(frac=1, random_state=seed).drop_duplicates("sequence_id").drop_duplicates("image_id")
        grid["round"] = grid.groupby("spatial_block").cumcount()
        grid = grid.sort_values("round", kind="stable").head(target + 45)
        for row in grid.to_dict("records"):
            path = folder / "photos" / f"{row['image_id']}.jpg"
            yield dict(row, path=path.relative_to(ROOT).as_posix())


def collect(folder=FOLDER, target=TARGET, seed=608213, exclusions=()):
    token = dotenv_values(ROOT / ".env").get("MAPILLARY_ACCESS_TOKEN")
    if not token:
        raise RuntimeError("The Mapillary token is unavailable")
    (folder / "photos").mkdir(parents=True, exist_ok=True)
    planned = folder / "plan.csv"
    manifest = folder / "manifest.csv"
    if not planned.is_file():
        write_rows(planned, FIELDS, plan(folder, target, seed, exclusions))
    catalog = read_rows(planned)
    rows = read_rows(manifest) if manifest.is_file() else []
    counts = Counter(r["city"] for r in rows)
    seen = {r["sequence_id"] for r in rows}
    fingerprints = {hashlib.sha256((ROOT / r["path"]).read_bytes()).digest() for r in rows}

    def fetch(row):
        path = ROOT / row["path"]
        download(row, token, output=path)
        return hashlib.sha256(path.read_bytes()).digest() if path.is_file() else None

    with ThreadPoolExecutor(max_workers=8) as pool:
        for city in CITIES:
            remaining = [r for r in catalog if r["city"] == city and r["sequence_id"] not in seen]
            cursor = 0
            while counts[city] < target and cursor < len(remaining):
                group = remaining[cursor:cursor + min(12, target - counts[city])]
                for row, digest in zip(group, pool.map(fetch, group), strict=True):
                    if digest is not None and digest not in fingerprints and row["sequence_id"] not in seen:
                        fingerprints.add(digest)
                        rows.append(row)
                        counts[city] += 1
                        seen.add(row["sequence_id"])
                cursor += len(group)
                write_rows(manifest, FIELDS, rows)
                print(f"{city}: {counts[city]}/{target} new drives", flush=True)
            if counts[city] != target:
                raise RuntimeError(f"Too few independent drives for {city}")


if __name__ == "__main__":
    collect()
