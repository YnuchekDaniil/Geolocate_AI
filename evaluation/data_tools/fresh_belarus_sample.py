import argparse
import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from dotenv import dotenv_values

from evaluation.city_coverage import (
    CITIES, FRESH_TEST_SAMPLE, INVENTORY, SOURCE_FIELDS, attach_grid, projected_boundary, read_rows, write_rows,
)
from evaluation.expand_belarus import MANIFEST, download
from utils import DATASET, ROOT

ARCHIVE = DATASET / "fresh_belarus_test_v1"
REPORT = ROOT / "output" / "belarus_fresh_test"
PLAN = ARCHIVE / "plan.csv"
SAMPLE = FRESH_TEST_SAMPLE
TARGET = 300
SEED = 413091
FIELDS = ("image_id", "sequence_id", "city", "latitude", "longitude",
          "grid_cell_1km", "spatial_block", "reference_count", "path")


def previous_rows():
    sources = [INVENTORY, MANIFEST, DATASET / "metadata/images.csv"]
    sources += [DATASET / "spatial_splits_v2" / f"{name}.csv" for name in ("train", "val", "test")]
    return [row for path in sources for row in read_rows(path)]


def validation_overlap(rows, reference):
    for field in ("image_id", "sequence_id"):
        values = [row[field] for row in rows]
        if len(values) != len(set(values)):
            raise ValueError(f"Duplicate fresh {field}")
        overlap = set(values).intersection(row[field] for row in reference)
        if overlap:
            raise ValueError(f"Fresh overlap in {field}: {len(overlap)}")


def make_plan():
    prior = previous_rows()
    old_ids, old_sequences = ({row[key] for row in prior} for key in ("image_id", "sequence_id"))
    counts = Counter((row["city"], row["grid_cell_1km"]) for row in read_rows(INVENTORY))
    output = []
    for city in CITIES:
        source = ROOT / "data" / "coverage" / f"images_{city.lower()}_v3_full.csv"
        candidates = pd.read_csv(source, usecols=SOURCE_FIELDS,
                                 dtype={"image_id": "string", "sequence_id": "string"})
        candidates = candidates.dropna()
        candidates = candidates.loc[
            ~candidates["is_pano"] & ~candidates["image_id"].isin(old_ids)
            & ~candidates["sequence_id"].isin(old_sequences)
        ].drop_duplicates("image_id")
        boundary, converter = projected_boundary(city)
        candidates = attach_grid(candidates, city, boundary, converter)
        candidates = candidates.sample(frac=1, random_state=SEED).drop_duplicates("sequence_id")
        candidates["cell_round"] = candidates.groupby("grid_cell_1km").cumcount()
        candidates = candidates.sort_values("cell_round", kind="stable")
        candidates["block_round"] = candidates.groupby(["cell_round", "spatial_block"]).cumcount()
        candidates = candidates.sort_values(["cell_round", "block_round"], kind="stable")
        if len(candidates) < TARGET:
            raise ValueError(f"{city}: {len(candidates)} new sequences available")
        reserved = []
        for row in candidates.head(TARGET + 80).to_dict("records"):
            if row["sequence_id"] in old_sequences or row["image_id"] in old_ids:
                continue
            old_sequences.add(row["sequence_id"])
            old_ids.add(row["image_id"])
            path = ARCHIVE / "photos" / city.lower() / f"{row['image_id']}.jpg"
            reserved.append(dict(row, path=path.relative_to(ROOT).as_posix(),
                                 reference_count=counts[city, row["grid_cell_1km"]]))
        if len(reserved) < TARGET:
            raise ValueError(f"{city}: insufficient unique sampling units")
        print(f"{city}: {len(candidates)} independent sequences, planned {TARGET} + {len(reserved) - TARGET} reserves", flush=True)
        output.extend(reserved)
    validation_overlap(output, prior)
    write_rows(PLAN, FIELDS, output)


def file_digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fetch():
    token = dotenv_values(ROOT / ".env").get("MAPILLARY_ACCESS_TOKEN")
    if not token:
        raise RuntimeError("Mapillary token is unavailable")
    planned = read_rows(PLAN)
    accepted, attempts = [], []
    # Include the validation/test photos in the duplicate-byte check.
    original_photos = DATASET / "metadata/images.csv"
    references = {ROOT / row["path"] for row in read_rows(INVENTORY)}
    references.update(DATASET / row["city"].lower() / "flat" / f"{row['image_id']}.jpg"
                      for row in read_rows(original_photos) if row["is_pano"].lower() == "false")
    existing = {file_digest(path) for path in references if path.is_file()}
    with ThreadPoolExecutor(max_workers=12) as pool:
        for city in CITIES:
            (ARCHIVE / "photos" / city.lower()).mkdir(parents=True, exist_ok=True)
            remaining = [row for row in planned if row["city"] == city]
            collected = []
            while len(collected) < TARGET and remaining:
                count = TARGET - len(collected)
                batch, remaining = remaining[:count], remaining[count:]
                states = pool.map(lambda row: download(row, token, output=ROOT / row["path"]), batch)
                for row, status in zip(batch, states, strict=True):
                    path = ROOT / row["path"]
                    if path.is_file():
                        fingerprint = file_digest(path)
                        if fingerprint in existing:
                            status = "duplicate SHA-256"
                        else:
                            existing.add(fingerprint)
                            collected.append(row)
                    attempts.append(dict(image_id=row["image_id"], city=city, status=status))
                    if len(collected) and len(collected) % 50 == 0:
                        print(f"{city}: {len(collected)}/{TARGET}", flush=True)
            if len(collected) != TARGET:
                raise ValueError(f"{city}: only {len(collected)} usable downloads")
            accepted.extend(collected)
    validation_overlap(accepted, previous_rows())
    write_rows(SAMPLE, FIELDS, accepted)
    write_rows(REPORT / "download_attempts.csv", ("image_id", "city", "status"), attempts)
    print(f"Fresh test sample contains {len(accepted)} unique images and sequences", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("plan", "download"))
    args = parser.parse_args()
    make_plan() if args.stage == "plan" else fetch()
