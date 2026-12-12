
import csv
import json
import math
import random

from collections import Counter, defaultdict
from pathlib import Path

from pyproj import Transformer

from dataset_builder.config import COVERAGE_DIR


# ==================================================
# CONFIGURATION
# ==================================================

CITIES = {
    "Minsk": {
        "utm_zone": 35
    },

    "Grodno": {
        "utm_zone": 34
    }
}

TARGET_IMAGES_PER_CITY = 1000

TARGET_PANORAMAS_PER_CITY = 100

GRID_CELL_METERS = 1000

MAX_IMAGES_PER_SEQUENCE = 5

MAX_PANORAMAS_PER_SEQUENCE = 10

RANDOM_SEED = 42


# ==================================================
# HELPERS
# ==================================================

def parse_bool(value):

    return str(value).lower() in (
        "true",
        "1",
        "yes"
    )


def create_transformer(city_name):

    zone = CITIES[city_name]["utm_zone"]

    return Transformer.from_crs(
        "EPSG:4326",
        f"EPSG:{32600 + zone}",
        always_xy=True
    )


def get_grid_cell(
    longitude,
    latitude,
    transformer
):

    x, y = transformer.transform(
        longitude,
        latitude
    )

    cell_x = math.floor(
        x / GRID_CELL_METERS
    )

    cell_y = math.floor(
        y / GRID_CELL_METERS
    )

    return f"{cell_x}_{cell_y}"


def read_source_path(city):

    return COVERAGE_DIR / (
        f"images_{city.lower()}_v3_full.csv"
    )


def output_directory():

    directory = COVERAGE_DIR / "pilot_dataset"

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    return directory


# ==================================================
# FIRST PASS: COUNT IMAGES BY GRID CELL
# ==================================================

def count_grid_cells(city, transformer):

    source_path = read_source_path(city)

    if not source_path.exists():

        raise FileNotFoundError(
            f"Source CSV not found: {source_path}"
        )

    cell_counts = Counter()
    pano_counts = Counter()

    total_images = 0
    valid_images = 0

    with open(
        source_path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            total_images += 1

            try:

                image_id = row.get("image_id")

                longitude = float(
                    row["longitude"]
                )

                latitude = float(
                    row["latitude"]
                )

                if not image_id:
                    continue

                if not (
                    -180 <= longitude <= 180
                    and -90 <= latitude <= 90
                ):
                    continue

            except (
                ValueError,
                TypeError,
                KeyError
            ):

                continue

            cell_id = get_grid_cell(
                longitude,
                latitude,
                transformer
            )

            cell_counts[cell_id] += 1

            if parse_bool(row.get("is_pano")):

                pano_counts[cell_id] += 1

            valid_images += 1

    return (
        cell_counts,
        pano_counts,
        total_images,
        valid_images
    )


# ==================================================
# DISTRIBUTE SAMPLE QUOTAS ACROSS CELLS
# ==================================================

def allocate_quotas(cell_counts, target):

    quotas = {
        cell: 0
        for cell in cell_counts
    }

    remaining = min(
        target,
        sum(cell_counts.values())
    )

    while remaining > 0:

        active_cells = [

            cell for cell in quotas

            if quotas[cell] < cell_counts[cell]

        ]

        if not active_cells:
            break

        share = max(
            1,
            remaining // len(active_cells)
        )

        progress = 0

        for cell in active_cells:

            capacity = (
                cell_counts[cell] - quotas[cell]
            )

            addition = min(
                capacity,
                share,
                remaining
            )

            quotas[cell] += addition

            remaining -= addition
            progress += addition

            if remaining == 0:
                break

        if progress == 0:
            break

    return quotas


# ==================================================
# SECOND PASS: COLLECT RANDOM CANDIDATES
# ==================================================

def collect_candidates(
    city,
    transformer,
    quotas,
    panorama_only=False,
    max_per_sequence=5
):

    source_path = read_source_path(city)

    rng = random.Random(
        RANDOM_SEED
    )

    reservoirs = defaultdict(list)

    seen_per_cell = Counter()

    # Keep a larger candidate reservoir for each cell.
    # This allows the selection algorithm to skip
    # overrepresented sequences and find alternatives.
    limits = {
        cell: max(
            100,
            min(
                2000,
                quotas[cell] * max_per_sequence * 20
            )
        )
        for cell in quotas
    }

    with open(
        source_path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            try:

                longitude = float(
                    row["longitude"]
                )

                latitude = float(
                    row["latitude"]
                )

            except (
                ValueError,
                TypeError
            ):

                continue

            is_panorama = parse_bool(
                row.get("is_pano")
            )

            if panorama_only and not is_panorama:
                continue

            cell_id = get_grid_cell(
                longitude,
                latitude,
                transformer
            )

            if cell_id not in quotas:
                continue

            limit = limits[cell_id]

            if limit <= 0:
                continue

            seen_per_cell[cell_id] += 1

            row = dict(row)

            row["grid_cell_1km"] = cell_id

            pool = reservoirs[cell_id]

            if len(pool) < limit:

                pool.append(row)

            else:

                position = rng.randrange(
                    seen_per_cell[cell_id]
                )

                if position < limit:

                    pool[position] = row

    return reservoirs


# ==================================================
# SELECT WITH SEQUENCE DIVERSITY
# ==================================================

def select_candidates(
    reservoirs,
    quotas,
    max_per_sequence
):

    rng = random.Random(
        RANDOM_SEED
    )

    candidates = {}

    for cell, items in reservoirs.items():

        items = list(items)

        rng.shuffle(items)

        candidates[cell] = items

    # Randomize cell processing order.
    cells = list(quotas.keys())

    rng.shuffle(cells)

    remaining = dict(quotas)

    selected = []

    sequence_counts = Counter()

    # Round-robin through cells.
    # Each sequence has a maximum number of selected images.

    progress = True

    while progress:

        progress = False

        for cell in cells:

            if remaining[cell] <= 0:
                continue

            pool = candidates.get(cell, [])

            while pool:

                item = pool.pop()

                sequence_id = (
                    item.get("sequence_id")
                    or f"image_{item['image_id']}"
                )

                if (
                    sequence_counts[sequence_id]
                    >= max_per_sequence
                ):
                    continue

                sequence_counts[sequence_id] += 1

                item["sampling_type"] = "natural_sample"

                item["sample_sequence_count"] = (
                    sequence_counts[sequence_id]
                )

                selected.append(item)

                remaining[cell] -= 1

                progress = True

                break

    return selected


# ==================================================
# SAVE CSV
# ==================================================

def save_sample(
    city,
    suffix,
    records,
    original_fields
):

    directory = output_directory()

    output_path = directory / (
        f"images_{city.lower()}_{suffix}.csv"
    )

    fields = list(original_fields)

    for extra_field in (
        "grid_cell_1km",
        "sampling_type",
        "sample_sequence_count"
    ):

        if extra_field not in fields:
            fields.append(extra_field)

    with open(
        output_path,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore"
        )

        writer.writeheader()

        writer.writerows(records)

    return output_path


# ==================================================
# BUILD CITY SAMPLE
# ==================================================

def sample_city(city):

    print("\n" + "=" * 65)
    print(f"DATASET SAMPLER: {city.upper()}")
    print("=" * 65)

    transformer = create_transformer(city)

    # --------------------------------------
    # First pass
    # --------------------------------------

    (
        cell_counts,
        pano_counts,
        total_images,
        valid_images
    ) = count_grid_cells(
        city,
        transformer
    )

    print(f"Source rows: {total_images}")
    print(f"Valid images: {valid_images}")
    print(f"Occupied 1 km cells: {len(cell_counts)}")
    print(f"Cells containing panoramas: {len(pano_counts)}")

    # --------------------------------------
    # Main sample
    # --------------------------------------

    main_quotas = allocate_quotas(
        cell_counts,
        TARGET_IMAGES_PER_CITY
    )

    print("\nCollecting main sample candidates...")

    main_candidates = collect_candidates(
        city,
        transformer,
        main_quotas,
        panorama_only=False,
        max_per_sequence=MAX_IMAGES_PER_SEQUENCE
    )

    main_sample = select_candidates(
        main_candidates,
        main_quotas,
        MAX_IMAGES_PER_SEQUENCE
    )

    # --------------------------------------
    # Panorama supplement
    # --------------------------------------

    pano_quotas = allocate_quotas(
        pano_counts,
        TARGET_PANORAMAS_PER_CITY
    )

    print("Collecting panorama candidates...")

    pano_candidates = collect_candidates(
        city,
        transformer,
        pano_quotas,
        panorama_only=True,
        max_per_sequence=MAX_PANORAMAS_PER_SEQUENCE
    )

    panorama_sample = select_candidates(
        pano_candidates,
        pano_quotas,
        MAX_PANORAMAS_PER_SEQUENCE
    )

    for item in panorama_sample:
        item["sampling_type"] = "panorama_supplement"

    # --------------------------------------
    # Obtain CSV fieldnames
    # --------------------------------------

    source_path = read_source_path(city)

    with open(
        source_path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        original_fields = csv.DictReader(
            file
        ).fieldnames

    # --------------------------------------
    # Save files
    # --------------------------------------

    main_path = save_sample(
        city,
        "pilot",
        main_sample,
        original_fields
    )

    pano_path = save_sample(
        city,
        "panorama_supplement",
        panorama_sample,
        original_fields
    )

    # --------------------------------------
    # Summary
    # --------------------------------------

    main_sequence_counts = Counter(
        item.get("sequence_id")
        for item in main_sample
        if item.get("sequence_id")
    )

    pano_sequence_counts = Counter(
        item.get("sequence_id")
        for item in panorama_sample
        if item.get("sequence_id")
    )

    main_cell_counts = Counter(
        item["grid_cell_1km"]
        for item in main_sample
    )

    pano_cell_counts = Counter(
        item["grid_cell_1km"]
        for item in panorama_sample
    )

    main_panoramas = sum(
        1 for item in main_sample
        if parse_bool(item.get("is_pano"))
    )

    report = {

        "city": city,

        "source_images": total_images,

        "valid_images": valid_images,

        "grid_cell_size_m": GRID_CELL_METERS,

        "occupied_cells": len(cell_counts),

        "main_target": TARGET_IMAGES_PER_CITY,

        "main_selected": len(main_sample),

        "main_unique_sequences": len(
            main_sequence_counts
        ),

        "main_occupied_cells": len(
            main_cell_counts
        ),

        "main_panoramic_images": main_panoramas,

        "panorama_target": TARGET_PANORAMAS_PER_CITY,

        "panorama_selected": len(
            panorama_sample
        ),

        "panorama_unique_sequences": len(
            pano_sequence_counts
        ),

        "panorama_occupied_cells": len(
            pano_cell_counts
        ),

        "max_images_per_sequence": (
            MAX_IMAGES_PER_SEQUENCE
        ),

        "max_panoramas_per_sequence": (
            MAX_PANORAMAS_PER_SEQUENCE
        ),

        "random_seed": RANDOM_SEED

    }

    report_path = output_directory() / (
        f"{city.lower()}_sampling_report.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\nSAMPLING REPORT")
    print("-" * 50)

    for key, value in report.items():
        print(f"{key}: {value}")

    print(f"\n[SUCCESS] Main sample: {main_path}")
    print(f"[SUCCESS] Panorama sample: {pano_path}")
    print(f"[SUCCESS] Report: {report_path}")

    return report


# ==================================================
# MAIN
# ==================================================

def main():

    print("=" * 65)
    print("GELOCATE AI - DATASET SAMPLER")
    print("=" * 65)

    reports = []

    for city in CITIES:

        reports.append(
            sample_city(city)
        )

    print("\n" + "=" * 65)
    print("SAMPLING FINISHED")
    print("=" * 65)

    for report in reports:

        print(
            f"{report['city']}: "
            f"{report['main_selected']} main images, "
            f"{report['panorama_selected']} panoramas"
        )


if __name__ == "__main__":
    main()
