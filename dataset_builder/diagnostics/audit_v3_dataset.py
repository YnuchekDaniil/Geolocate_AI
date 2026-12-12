
import csv
import json
import statistics

from collections import Counter
from datetime import datetime, timezone

from shapely.geometry import Point, shape
from shapely.ops import unary_union

from dataset_builder.config import (
    CITIES,
    COVERAGE_DIR
)


# ==========================================
# CONFIGURATION
# ==========================================

CITIES_TO_AUDIT = [
    "Minsk",
    "Grodno"
]


# ==========================================
# HELPERS
# ==========================================

def parse_bool(value):

    return str(value).lower() in (
        "true",
        "1",
        "yes"
    )


def load_boundary(city):

    path = CITIES[city]["boundary_file"]

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    geometries = [
        shape(feature["geometry"])
        for feature in data["features"]
    ]

    return unary_union(geometries)


def timestamp_to_year(timestamp):

    if not timestamp:
        return None

    try:

        date = datetime.fromtimestamp(
            float(timestamp) / 1000,
            tz=timezone.utc
        )

        return date.year

    except (
        ValueError,
        TypeError,
        OverflowError
    ):

        return None


# ==========================================
# AUDIT ONE CITY
# ==========================================

def audit_city(city):

    print("\n" + "=" * 70)
    print(f"DATASET AUDIT: {city.upper()}")
    print("=" * 70)

    slug = city.lower()

    # --------------------------------------
    # Paths
    # --------------------------------------

    images_csv = COVERAGE_DIR / (
        f"images_{slug}_v3_full.csv"
    )

    sequences_csv = COVERAGE_DIR / (
        f"sequences_{slug}_v3_full.csv"
    )

    tile_stats_csv = COVERAGE_DIR / (
        f"tile_stats_{slug}_v3_full.csv"
    )

    report_json = (
        COVERAGE_DIR
        / "reports"
        / f"{slug}_v3_full.json"
    )

    required_files = [
        images_csv,
        sequences_csv,
        tile_stats_csv,
        report_json
    ]

    for path in required_files:

        if not path.exists():

            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    # --------------------------------------
    # Load boundary
    # --------------------------------------

    boundary = load_boundary(city)

    # --------------------------------------
    # IMAGE AUDIT
    # --------------------------------------

    image_ids = set()

    image_sequence_ids = set()

    pano_image_sequence_ids = set()

    images_per_sequence = Counter()

    years = Counter()

    total_images = 0

    missing_image_ids = 0

    duplicate_image_ids = 0

    missing_sequence_ids = 0

    missing_timestamps = 0

    invalid_coordinates = 0

    outside_boundary = 0

    panoramic_images = 0

    oldest_year = None

    newest_year = None

    with open(
        images_csv,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            total_images += 1

            image_id = row.get("image_id")

            if not image_id:

                missing_image_ids += 1

            elif image_id in image_ids:

                duplicate_image_ids += 1

            else:

                image_ids.add(image_id)

            sequence_id = row.get("sequence_id")

            if not sequence_id:

                missing_sequence_ids += 1

            else:

                image_sequence_ids.add(sequence_id)

                images_per_sequence[sequence_id] += 1

            is_pano = parse_bool(
                row.get("is_pano")
            )

            if is_pano:

                panoramic_images += 1

                if sequence_id:
                    pano_image_sequence_ids.add(
                        sequence_id
                    )

            captured_at = row.get(
                "captured_at_ms"
            )

            if not captured_at:

                missing_timestamps += 1

            else:

                year = timestamp_to_year(
                    captured_at
                )

                if year is not None:

                    years[year] += 1

                    oldest_year = (
                        year
                        if oldest_year is None
                        else min(oldest_year, year)
                    )

                    newest_year = (
                        year
                        if newest_year is None
                        else max(newest_year, year)
                    )

            try:

                longitude = float(
                    row["longitude"]
                )

                latitude = float(
                    row["latitude"]
                )

                if not (
                    -180 <= longitude <= 180
                    and -90 <= latitude <= 90
                ):

                    invalid_coordinates += 1
                    continue

                point = Point(
                    longitude,
                    latitude
                )

                if not boundary.covers(point):

                    outside_boundary += 1

            except (
                ValueError,
                TypeError,
                KeyError
            ):

                invalid_coordinates += 1

    # --------------------------------------
    # SEQUENCE AUDIT
    # --------------------------------------

    sequence_ids = set()

    duplicate_sequence_ids = 0

    panoramic_sequences = 0

    geometry_types = Counter()

    geometry_parts = []

    with open(
        sequences_csv,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            sequence_id = row.get(
                "sequence_id"
            )

            if not sequence_id:
                continue

            if sequence_id in sequence_ids:

                duplicate_sequence_ids += 1

            else:

                sequence_ids.add(sequence_id)

            if parse_bool(
                row.get("is_pano")
            ):

                panoramic_sequences += 1

            geometry_types[
                row.get("geometry_type", "Unknown")
            ] += 1

            try:

                geometry_parts.append(
                    int(row.get("geometry_parts") or 0)
                )

            except ValueError:
                pass

    # --------------------------------------
    # IMAGE-SEQUENCE RELATIONSHIP
    # --------------------------------------

    matched_sequences = (
        image_sequence_ids & sequence_ids
    )

    missing_route_sequences = (
        image_sequence_ids - sequence_ids
    )

    pano_matched_sequences = (
        pano_image_sequence_ids & sequence_ids
    )

    sequence_match_rate = (

        len(matched_sequences)
        / len(image_sequence_ids)
        * 100

        if image_sequence_ids else 0

    )

    # --------------------------------------
    # TILE AUDIT
    # --------------------------------------

    image_statuses = Counter()

    sequence_statuses = Counter()

    tile_count = 0

    with open(
        tile_stats_csv,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            tile_count += 1

            image_statuses[
                row.get("image_status", "Unknown")
            ] += 1

            sequence_statuses[
                row.get("sequence_status", "Unknown")
            ] += 1

    # --------------------------------------
    # ORIGINAL REPORT
    # --------------------------------------

    with open(
        report_json,
        "r",
        encoding="utf-8"
    ) as file:

        original_report = json.load(file)

    # --------------------------------------
    # CALCULATE METRICS
    # --------------------------------------

    avg_images_per_sequence = (

        statistics.mean(
            images_per_sequence.values()
        )

        if images_per_sequence else 0

    )

    median_images_per_sequence = (

        statistics.median(
            images_per_sequence.values()
        )

        if images_per_sequence else 0

    )

    pano_percentage = (

        panoramic_images / total_images * 100

        if total_images else 0

    )

    # --------------------------------------
    # PRINT REPORT
    # --------------------------------------

    audit = {

        "city": city,

        "total_image_rows": total_images,

        "unique_image_ids": len(image_ids),

        "missing_image_ids": missing_image_ids,

        "duplicate_image_ids": duplicate_image_ids,

        "missing_sequence_ids": missing_sequence_ids,

        "unique_image_sequence_ids": len(
            image_sequence_ids
        ),

        "total_sequence_rows": len(sequence_ids),

        "duplicate_sequence_ids": duplicate_sequence_ids,

        "missing_route_sequences": len(
            missing_route_sequences
        ),

        "sequence_match_rate_pct": round(
            sequence_match_rate,
            2
        ),

        "panoramic_images": panoramic_images,

        "panoramic_sequences": panoramic_sequences,

        "pano_sequence_ids_matched": len(
            pano_matched_sequences
        ),

        "panoramic_percentage": round(
            pano_percentage,
            3
        ),

        "missing_timestamps": missing_timestamps,

        "invalid_coordinates": invalid_coordinates,

        "images_outside_boundary": outside_boundary,

        "oldest_capture_year": oldest_year,

        "newest_capture_year": newest_year,

        "average_images_per_sequence": round(
            avg_images_per_sequence,
            2
        ),

        "median_images_per_sequence": round(
            median_images_per_sequence,
            2
        ),

        "geometry_types": dict(geometry_types),

        "average_geometry_parts": round(
            statistics.mean(geometry_parts),
            2
        ) if geometry_parts else 0,

        "tile_count": tile_count,

        "image_tile_statuses": dict(
            image_statuses
        ),

        "sequence_tile_statuses": dict(
            sequence_statuses
        )

    }

    for key, value in audit.items():

        print(f"{key}: {value}")

    print("\nORIGINAL V3 REPORT")
    print("-" * 70)

    print(
        json.dumps(
            original_report,
            ensure_ascii=False,
            indent=2
        )
    )

    # --------------------------------------
    # SAVE AUDIT
    # --------------------------------------

    audit_dir = COVERAGE_DIR / "audit"

    audit_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = audit_dir / (
        f"{slug}_audit.json"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            audit,
            file,
            ensure_ascii=False,
            indent=2
        )

    print(
        f"\n[SUCCESS] Audit saved: {output_file}"
    )

    return audit


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 70)
    print("GELOCATE AI - DATASET QUALITY AUDIT")
    print("=" * 70)

    for city in CITIES_TO_AUDIT:

        audit_city(city)

    print("\nAUDIT FINISHED")


if __name__ == "__main__":
    main()
