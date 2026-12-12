
import csv
import json
import math

from collections import defaultdict
from pathlib import Path

from shapely.geometry import (
    LineString,
    MultiLineString,
    mapping
)

from dataset_builder.config import COVERAGE_DIR


CITIES = ["Minsk", "Grodno"]

# Heuristic: do not connect two consecutive
# photos if their GPS distance exceeds this value.
MAX_GAP_METERS = 500


def read_csv(path):

    with open(
        path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


def haversine(lon1, lat1, lon2, lat2):

    radius = 6371000

    lon1, lat1, lon2, lat2 = map(
        math.radians,
        [lon1, lat1, lon2, lat2]
    )

    dlon = lon2 - lon1
    dlat = lat2 - lat1

    a = (
        math.sin(dlat / 2) ** 2
        +
        math.cos(lat1)
        * math.cos(lat2)
        * math.sin(dlon / 2) ** 2
    )

    return (
        2 * radius
        * math.asin(math.sqrt(a))
    )


def parse_bool(value):

    return str(value).lower() in (
        "true",
        "1",
        "yes"
    )


def reconstruct_route(images):

    # Sort by capture time.
    images = sorted(

        images,

        key=lambda item: (
            int(item["captured_at_ms"])
            if item["captured_at_ms"]
            else float("inf"),

            item["image_id"]

        )

    )

    # Remove consecutive identical coordinates.
    points = []

    for image in images:

        point = (
            float(image["longitude"]),
            float(image["latitude"])
        )

        if not points or point != points[-1]:
            points.append(point)

    if len(points) < 2:

        return [], 0

    # Split paths at large spatial jumps.
    segments = []

    current_segment = [points[0]]

    gap_count = 0

    for point in points[1:]:

        previous = current_segment[-1]

        distance = haversine(
            previous[0],
            previous[1],
            point[0],
            point[1]
        )

        if distance > MAX_GAP_METERS:

            gap_count += 1

            if len(current_segment) >= 2:
                segments.append(
                    current_segment
                )

            current_segment = [point]

        else:

            current_segment.append(point)

    if len(current_segment) >= 2:
        segments.append(current_segment)

    return segments, gap_count


def audit_city(city):

    print("\n" + "=" * 65)
    print(f"SEQUENCE RECONCILIATION: {city.upper()}")
    print("=" * 65)

    slug = city.lower()

    images_path = COVERAGE_DIR / (
        f"images_{slug}_v3_full.csv"
    )

    sequences_path = COVERAGE_DIR / (
        f"sequences_{slug}_v3_full.csv"
    )

    if not images_path.exists():
        raise FileNotFoundError(images_path)

    if not sequences_path.exists():
        raise FileNotFoundError(sequences_path)

    images = read_csv(images_path)

    sequences = read_csv(sequences_path)

    # Existing sequence geometries.
    existing_sequence_ids = {
        row["sequence_id"]
        for row in sequences
        if row.get("sequence_id")
    }

    # Group images by sequence ID.
    image_groups = defaultdict(list)

    for image in images:

        sequence_id = image.get(
            "sequence_id"
        )

        if sequence_id:
            image_groups[sequence_id].append(
                image
            )

    all_image_sequence_ids = set(
        image_groups.keys()
    )

    # Sequences without original geometry.
    missing_ids = (
        all_image_sequence_ids
        - existing_sequence_ids
    )

    print(
        f"Image sequence IDs: "
        f"{len(all_image_sequence_ids)}"
    )

    print(
        f"Existing route IDs: "
        f"{len(existing_sequence_ids)}"
    )

    print(
        f"Missing route IDs: "
        f"{len(missing_ids)}"
    )

    audit_rows = []

    reconstructed_features = []

    single_image_sequences = 0
    reconstructable_sequences = 0
    insufficient_sequences = 0

    total_reconstructed_segments = 0

    for sequence_id in sorted(missing_ids):

        group = image_groups[sequence_id]

        segments, gap_count = reconstruct_route(
            group
        )

        pano = any(
            parse_bool(image.get("is_pano"))
            for image in group
        )

        reconstructable = len(segments) > 0

        if len(group) == 1:
            single_image_sequences += 1

        if reconstructable:

            reconstructable_sequences += 1

            total_reconstructed_segments += len(
                segments
            )

            geometries = [
                LineString(segment)
                for segment in segments
            ]

            if len(geometries) == 1:

                geometry = geometries[0]

            else:

                geometry = MultiLineString(
                    geometries
                )

            timestamps = [

                int(image["captured_at_ms"])

                for image in group

                if image.get("captured_at_ms")

            ]

            reconstructed_features.append({

                "type": "Feature",

                "geometry": mapping(geometry),

                "properties": {

                    "sequence_id": sequence_id,

                    "city": city,

                    "source": (
                        "reconstructed_from_image_gps"
                    ),

                    "approximate": True,

                    "image_count": len(group),

                    "geometry_type": geometry.geom_type,

                    "segments": len(segments),

                    "gap_count": gap_count,

                    "is_pano": pano,

                    "captured_at_min_ms": (
                        min(timestamps)
                        if timestamps else None
                    ),

                    "captured_at_max_ms": (
                        max(timestamps)
                        if timestamps else None
                    )

                }

            })

        else:

            insufficient_sequences += 1

        timestamps = [

            int(image["captured_at_ms"])

            for image in group

            if image.get("captured_at_ms")

        ]

        audit_rows.append({

            "sequence_id": sequence_id,

            "city": city,

            "image_count": len(group),

            "is_pano": pano,

            "reconstructable": reconstructable,

            "segments": len(segments),

            "gap_count": gap_count,

            "first_capture_ms": (
                min(timestamps)
                if timestamps else None
            ),

            "last_capture_ms": (
                max(timestamps)
                if timestamps else None
            ),

            "reason": (
                "gps_route_reconstructed"
                if reconstructable
                else "insufficient_distinct_points"
            )

        })

    # Output directory.
    output_dir = COVERAGE_DIR / "reconciliation"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save missing sequence audit.
    audit_path = output_dir / (
        f"{slug}_missing_sequences.csv"
    )

    fieldnames = [

        "sequence_id",
        "city",
        "image_count",
        "is_pano",
        "reconstructable",
        "segments",
        "gap_count",
        "first_capture_ms",
        "last_capture_ms",
        "reason"

    ]

    with open(
        audit_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(audit_rows)

    # Save reconstructed routes.
    geojson_path = output_dir / (
        f"{slug}_reconstructed_routes.geojson"
    )

    with open(
        geojson_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(

            {
                "type": "FeatureCollection",

                "features": reconstructed_features

            },

            file,

            ensure_ascii=False,

            indent=2

        )

    # Summary.
    summary = {

        "city": city,

        "image_sequence_ids": len(
            all_image_sequence_ids
        ),

        "existing_route_ids": len(
            existing_sequence_ids
        ),

        "missing_route_ids": len(
            missing_ids
        ),

        "single_image_sequences": (
            single_image_sequences
        ),

        "reconstructable_sequences": (
            reconstructable_sequences
        ),

        "insufficient_sequences": (
            insufficient_sequences
        ),

        "reconstructed_segments": (
            total_reconstructed_segments
        ),

        "max_gap_meters": MAX_GAP_METERS

    }

    summary_path = output_dir / (
        f"{slug}_reconciliation.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\nRECONCILIATION REPORT")
    print("-" * 50)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\n[SUCCESS] Reconciliation completed.")

    print(f"CSV: {audit_path}")
    print(f"GeoJSON: {geojson_path}")
    print(f"Report: {summary_path}")

    return summary


def main():

    print("=" * 65)
    print("GELOCATE AI - SEQUENCE RECONCILIATION")
    print("=" * 65)

    for city in CITIES:
        audit_city(city)

    print("\nALL CITIES PROCESSED")


if __name__ == "__main__":
    main()
