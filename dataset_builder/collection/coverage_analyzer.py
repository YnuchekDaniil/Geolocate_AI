
import argparse
import csv
import json
import logging
import time
import traceback
import re
import folium
import mercantile

from folium.plugins import (
    FastMarkerCluster,
    HeatMap
)

from shapely.geometry import (
    shape,
    box,
    Point
)

from shapely.ops import unary_union
from shapely.validation import explain_validity

from dataset_builder.config import (
    CITIES,
    COVERAGE_DIR
)

from dataset_builder.mapillary_client import (
    initialize_client
)


# ==================================================
# CONFIGURATION
# ==================================================

ZOOM_LEVEL = 14

REQUEST_DELAY = 0.15

IMAGE_FIELDS = [
    "image_id",
    "sequence_id",
    "city",
    "latitude",
    "longitude",
    "captured_at_ms",
    "captured_at_utc",
    "is_pano",
    "compass_angle",
    "tile_z",
    "tile_x",
    "tile_y"
]


# ==================================================
# GEOJSON NORMALIZATION
# ==================================================


def normalize_geojson(result):
    """
    Convert Mapillary SDK response to dictionary.

    None is handled separately as a response
    without GeoJSON data.
    """

    if result is None:
        return {
            "type": "FeatureCollection",
            "features": []
        }

    if hasattr(result, "to_dict"):
        return result.to_dict()

    if isinstance(result, dict):
        return result

    raise TypeError(
        f"Unsupported response type: {type(result)}"
    )



# ==================================================
# LOAD AND VALIDATE CITY BOUNDARY
# ==================================================

def load_city_boundary(city_name):

    boundary_path = CITIES[city_name]["boundary_file"]

    if not boundary_path.exists():

        raise FileNotFoundError(
            f"Boundary file not found: {boundary_path}"
        )

    with open(
        boundary_path,
        "r",
        encoding="utf-8"
    ) as file:

        geojson = json.load(file)

    features = geojson.get("features", [])

    if not features:

        raise ValueError(
            f"No features in {boundary_path}"
        )

    geometries = []

    for feature in features:

        geometry_data = feature.get("geometry")

        if not geometry_data:
            continue

        geometry = shape(geometry_data)

        if geometry.geom_type not in (
            "Polygon",
            "MultiPolygon"
        ):

            raise ValueError(
                f"Invalid geometry type: "
                f"{geometry.geom_type}"
            )

        if not geometry.is_valid:

            raise ValueError(
                "Invalid city boundary: "
                + explain_validity(geometry)
            )

        geometries.append(geometry)

    if not geometries:

        raise ValueError(
            f"No valid polygon for {city_name}"
        )

    boundary = unary_union(geometries)

    if not boundary.is_valid:

        raise ValueError(
            "Merged city boundary is invalid: "
            + explain_validity(boundary)
        )

    print(f"[OK] Boundary loaded: {city_name}")
    print(f"[INFO] Geometry: {boundary.geom_type}")
    print(f"[INFO] Area (square degrees): {boundary.area:.6f}")

    return boundary, geojson


# ==================================================
# GENERATE TILES INTERSECTING CITY
# ==================================================

def generate_city_tiles(boundary):

    west, south, east, north = boundary.bounds

    candidate_tiles = mercantile.tiles(
        west,
        south,
        east,
        north,
        zooms=ZOOM_LEVEL
    )

    result = []

    for tile in candidate_tiles:

        tile_bounds = mercantile.bounds(tile)

        tile_polygon = box(
            tile_bounds.west,
            tile_bounds.south,
            tile_bounds.east,
            tile_bounds.north
        )

        if boundary.intersects(tile_polygon):

            result.append(tile)

    return result


# ==================================================
# SPATIALLY UNIFORM TILE SAMPLING
# ==================================================

def select_sample_tiles(tiles, limit, boundary):

    if limit is None or limit >= len(tiles):
        return list(tiles)

    if limit <= 0:
        raise ValueError(
            "Tile limit must be positive"
        )

    if limit == 1:

        representative = boundary.representative_point()

        selected = min(
            tiles,
            key=lambda tile: (
                (tile.x + 0.5 - mercantile.tile(
                    representative.x,
                    representative.y,
                    ZOOM_LEVEL
                ).x) ** 2
                +
                (tile.y + 0.5 - mercantile.tile(
                    representative.x,
                    representative.y,
                    ZOOM_LEVEL
                ).y) ** 2
            )
        )

        return [selected]

    # Start near the center of the city's bounding box.

    representative = boundary.representative_point()

    center_tile = mercantile.tile(
        representative.x,
        representative.y,
        ZOOM_LEVEL
    )

    first_tile = min(
        tiles,
        key=lambda tile: (
            (tile.x - center_tile.x) ** 2
            +
            (tile.y - center_tile.y) ** 2
        )
    )

    selected = [first_tile]

    remaining = [
        tile for tile in tiles
        if tile != first_tile
    ]

    # Farthest-point sampling:
    # each next tile is selected as far as possible
    # from previously selected tiles.

    while remaining and len(selected) < limit:

        next_tile = max(
            remaining,

            key=lambda tile: min(
                (tile.x - chosen.x) ** 2
                +
                (tile.y - chosen.y) ** 2
                for chosen in selected
            )
        )

        selected.append(next_tile)
        remaining.remove(next_tile)

    return selected


# ==================================================
# TIMESTAMP AND BOOLEAN HELPERS
# ==================================================

def timestamp_to_utc(timestamp):

    if timestamp is None:
        return None

    try:

        from datetime import datetime, timezone

        value = datetime.fromtimestamp(
            float(timestamp) / 1000,
            tz=timezone.utc
        )

        return value.isoformat()

    except (ValueError, TypeError, OverflowError):

        return None


def parse_boolean(value):

    if isinstance(value, bool):
        return value

    if isinstance(value, str):

        return value.lower() in (
            "true",
            "1",
            "yes"
        )

    return bool(value)


# ==================================================
# EXTRACT IMAGES INSIDE CITY
# ==================================================

def extract_image_records(
    geojson,
    city_name,
    boundary,
    tile
):

    records = []

    features = geojson.get(
        "features", []
    )

    for feature in features:

        properties = feature.get(
            "properties", {}
        ) or {}

        geometry = feature.get(
            "geometry", {}
        ) or {}

        coordinates = geometry.get(
            "coordinates"
        )

        if not coordinates or len(coordinates) < 2:
            continue

        longitude = float(coordinates[0])
        latitude = float(coordinates[1])

        image_point = Point(
            longitude,
            latitude
        )

        # Keep only images inside the actual city boundary.

        if not boundary.covers(image_point):
            continue

        image_id = properties.get(
            "id",
            feature.get("id")
        )

        if image_id is None:
            continue

        captured_at = properties.get(
            "captured_at"
        )

        records.append({

            "image_id": str(image_id),

            "sequence_id": properties.get(
                "sequence_id"
            ),

            "city": city_name,

            "latitude": latitude,

            "longitude": longitude,

            "captured_at_ms": captured_at,

            "captured_at_utc": timestamp_to_utc(
                captured_at
            ),

            "is_pano": parse_boolean(
                properties.get("is_pano", False)
            ),

            "compass_angle": properties.get(
                "compass_angle"
            ),

            "tile_z": tile.z,

            "tile_x": tile.x,

            "tile_y": tile.y

        })

    return records


# ==================================================
# SAVE CSV
# ==================================================

def save_csv(file_path, records, fieldnames):

    with open(
        file_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(records)


# ==================================================
# SAVE GEOJSON
# ==================================================

def save_image_geojson(file_path, records):

    features = []

    for record in records:

        features.append({

            "type": "Feature",

            "geometry": {

                "type": "Point",

                "coordinates": [
                    record["longitude"],
                    record["latitude"]
                ]

            },

            "properties": record

        })

    geojson = {

        "type": "FeatureCollection",

        "features": features

    }

    with open(
        file_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            geojson,
            file,
            ensure_ascii=False,
            indent=2
        )


# ==================================================
# CREATE COVERAGE MAP
# ==================================================

def create_coverage_map(
    city_name,
    boundary,
    boundary_geojson,
    records,
    suffix
):

    representative = boundary.representative_point()

    map_object = folium.Map(

        location=[
            representative.y,
            representative.x
        ],

        zoom_start=12,

        control_scale=True

    )

    # City administrative boundary.

    folium.GeoJson(

        boundary_geojson,

        name="City boundary",

        style_function=lambda feature: {

            "color": "#1565C0",

            "weight": 3,

            "fillColor": "#42A5F5",

            "fillOpacity": 0.08

        }

    ).add_to(map_object)

    # Image point cluster.

    points = [

        [
            record["latitude"],
            record["longitude"]
        ]

        for record in records

    ]

    if points:

        FastMarkerCluster(

            data=points,

            name="Image locations"

        ).add_to(map_object)

        # Heatmap.

        HeatMap(

            data=[
                [
                    record["latitude"],
                    record["longitude"],
                    1
                ]

                for record in records
            ],

            name="Image density",

            radius=20,

            blur=15,

            min_opacity=0.25

        ).add_to(map_object)

        # Show panoramic images as separate red markers.

        panoramas = [

            record for record in records
            if record["is_pano"]

        ]

        pano_group = folium.FeatureGroup(
            name="Panoramic images"
        )

        for record in panoramas:

            folium.CircleMarker(

                location=[
                    record["latitude"],
                    record["longitude"]
                ],

                radius=5,

                color="red",

                fill=True,

                fill_opacity=0.85,

                popup=(
                    f"Image ID: {record['image_id']}<br>"
                    f"Sequence: {record['sequence_id']}"
                )

            ).add_to(pano_group)

        pano_group.add_to(map_object)

    # Fit the map to the actual city geometry.

    min_x, min_y, max_x, max_y = boundary.bounds

    map_object.fit_bounds([

        [min_y, min_x],

        [max_y, max_x]

    ])

    folium.LayerControl().add_to(map_object)

    map_path = COVERAGE_DIR / (
        f"coverage_{city_name.lower()}_{suffix}.html"
    )

    map_object.save(str(map_path))

    print(f"[OK] Map saved: {map_path}")


# ==================================================
# ANALYZE CITY
# ==================================================

def analyze_city(
    client,
    city_name,
    max_tiles=None
):

    print("\n" + "=" * 65)
    print(f"CITY: {city_name.upper()}")
    print("=" * 65)

    # Load real administrative geometry.

    boundary, boundary_geojson = load_city_boundary(
        city_name
    )

    # Generate all intersecting tiles.

    all_tiles = generate_city_tiles(
        boundary
    )

    selected_tiles = select_sample_tiles(
        all_tiles,
        max_tiles,
        boundary
    )

    print(
        f"\nTotal boundary-intersecting tiles: "
        f"{len(all_tiles)}"
    )

    print(
        f"Tiles selected for scanning: "
        f"{len(selected_tiles)}"
    )

    image_records = {}

    tile_statistics = []

    successful_tiles = 0
    empty_tiles = 0
    failed_tiles = 0
    no_data_responses = 0
    consecutive_errors = 0


    # --------------------------------------
    # SCAN TILES
    # --------------------------------------

    for index, tile in enumerate(
        selected_tiles,
        start=1
    ):

        tile_bounds = mercantile.bounds(tile)

        latitude = (
            tile_bounds.south + tile_bounds.north
        ) / 2

        longitude = (
            tile_bounds.west + tile_bounds.east
        ) / 2

        print(
            f"\n[{index}/{len(selected_tiles)}] "
            f"X={tile.x}, Y={tile.y}, Z={tile.z}"
        )

        # Default values for this tile.
        status = "error"
        raw_feature_count = 0
        images_in_boundary = 0
        new_images = 0
        duplicate_images = 0
        no_data_response = False
        stop_scanning = False

        try:

            # Request all image types explicitly.
            result = client.get_image_close_to(

                latitude=latitude,

                longitude=longitude,

                zoom=ZOOM_LEVEL,

                image_type="all"

            )

            no_data_response = result is None

            geojson = normalize_geojson(result)

            raw_features = geojson.get(
                "features", []
            )

            raw_feature_count = len(raw_features)

            records = extract_image_records(

                geojson,

                city_name,

                boundary,

                tile

            )

            images_in_boundary = len(records)

            # Deduplicate images by image ID.

            for record in records:

                image_id = record["image_id"]

                if image_id in image_records:

                    duplicate_images += 1

                else:

                    image_records[image_id] = record

                    new_images += 1

            # Determine tile status.

            if no_data_response:

                no_data_responses += 1

                status = "no_data_response"

                print(
                    "[INFO] SDK returned None. "
                    "Recorded separately."
                )

            elif records:

                successful_tiles += 1

                status = "success"

                print(
                    f"[OK] Images inside boundary: "
                    f"{images_in_boundary}"
                )

                print(
                    f"[OK] New unique images: "
                    f"{new_images}"
                )

            else:

                empty_tiles += 1

                status = "empty"

                print(
                    "[INFO] No images inside "
                    "city boundary"
                )

            consecutive_errors = 0

        except Exception as error:

            failed_tiles += 1

            consecutive_errors += 1

            # Protect access token in traceback.
            trace_text = traceback.format_exc()

            trace_text = re.sub(
                r"(?i)(access_token=)[^&\s]+",
                r"\1<REDACTED>",
                trace_text
            )

            trace_text = re.sub(
                r"MLY\|[^&\s'\"<>]+",
                "MLY|<REDACTED>",
                trace_text
            )

            status = "error"

            print(
                f"[ERROR] {type(error).__name__}"
            )

            print("[TRACEBACK]")
            print(trace_text)

            if consecutive_errors >= 3:

                stop_scanning = True

        finally:

            # IMPORTANT:
            # Exactly one statistics record per tile.

            tile_statistics.append({

                "city": city_name,

                "tile_z": tile.z,

                "tile_x": tile.x,

                "tile_y": tile.y,

                "api_features": raw_feature_count,

                "images_in_boundary": images_in_boundary,

                "new_unique_images": new_images,

                "duplicate_images": duplicate_images,

                "status": status

            })

            time.sleep(REQUEST_DELAY)

        if stop_scanning:

            print(
                "[STOP] Three consecutive request errors."
            )

            break

        # --------------------------------------
        # STATISTICS
        # --------------------------------------

        records = list(image_records.values())

        total_images = len(records)

        panoramas = sum(
            1 for record in records
            if record["is_pano"]
        )

        flat_images = total_images - panoramas

        sequences = {
            record["sequence_id"]
            for record in records
            if record["sequence_id"]
        }

        # Recalculate counters from tile records.
        # This prevents accidental double counting.

        queried_tiles = len(tile_statistics)

        successful_tiles = sum(
            1 for tile in tile_statistics
            if tile["status"] == "success"
        )

        empty_tiles = sum(
            1 for tile in tile_statistics
            if tile["status"] == "empty"
        )

        no_data_responses = sum(
            1 for tile in tile_statistics
            if tile["status"] == "no_data_response"
        )

        failed_tiles = sum(
            1 for tile in tile_statistics
            if tile["status"] == "error"
        )

        completed_tiles = (
                successful_tiles + empty_tiles
        )

        occupancy_rate = (
            successful_tiles / completed_tiles * 100
            if completed_tiles else 0
        )

        # Check that every requested tile
        # has exactly one statistics entry.

        assert queried_tiles == (
                successful_tiles
                + empty_tiles
                + no_data_responses
                + failed_tiles
        ), "Tile statistics count mismatch"

        suffix = (
            "v2_full"
            if max_tiles is None
            else "v2_sample"
        )

    # --------------------------------------
    # COVERAGE REPORT
    # --------------------------------------

    report = {

        "city": city_name,

        "zoom_level": ZOOM_LEVEL,

        "boundary_geometry": boundary.geom_type,

        "total_boundary_tiles": len(all_tiles),

        "queried_tiles": queried_tiles,

        "tiles_with_images": successful_tiles,

        "empty_tiles": empty_tiles,

        "failed_tiles": failed_tiles,

        "completed_tiles": completed_tiles,

        "no_data_responses": no_data_responses,

        "tile_occupancy_rate_pct": round(
            occupancy_rate,
            2
        ),

        "unique_images": total_images,

        "unique_sequences": len(sequences),

        "panoramas": panoramas,

        "flat_images": flat_images,

        "scan_mode": (
            "full"
            if max_tiles is None
            else "sample"
        )

    }

    print("\n" + "=" * 65)
    print("COVERAGE ANALYSIS REPORT")
    print("=" * 65)

    for key, value in report.items():

        print(f"{key}: {value}")

    # --------------------------------------
    # SAVE DATA
    # --------------------------------------

    image_csv = COVERAGE_DIR / (
        f"images_{city_name.lower()}_{suffix}.csv"
    )

    image_geojson = COVERAGE_DIR / (
        f"images_{city_name.lower()}_{suffix}.geojson"
    )

    tile_csv = COVERAGE_DIR / (
        f"tile_stats_{city_name.lower()}_{suffix}.csv"
    )

    report_json = COVERAGE_DIR / (
        f"report_{city_name.lower()}_{suffix}.json"
    )

    save_csv(
        image_csv,
        records,
        IMAGE_FIELDS
    )

    save_image_geojson(
        image_geojson,
        records
    )

    save_csv(
        tile_csv,
        tile_statistics,
        [
            "city",
            "tile_z",
            "tile_x",
            "tile_y",
            "api_features",
            "images_in_boundary",
            "new_unique_images",
            "duplicate_images",
            "status"
        ]
    )

    with open(
        report_json,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2
        )

    create_coverage_map(

        city_name,

        boundary,

        boundary_geojson,

        records,

        suffix

    )

    print("\n[SUCCESS] City analysis completed.")

    return report


# ==================================================
# MAIN
# ==================================================

def main():

    parser = argparse.ArgumentParser(

        description=(
            "Mapillary Coverage Analyzer v2"
        )

    )

    parser.add_argument(

        "--city",

        choices=[
            "minsk",
            "grodno",
            "both"
        ],

        default="both"

    )

    parser.add_argument(

        "--max-tiles",

        type=int,

        default=12

    )

    parser.add_argument(

        "--full",

        action="store_true"

    )

    args = parser.parse_args()

    if args.max_tiles <= 0:

        parser.error(
            "--max-tiles must be positive"
        )

    if args.city == "both":

        cities = [
            "Minsk",
            "Grodno"
        ]

    elif args.city == "minsk":

        cities = ["Minsk"]

    else:

        cities = ["Grodno"]

    # --------------------------------------
    # CHECK BOUNDARY FILES
    # --------------------------------------

    for city in cities:

        boundary, _ = load_city_boundary(city)

        print(
            f"[READY] {city}: "
            f"{boundary.geom_type}"
        )

    # --------------------------------------
    # ESTIMATE REQUEST COUNT
    # --------------------------------------

    planned_counts = {}

    for city in cities:

        boundary, _ = load_city_boundary(city)

        tiles = generate_city_tiles(boundary)

        planned_counts[city] = len(tiles)

    print("\n" + "=" * 65)
    print("MAPILLARY COVERAGE ANALYZER v2")
    print("=" * 65)

    for city, count in planned_counts.items():

        selected = (

            count

            if args.full

            else min(count, args.max_tiles)

        )

        print(
            f"{city}: {selected} / {count} tiles"
        )

    # --------------------------------------
    # FULL SCAN CONFIRMATION
    # --------------------------------------

    if args.full:

        total = sum(
            planned_counts.values()
        )

        print(
            f"\nFull scan: approximately "
            f"{total} tile requests."
        )

        confirmation = input(
            "Type YES to continue: "
        )

        if confirmation != "YES":

            print("Cancelled.")

            return

    # --------------------------------------
    # INITIALIZE API
    # --------------------------------------

    client = initialize_client()

    reports = []

    max_tiles = (

        None

        if args.full

        else args.max_tiles

    )

    # --------------------------------------
    # ANALYZE CITIES
    # --------------------------------------

    for city in cities:

        report = analyze_city(

            client,

            city,

            max_tiles=max_tiles

        )

        reports.append(report)

    print("\n" + "=" * 65)
    print("ALL CITY ANALYSES COMPLETED")
    print("=" * 65)

    for report in reports:

        print(

            f"{report['city']}: "

            f"{report['unique_images']} images, "

            f"{report['unique_sequences']} sequences"

        )


if __name__ == "__main__":
    main()
