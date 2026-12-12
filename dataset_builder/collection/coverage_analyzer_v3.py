
import argparse
import csv
import json
import re
import time
import traceback
from datetime import datetime, timezone
from collections import defaultdict

import folium
import mercantile

from folium.plugins import FastMarkerCluster, HeatMap

from shapely.geometry import (
    shape,
    box,
    Point,
    LineString,
    MultiLineString,
    GeometryCollection,
    mapping
)

from shapely.ops import unary_union

from mapillary.models.api.vector_tiles import (
    VectorTilesAdapter
)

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

REQUEST_DELAY = 0.25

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

SEQUENCE_FIELDS = [
    "sequence_id",
    "city",
    "representative_image_id",
    "captured_at_ms",
    "captured_at_utc",
    "is_pano",
    "geometry_type",
    "geometry_parts"
]


# ==================================================
# COMMON HELPERS
# ==================================================

def normalize_response(result):

    if result is None:
        return None

    if hasattr(result, "to_dict"):
        return result.to_dict()

    if isinstance(result, dict):
        return result

    raise TypeError(
        f"Unsupported response type: {type(result)}"
    )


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


def timestamp_to_utc(timestamp):

    if timestamp is None:
        return None

    try:

        value = datetime.fromtimestamp(
            float(timestamp) / 1000,
            tz=timezone.utc
        )

        return value.isoformat()

    except (
        ValueError,
        TypeError,
        OverflowError
    ):

        return None


def redact_traceback(error):

    trace = "".join(
        traceback.format_exception(
            type(error),
            error,
            error.__traceback__
        )
    )

    trace = re.sub(
        r"(?i)(access_token=)[^&\s]+",
        r"\1<REDACTED>",
        trace
    )

    trace = re.sub(
        r"MLY\|[^&\s'\"<>]+",
        "MLY|<REDACTED>",
        trace
    )

    return trace


# ==================================================
# BOUNDARIES
# ==================================================

def load_city_boundary(city_name):

    boundary_path = CITIES[city_name]["boundary_file"]

    if not boundary_path.exists():

        raise FileNotFoundError(
            f"Boundary not found: {boundary_path}"
        )

    with open(
        boundary_path,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    geometries = []

    for feature in data.get("features", []):

        geometry_data = feature.get("geometry")

        if not geometry_data:
            continue

        geometry = shape(geometry_data)

        if geometry.geom_type not in (
            "Polygon",
            "MultiPolygon"
        ):

            raise ValueError(
                f"Unexpected geometry: {geometry.geom_type}"
            )

        if not geometry.is_valid:

            raise ValueError(
                f"Invalid boundary: {geometry.geom_type}"
            )

        geometries.append(geometry)

    if not geometries:

        raise ValueError(
            f"No polygon found for {city_name}"
        )

    boundary = unary_union(geometries)

    print(f"[OK] Boundary loaded: {city_name}")

    return boundary, data


# ==================================================
# TILES
# ==================================================

def generate_city_tiles(boundary):

    west, south, east, north = boundary.bounds

    candidates = mercantile.tiles(
        west,
        south,
        east,
        north,
        zooms=ZOOM_LEVEL
    )

    tiles = []

    for tile in candidates:

        bounds = mercantile.bounds(tile)

        tile_polygon = box(
            bounds.west,
            bounds.south,
            bounds.east,
            bounds.north
        )

        if boundary.intersects(tile_polygon):
            tiles.append(tile)

    return tiles


def select_sample_tiles(tiles, limit, boundary):

    if limit is None or limit >= len(tiles):
        return list(tiles)

    if limit <= 0:
        raise ValueError(
            "Tile limit must be positive"
        )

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

    # Farthest-point sampling.
    # Distributes sample tiles across the city.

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
# IMAGE LAYER
# ==================================================

def extract_images(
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
            "coordinates", []
        )

        if not coordinates or len(coordinates) < 2:
            continue

        longitude = float(coordinates[0])
        latitude = float(coordinates[1])

        point = Point(
            longitude,
            latitude
        )

        if not boundary.covers(point):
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
# SEQUENCE GEOMETRY HELPERS
# ==================================================

def extract_line_parts(geometry):

    """
    Extract LineString components from:
    LineString, MultiLineString or GeometryCollection.
    """

    if geometry.is_empty:
        return []

    if isinstance(geometry, LineString):

        if len(geometry.coords) >= 2:
            return [geometry]

        return []

    if isinstance(
        geometry,
        (MultiLineString, GeometryCollection)
    ):

        result = []

        for part in geometry.geoms:

            result.extend(
                extract_line_parts(part)
            )

        return result

    return []


def extract_sequences(
    geojson,
    city_name,
    boundary
):

    records = []

    features = geojson.get(
        "features", []
    )

    for feature in features:

        properties = feature.get(
            "properties", {}
        ) or {}

        geometry_data = feature.get(
            "geometry"
        )

        if not geometry_data:
            continue

        sequence_id = properties.get(
            "id",
            feature.get("id")
        )

        if sequence_id is None:
            continue

        original_geometry = shape(
            geometry_data
        )

        # Support LineString and MultiLineString.

        if original_geometry.geom_type not in (
            "LineString",
            "MultiLineString"
        ):

            continue

        if not original_geometry.intersects(boundary):
            continue

        # Clip route to the city boundary.
        clipped_geometry = original_geometry.intersection(
            boundary
        )

        line_parts = extract_line_parts(
            clipped_geometry
        )

        if not line_parts:
            continue

        captured_at = properties.get(
            "captured_at"
        )

        records.append({

            "sequence_id": str(sequence_id),

            "city": city_name,

            "representative_image_id": properties.get(
                "image_id"
            ),

            "captured_at_ms": captured_at,

            "captured_at_utc": timestamp_to_utc(
                captured_at
            ),

            "is_pano": parse_boolean(
                properties.get("is_pano", False)
            ),

            "geometry_parts": line_parts

        })

    return records


# ==================================================
# CHECKPOINT / RESUME
# ==================================================

def make_tile_key(tile):
    return f"{tile.z}/{tile.x}/{tile.y}"


def get_checkpoint_path(city_name, suffix):

    checkpoint_dir = COVERAGE_DIR / "checkpoints"

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    return checkpoint_dir / (
        f"{city_name.lower()}_{suffix}_checkpoint.json"
    )


def save_checkpoint(
    city_name,
    suffix,
    image_storage,
    sequence_storage,
    tile_statistics
):

    path = get_checkpoint_path(
        city_name,
        suffix
    )

    # Convert Shapely geometries to GeoJSON dictionaries.
    sequences_data = {}

    for sequence_id, record in sequence_storage.items():

        sequences_data[sequence_id] = {

            "sequence_id": record["sequence_id"],
            "city": record["city"],

            "representative_image_id": (
                record["representative_image_id"]
            ),

            "captured_at_ms": record["captured_at_ms"],
            "captured_at_utc": record["captured_at_utc"],
            "is_pano": record["is_pano"],

            "geometry_parts": [
                mapping(part)
                for part in record["geometry_parts"]
            ]

        }

    data = {

        "city": city_name,

        "images": list(
            image_storage.values()
        ),

        "sequences": sequences_data,

        "tile_statistics": tile_statistics

    }

    # Save atomically to avoid corrupting the checkpoint
    # if the program is interrupted during writing.

    temp_path = path.with_suffix(".tmp")

    with open(
        temp_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            ensure_ascii=False
        )

    temp_path.replace(path)

    print("[CHECKPOINT] Progress saved.")


def load_checkpoint(city_name, suffix):

    path = get_checkpoint_path(
        city_name,
        suffix
    )

    if not path.exists():

        print("[CHECKPOINT] No previous progress found.")

        return {}, {}, []

    print(
        f"[CHECKPOINT] Loading previous progress: {path}"
    )

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    image_storage = {

        record["image_id"]: record

        for record in data.get("images", [])

    }

    sequence_storage = {}

    for sequence_id, record in data.get(
        "sequences", {}
    ).items():

        record["geometry_parts"] = [

            shape(geometry)

            for geometry in record["geometry_parts"]

        ]

        sequence_storage[sequence_id] = record

    tile_statistics = data.get(
        "tile_statistics", []
    )

    print(
        f"[CHECKPOINT] Images restored: "
        f"{len(image_storage)}"
    )

    print(
        f"[CHECKPOINT] Sequences restored: "
        f"{len(sequence_storage)}"
    )

    print(
        f"[CHECKPOINT] Tile records restored: "
        f"{len(tile_statistics)}"
    )

    return (
        image_storage,
        sequence_storage,
        tile_statistics
    )


# ==================================================
# SAVE HELPERS
# ==================================================

def save_csv(path, records, fields):

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(records)


def save_image_geojson(path, records):

    features = []

    for record in records:

        properties = {
            key: value
            for key, value in record.items()
        }

        features.append({

            "type": "Feature",

            "geometry": {

                "type": "Point",

                "coordinates": [
                    record["longitude"],
                    record["latitude"]
                ]

            },

            "properties": properties

        })

    data = {

        "type": "FeatureCollection",

        "features": features

    }

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2
        )


def save_sequence_geojson(path, sequences):

    features = []

    for record in sequences:

        geometry_parts = record["geometry_parts"]

        # Merge route fragments belonging to the same sequence.
        merged = unary_union(geometry_parts)

        final_parts = extract_line_parts(merged)

        if not final_parts:
            continue

        if len(final_parts) == 1:

            final_geometry = final_parts[0]

        else:

            final_geometry = MultiLineString(
                final_parts
            )

        properties = {

            "sequence_id": record["sequence_id"],

            "city": record["city"],

            "representative_image_id": (
                record["representative_image_id"]
            ),

            "captured_at_ms": record["captured_at_ms"],

            "captured_at_utc": record["captured_at_utc"],

            "is_pano": record["is_pano"],

            "geometry_type": final_geometry.geom_type,

            "geometry_parts": len(final_parts)

        }

        features.append({

            "type": "Feature",

            "geometry": mapping(final_geometry),

            "properties": properties

        })

    data = {

        "type": "FeatureCollection",

        "features": features

    }

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2
        )


# ==================================================
# BUILD FINAL SEQUENCE RECORDS
# ==================================================

def finalize_sequences(sequence_storage):

    result = []

    for sequence_id, record in sequence_storage.items():

        parts = record["geometry_parts"]

        merged = unary_union(parts)

        final_parts = extract_line_parts(merged)

        if not final_parts:
            continue

        result.append({

            "sequence_id": sequence_id,

            "city": record["city"],

            "representative_image_id": (
                record["representative_image_id"]
            ),

            "captured_at_ms": record["captured_at_ms"],

            "captured_at_utc": record["captured_at_utc"],

            "is_pano": record["is_pano"],

            "geometry_type": (
                "LineString"
                if len(final_parts) == 1
                else "MultiLineString"
            ),

            "geometry_parts": final_parts

        })

    return result


# ==================================================
# MAP VISUALIZATION
# ==================================================

def create_coverage_map(
    city_name,
    boundary,
    boundary_geojson,
    images,
    sequences,
    suffix
):

    center = boundary.representative_point()

    map_object = folium.Map(

        location=[
            center.y,
            center.x
        ],

        zoom_start=12,

        control_scale=True

    )

    # City boundary.

    folium.GeoJson(

        boundary_geojson,

        name="City boundary",

        style_function=lambda feature: {

            "color": "#1565C0",

            "weight": 3,

            "fillColor": "#42A5F5",

            "fillOpacity": 0.06

        }

    ).add_to(map_object)

    # Image locations.

    image_points = [

        [
            record["latitude"],
            record["longitude"]
        ]

        for record in images

    ]

    if image_points:

        FastMarkerCluster(

            data=image_points,

            name="All images"

        ).add_to(map_object)

        # Image density.

        HeatMap(

            data=[

                [
                    record["latitude"],
                    record["longitude"],
                    1
                ]

                for record in images

            ],

            name="Image density",

            radius=20,

            blur=15,

            min_opacity=0.25

        ).add_to(map_object)

    # Panoramic images.

    pano_group = folium.FeatureGroup(
        name="Panoramic images"
    )

    for record in images:

        if not record["is_pano"]:
            continue

        folium.CircleMarker(

            location=[
                record["latitude"],
                record["longitude"]
            ],

            radius=4,

            color="red",

            fill=True,

            fill_opacity=0.85,

            popup=(
                f"Image: {record['image_id']}<br>"
                f"Sequence: {record['sequence_id']}"
            )

        ).add_to(pano_group)

    pano_group.add_to(map_object)

    # Routes.

    regular_routes = []
    panoramic_routes = []

    for record in sequences:

        parts = record["geometry_parts"]

        merged = unary_union(parts)

        final_parts = extract_line_parts(merged)

        if not final_parts:
            continue

        if len(final_parts) == 1:
            route_geometry = final_parts[0]
        else:
            route_geometry = MultiLineString(final_parts)

        feature = {

            "type": "Feature",

            "geometry": mapping(route_geometry),

            "properties": {

                "sequence_id": record["sequence_id"],

                "is_pano": record["is_pano"],

                "representative_image_id": (
                    record["representative_image_id"]
                )

            }

        }

        if record["is_pano"]:
            panoramic_routes.append(feature)
        else:
            regular_routes.append(feature)

    if regular_routes:

        folium.GeoJson(

            {
                "type": "FeatureCollection",
                "features": regular_routes
            },

            name="Street recording routes",

            style_function=lambda feature: {

                "color": "#00A86B",

                "weight": 3,

                "opacity": 0.75

            },

            tooltip=folium.GeoJsonTooltip(
                fields=["sequence_id"],
                aliases=["Sequence:"]
            )

        ).add_to(map_object)

    if panoramic_routes:

        folium.GeoJson(

            {
                "type": "FeatureCollection",
                "features": panoramic_routes
            },

            name="Panoramic routes",

            style_function=lambda feature: {

                "color": "#E53935",

                "weight": 5,

                "opacity": 0.9

            },

            tooltip=folium.GeoJsonTooltip(
                fields=["sequence_id"],
                aliases=["Panorama sequence:"]
            )

        ).add_to(map_object)

    # Fit map to city geometry.

    min_x, min_y, max_x, max_y = boundary.bounds

    map_object.fit_bounds([

        [min_y, min_x],

        [max_y, max_x]

    ])

    folium.LayerControl(
        collapsed=False
    ).add_to(map_object)

    output_path = COVERAGE_DIR / (
        f"coverage_{city_name.lower()}_{suffix}.html"
    )

    map_object.save(
        str(output_path)
    )

    print(
        f"[OK] Map saved: {output_path}"
    )


# ==================================================
# ANALYZE ONE CITY
# ==================================================

def analyze_city(
    adapter,
    city_name,
    max_tiles=None,
    resume=False
):

    print("\n" + "=" * 65)
    print(f"CITY: {city_name.upper()}")
    print("=" * 65)

    boundary, boundary_geojson = load_city_boundary(
        city_name
    )

    all_tiles = generate_city_tiles(
        boundary
    )

    selected_tiles = select_sample_tiles(
        all_tiles,
        max_tiles,
        boundary
    )

    print(
        f"Total boundary tiles: {len(all_tiles)}"
    )

    print(
        f"Selected tiles: {len(selected_tiles)}"
    )


    suffix = (
        "v3_full"
        if max_tiles is None
        else "v3_sample"
    )

    if resume:

        (
            image_storage,
            sequence_storage,
            tile_statistics
        ) = load_checkpoint(
            city_name,
            suffix
        )

    else:

        image_storage = {}
        sequence_storage = {}
        tile_statistics = []

    # Tiles are complete only when BOTH layers
    # have returned an actual GeoJSON result.

    completed_tile_keys = {

        (
            item["tile_z"],
            item["tile_x"],
            item["tile_y"]
        )

        for item in tile_statistics

        if (
            item["image_status"] in ("success", "empty")
            and
            item["sequence_status"] in ("success", "empty")
        )

    }


    # Layer counters.
    image_no_data = 0
    image_errors = 0

    sequence_no_data = 0
    sequence_errors = 0

    # ==================================================
    # TILE LOOP
    # ==================================================

    for index, tile in enumerate(
        selected_tiles,
        start=1
    ):
        tile_key = (
            tile.z,
            tile.x,
            tile.y
        )

        if tile_key in completed_tile_keys:

            print(
                f"[SKIP] Tile already completed: "
                f"{tile.z}/{tile.x}/{tile.y}"
            )

            continue

        # Remove an earlier incomplete record.
        tile_statistics = [

            item for item in tile_statistics

            if (
                item["tile_z"],
                item["tile_x"],
                item["tile_y"]
            ) != tile_key

        ]

        bounds = mercantile.bounds(tile)

        latitude = (
            bounds.south + bounds.north
        ) / 2

        longitude = (
            bounds.west + bounds.east
        ) / 2

        print(
            f"\n[{index}/{len(selected_tiles)}] "
            f"X={tile.x}, Y={tile.y}, Z={tile.z}"
        )

        # Per-layer status.
        image_status = "not_requested"
        sequence_status = "not_requested"

        image_raw_count = 0
        images_inside = 0
        new_images = 0
        duplicate_images = 0
        pano_images = 0

        sequence_raw_count = 0
        sequences_inside = 0
        new_sequences = 0
        duplicate_sequences = 0
        pano_sequences = 0

        # ==================================================
        # IMAGE LAYER
        # ==================================================

        try:

            image_result = adapter.fetch_layer(

                layer="image",

                longitude=longitude,

                latitude=latitude,

                zoom=ZOOM_LEVEL

            )

            image_data = normalize_response(
                image_result
            )

            if image_data is None:

                image_status = "no_data_response"

                image_no_data += 1

                print(
                    "[IMAGE] No data response"
                )

            else:

                image_features = image_data.get(
                    "features", []
                )

                image_raw_count = len(
                    image_features
                )

                records = extract_images(

                    image_data,

                    city_name,

                    boundary,

                    tile

                )

                images_inside = len(records)

                for record in records:

                    image_id = record["image_id"]

                    if image_id in image_storage:

                        duplicate_images += 1

                    else:

                        image_storage[image_id] = record

                        new_images += 1

                    if record["is_pano"]:
                        pano_images += 1

                image_status = (
                    "success"
                    if images_inside
                    else "empty"
                )

                print(
                    f"[IMAGE] Raw: {image_raw_count}, "
                    f"inside city: {images_inside}, "
                    f"new: {new_images}, "
                    f"panoramas: {pano_images}"
                )

        except Exception as error:

            image_status = "error"

            image_errors += 1

            print(
                f"[IMAGE ERROR] {type(error).__name__}"
            )

            print(
                redact_traceback(error)
            )

        time.sleep(REQUEST_DELAY)

        # ==================================================
        # SEQUENCE LAYER
        # ==================================================

        try:

            sequence_result = adapter.fetch_layer(

                layer="sequence",

                longitude=longitude,

                latitude=latitude,

                zoom=ZOOM_LEVEL

            )

            sequence_data = normalize_response(
                sequence_result
            )

            if sequence_data is None:

                sequence_status = "no_data_response"

                sequence_no_data += 1

                print(
                    "[SEQUENCE] No data response"
                )

            else:

                sequence_features = sequence_data.get(
                    "features", []
                )

                sequence_raw_count = len(
                    sequence_features
                )

                records = extract_sequences(

                    sequence_data,

                    city_name,

                    boundary

                )

                sequences_inside = len(records)

                for record in records:

                    sequence_id = record["sequence_id"]

                    if sequence_id not in sequence_storage:

                        sequence_storage[sequence_id] = {

                            "sequence_id": sequence_id,

                            "city": city_name,

                            "representative_image_id": (
                                record["representative_image_id"]
                            ),

                            "captured_at_ms": (
                                record["captured_at_ms"]
                            ),

                            "captured_at_utc": (
                                record["captured_at_utc"]
                            ),

                            "is_pano": record["is_pano"],

                            "geometry_parts": []

                        }

                        new_sequences += 1

                    else:

                        duplicate_sequences += 1

                    # Accumulate route fragments.
                    sequence_storage[
                        sequence_id
                    ]["geometry_parts"].extend(
                        record["geometry_parts"]
                    )

                    if record["is_pano"]:
                        pano_sequences += 1

                sequence_status = (
                    "success"
                    if sequences_inside
                    else "empty"
                )

                print(
                    f"[SEQUENCE] Raw: {sequence_raw_count}, "
                    f"inside city: {sequences_inside}, "
                    f"new: {new_sequences}, "
                    f"panoramic: {pano_sequences}"
                )

        except Exception as error:

            sequence_status = "error"

            sequence_errors += 1

            print(
                f"[SEQUENCE ERROR] {type(error).__name__}"
            )

            print(
                redact_traceback(error)
            )

        # ==================================================
        # TILE STATISTICS
        # Exactly one record per tile.
        # ==================================================

        tile_statistics.append({

            "city": city_name,

            "tile_z": tile.z,

            "tile_x": tile.x,

            "tile_y": tile.y,

            "image_status": image_status,

            "image_features_raw": image_raw_count,

            "images_inside_boundary": images_inside,

            "new_unique_images": new_images,

            "duplicate_images": duplicate_images,

            "panoramic_images": pano_images,

            "sequence_status": sequence_status,

            "sequence_features_raw": sequence_raw_count,

            "sequences_inside_boundary": sequences_inside,

            "new_unique_sequences": new_sequences,

            "duplicate_sequences": duplicate_sequences,

            "panoramic_sequences": pano_sequences

        })

        # Save after every tile.
        save_checkpoint(

            city_name,

            suffix,

            image_storage,

            sequence_storage,

            tile_statistics

        )

        time.sleep(REQUEST_DELAY)

    # ==================================================
    # FINALIZE DATA
    # ==================================================

    images = list(
        image_storage.values()
    )

    sequences = finalize_sequences(
        sequence_storage
    )

    panoramic_images = sum(
        1 for item in images
        if item["is_pano"]
    )

    flat_images = (
        len(images) - panoramic_images
    )

    panoramic_sequences = sum(
        1 for item in sequences
        if item["is_pano"]
    )

    # ==================================================
    # TILE STATISTICS
    # ==================================================

    queried_tiles = len(tile_statistics)

    image_success = sum(
        1 for item in tile_statistics
        if item["image_status"] == "success"
    )

    image_empty = sum(
        1 for item in tile_statistics
        if item["image_status"] == "empty"
    )

    image_completed = (
        image_success + image_empty
    )

    image_occupancy = (
        image_success / image_completed * 100
        if image_completed else 0
    )

    sequence_success = sum(
        1 for item in tile_statistics
        if item["sequence_status"] == "success"
    )

    sequence_empty = sum(
        1 for item in tile_statistics
        if item["sequence_status"] == "empty"
    )

    sequence_completed = (
        sequence_success + sequence_empty
    )

    sequence_occupancy = (
        sequence_success / sequence_completed * 100
        if sequence_completed else 0
    )

    image_no_data = sum(
        1 for item in tile_statistics
        if item["image_status"] == "no_data_response"
    )

    image_errors = sum(
        1 for item in tile_statistics
        if item["image_status"] == "error"
    )

    sequence_no_data = sum(
        1 for item in tile_statistics
        if item["sequence_status"] == "no_data_response"
    )

    sequence_errors = sum(
        1 for item in tile_statistics
        if item["sequence_status"] == "error"
    )

    # ==================================================
    # REPORT
    # ==================================================

    report = {

        "version": 3,

        "city": city_name,

        "zoom_level": ZOOM_LEVEL,

        "boundary_geometry": boundary.geom_type,

        "total_boundary_tiles": len(all_tiles),

        "queried_tiles": queried_tiles,

        "image_tiles_with_images": image_success,

        "image_empty_tiles": image_empty,

        "image_no_data_responses": image_no_data,

        "image_errors": image_errors,

        "image_completed_tiles": image_completed,

        "image_tile_occupancy_pct": round(
            image_occupancy,
            2
        ),

        "sequence_tiles_with_routes": sequence_success,

        "sequence_empty_tiles": sequence_empty,

        "sequence_no_data_responses": sequence_no_data,

        "sequence_errors": sequence_errors,

        "sequence_completed_tiles": sequence_completed,

        "sequence_tile_occupancy_pct": round(
            sequence_occupancy,
            2
        ),

        "unique_images": len(images),

        "flat_images": flat_images,

        "panoramic_images": panoramic_images,

        "unique_sequences": len(sequences),

        "panoramic_sequences": panoramic_sequences,

        "scan_mode": (
            "full"
            if max_tiles is None
            else "sample"
        )

    }

    print("\n" + "=" * 65)
    print("COVERAGE ANALYZER V3 REPORT")
    print("=" * 65)

    for key, value in report.items():
        print(f"{key}: {value}")

    # ==================================================
    # SAVE FILES
    # ==================================================

    suffix = (
        "v3_full"
        if max_tiles is None
        else "v3_sample"
    )

    reports_dir = COVERAGE_DIR / "reports"

    reports_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Images.
    save_csv(

        COVERAGE_DIR / (
            f"images_{city_name.lower()}_{suffix}.csv"
        ),

        images,

        IMAGE_FIELDS

    )

    save_image_geojson(

        COVERAGE_DIR / (
            f"images_{city_name.lower()}_{suffix}.geojson"
        ),

        images

    )

    # Sequences.
    save_sequence_geojson(

        COVERAGE_DIR / (
            f"sequences_{city_name.lower()}_{suffix}.geojson"
        ),

        sequences

    )

    sequence_csv_records = []

    for item in sequences:

        sequence_csv_records.append({

            "sequence_id": item["sequence_id"],

            "city": item["city"],

            "representative_image_id": (
                item["representative_image_id"]
            ),

            "captured_at_ms": item["captured_at_ms"],

            "captured_at_utc": item["captured_at_utc"],

            "is_pano": item["is_pano"],

            "geometry_type": item["geometry_type"],

            "geometry_parts": len(
                item["geometry_parts"]
            )

        })

    save_csv(

        COVERAGE_DIR / (
            f"sequences_{city_name.lower()}_{suffix}.csv"
        ),

        sequence_csv_records,

        SEQUENCE_FIELDS

    )

    # Tile statistics.
    save_csv(

        COVERAGE_DIR / (
            f"tile_stats_{city_name.lower()}_{suffix}.csv"
        ),

        tile_statistics,

        list(tile_statistics[0].keys())
        if tile_statistics
        else []

    )

    report_path = reports_dir / (
        f"{city_name.lower()}_{suffix}.json"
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

    # Map.
    create_coverage_map(

        city_name,

        boundary,

        boundary_geojson,

        images,

        sequences,

        suffix

    )

    print("\n[SUCCESS] V3 city analysis completed.")

    return report


# ==================================================
# MAIN
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description="Mapillary Coverage Analyzer v3"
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

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume a previous interrupted scan"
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

    # Boundary validation and request estimate.

    planned_counts = {}

    for city in cities:

        boundary, _ = load_city_boundary(city)

        tiles = generate_city_tiles(
            boundary
        )

        planned_counts[city] = len(tiles)

    print("\n" + "=" * 65)
    print("MAPILLARY COVERAGE ANALYZER V3")
    print("=" * 65)

    total_planned = 0

    for city, count in planned_counts.items():

        selected = (
            count
            if args.full
            else min(count, args.max_tiles)
        )

        total_planned += selected

        print(
            f"{city}: {selected}/{count} tiles"
        )

    print(
        f"\nMaximum planned layer requests: "
        f"{total_planned * 2}"
    )

    # Full scan protection.

    if args.full:

        print(
            "\nWARNING: You are about to scan all tiles."
        )

        confirmation = input(
            "Type YES to continue: "
        )

        if confirmation != "YES":

            print("Cancelled.")
            return

    # Initialize authentication.
    initialize_client()

    adapter = VectorTilesAdapter()

    reports = []

    max_tiles = (
        None
        if args.full
        else args.max_tiles
    )

    for city in cities:

        report = analyze_city(

            adapter,

            city,

            max_tiles=max_tiles,

            resume=args.resume

        )

        reports.append(report)

    print("\n" + "=" * 65)
    print("V3 ANALYSIS FINISHED")
    print("=" * 65)

    for report in reports:

        print(

            f"{report['city']}: "

            f"{report['unique_images']} images, "

            f"{report['unique_sequences']} sequences, "

            f"{report['panoramic_images']} panoramic images"

        )


if __name__ == "__main__":
    main()
