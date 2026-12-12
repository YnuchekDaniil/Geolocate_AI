
import json

import mercantile

from shapely.geometry import shape, Point
from shapely.ops import unary_union

from mapillary.models.api.vector_tiles import (
    VectorTilesAdapter
)

from dataset_builder.mapillary_client import (
    initialize_client
)

from dataset_builder.config import (
    BOUNDARIES_DIR
)


def is_pano(value):

    return str(value).lower() in (
        "true",
        "1",
        "yes"
    )


def main():

    print("=" * 60)
    print("PANORAMA CITY BOUNDARY CHECK")
    print("=" * 60)

    initialize_client()

    # Load Grodno polygon.
    boundary_file = (
        BOUNDARIES_DIR / "grodno.geojson"
    )

    with open(
        boundary_file,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    boundary = unary_union([
        shape(feature["geometry"])
        for feature in data["features"]
    ])

    # Same tile used in previous tests.
    tile = mercantile.Tile(
        x=9277,
        y=5285,
        z=14
    )

    bounds = mercantile.bounds(tile)

    latitude = (
        bounds.south + bounds.north
    ) / 2

    longitude = (
        bounds.west + bounds.east
    ) / 2

    adapter = VectorTilesAdapter()

    # ======================================
    # IMAGE LAYER
    # ======================================

    image_data = adapter.fetch_layer(
        layer="image",
        longitude=longitude,
        latitude=latitude,
        zoom=14
    )

    features = (
        image_data.get("features", [])
        if image_data else []
    )

    pano_inside = []
    pano_outside = []

    for feature in features:

        properties = feature.get(
            "properties", {}
        )

        if not is_pano(
            properties.get("is_pano")
        ):
            continue

        coordinates = feature.get(
            "geometry", {}
        ).get("coordinates", [])

        if len(coordinates) < 2:
            continue

        point = Point(
            coordinates[0],
            coordinates[1]
        )

        record = {
            "image_id": properties.get("id"),
            "sequence_id": properties.get("sequence_id"),
            "longitude": coordinates[0],
            "latitude": coordinates[1]
        }

        if boundary.covers(point):
            pano_inside.append(record)
        else:
            pano_outside.append(record)

    print("\nIMAGE LAYER")
    print("-" * 40)

    print("Total images:", len(features))
    print("Panoramas inside boundary:", len(pano_inside))
    print("Panoramas outside boundary:", len(pano_outside))

    print("\nFirst 5 panoramas inside:")

    for item in pano_inside[:5]:
        print(item)

    print("\nFirst 5 panoramas outside:")

    for item in pano_outside[:5]:
        print(item)

    # ======================================
    # SEQUENCE LAYER
    # ======================================

    sequence_data = adapter.fetch_layer(
        layer="sequence",
        longitude=longitude,
        latitude=latitude,
        zoom=14
    )

    sequence_features = (
        sequence_data.get("features", [])
        if sequence_data else []
    )

    pano_sequences = []

    for feature in sequence_features:

        properties = feature.get(
            "properties", {}
        )

        if not is_pano(
            properties.get("is_pano")
        ):
            continue

        geometry_data = feature.get("geometry")

        if not geometry_data:
            continue

        sequence_geometry = shape(
            geometry_data
        )

        pano_sequences.append({

            "sequence_id": properties.get("id"),

            "intersects_city": (
                sequence_geometry.intersects(boundary)
            ),

            "geometry_type": (
                sequence_geometry.geom_type
            )

        })

    print("\nSEQUENCE LAYER")
    print("-" * 40)

    print(
        "Panoramic sequences:",
        len(pano_sequences)
    )

    for item in pano_sequences:
        print(item)

    print("\nCHECK COMPLETED")


if __name__ == "__main__":
    main()
