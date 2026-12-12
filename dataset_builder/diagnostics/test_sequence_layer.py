
import json
import time
from collections import Counter

import mercantile

from mapillary.models.api.vector_tiles import (
    VectorTilesAdapter
)

from dataset_builder.mapillary_client import (
    initialize_client
)

from dataset_builder.config import (
    COVERAGE_DIR
)


# Tiles that successfully returned images
# during Coverage Analyzer v2.

TEST_TILES = {
    "Minsk": {
        "x": 9447,
        "y": 5269,
        "z": 14
    },

    "Grodno": {
        "x": 9277,
        "y": 5285,
        "z": 14
    }
}


def normalize_response(result):

    if result is None:
        return None

    if hasattr(result, "to_dict"):
        return result.to_dict()

    if isinstance(result, dict):
        return result

    raise TypeError(
        f"Unexpected response type: {type(result)}"
    )


def main():

    print("=" * 60)
    print("MAPILLARY SEQUENCE LAYER TEST")
    print("=" * 60)

    # Initialize Mapillary authentication.
    initialize_client()

    # Create vector tiles adapter.
    adapter = VectorTilesAdapter()

    for city_name, tile_data in TEST_TILES.items():

        print("\n" + "=" * 60)
        print(f"CITY: {city_name.upper()}")
        print("=" * 60)

        tile = mercantile.Tile(
            x=tile_data["x"],
            y=tile_data["y"],
            z=tile_data["z"]
        )

        # Get tile center.
        bounds = mercantile.bounds(tile)

        longitude = (
            bounds.west + bounds.east
        ) / 2

        latitude = (
            bounds.south + bounds.north
        ) / 2

        print(f"Tile: {tile}")
        print(f"Latitude: {latitude}")
        print(f"Longitude: {longitude}")

        try:

            # Fetch the sequence layer.
            result = adapter.fetch_layer(

                layer="sequence",

                longitude=longitude,

                latitude=latitude,

                zoom=14

            )

            data = normalize_response(result)

            if data is None:

                print("[INFO] No sequence data returned")
                continue

            features = data.get(
                "features", []
            )

            print(
                f"\nSequences found: {len(features)}"
            )

            geometry_types = Counter()

            for feature in features:

                geometry = feature.get(
                    "geometry", {}
                )

                properties = feature.get(
                    "properties", {}
                )

                geometry_types[
                    geometry.get("type", "Unknown")
                ] += 1

            print(
                "\nGeometry types:",
                dict(geometry_types)
            )

            # Print first three sequences.
            for index, feature in enumerate(
                features[:3],
                start=1
            ):

                properties = feature.get(
                    "properties", {}
                )

                print(f"\nSEQUENCE #{index}")

                print(
                    "Sequence ID:",
                    properties.get("id")
                )

                print(
                    "Representative image ID:",
                    properties.get("image_id")
                )

                print(
                    "Captured at:",
                    properties.get("captured_at")
                )

                print(
                    "Panorama:",
                    properties.get("is_pano")
                )

                print(
                    "Geometry:",
                    feature.get("geometry", {}).get("type")
                )

            # Save the full response.
            output_file = COVERAGE_DIR / (
                f"sequences_{city_name.lower()}_test.geojson"
            )

            with open(
                output_file,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    data,
                    file,
                    ensure_ascii=False,
                    indent=2
                )

            print(
                f"\n[SUCCESS] Saved: {output_file}"
            )

        except Exception as error:

            # Avoid printing request URLs or credentials.
            print(
                f"[ERROR] {type(error).__name__}: "
                f"{error.__class__.__name__}"
            )

        time.sleep(1)

    print("\n" + "=" * 60)
    print("SEQUENCE TEST FINISHED")
    print("=" * 60)


if __name__ == "__main__":
    main()
