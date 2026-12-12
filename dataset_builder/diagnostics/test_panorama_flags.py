
from collections import Counter

import mercantile

from mapillary.models.api.vector_tiles import (
    VectorTilesAdapter
)

from dataset_builder.mapillary_client import (
    initialize_client
)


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

    return result


def is_pano(value):

    if isinstance(value, bool):
        return value

    if isinstance(value, str):
        return value.lower() in ("true", "1", "yes")

    if isinstance(value, (int, float)):
        return value == 1

    return False


def main():

    print("=" * 60)
    print("MAPILLARY PANORAMA FLAGS TEST")
    print("=" * 60)

    initialize_client()

    adapter = VectorTilesAdapter()

    for city, tile_data in TEST_TILES.items():

        print("\n" + "=" * 60)
        print(f"CITY: {city.upper()}")
        print("=" * 60)

        tile = mercantile.Tile(
            x=tile_data["x"],
            y=tile_data["y"],
            z=tile_data["z"]
        )

        bounds = mercantile.bounds(tile)

        latitude = (
            bounds.south + bounds.north
        ) / 2

        longitude = (
            bounds.west + bounds.east
        ) / 2

        # Fetch image layer.
        image_result = adapter.fetch_layer(
            layer="image",
            longitude=longitude,
            latitude=latitude,
            zoom=14
        )

        image_data = normalize_response(
            image_result
        )

        # Fetch sequence layer.
        sequence_result = adapter.fetch_layer(
            layer="sequence",
            longitude=longitude,
            latitude=latitude,
            zoom=14
        )

        sequence_data = normalize_response(
            sequence_result
        )

        image_features = (
            image_data.get("features", [])
            if image_data else []
        )

        sequence_features = (
            sequence_data.get("features", [])
            if sequence_data else []
        )

        # Image panorama statistics.
        image_flags = Counter()

        pano_image_sequences = set()

        for feature in image_features:

            props = feature.get("properties", {})

            value = props.get(
                "is_pano",
                "<MISSING>"
            )

            image_flags[str(value)] += 1

            if is_pano(value):

                sequence_id = props.get(
                    "sequence_id"
                )

                if sequence_id:
                    pano_image_sequences.add(
                        sequence_id
                    )

        # Sequence panorama statistics.
        sequence_flags = Counter()

        pano_sequence_ids = set()

        for feature in sequence_features:

            props = feature.get("properties", {})

            value = props.get(
                "is_pano",
                "<MISSING>"
            )

            sequence_flags[str(value)] += 1

            if is_pano(value):

                sequence_id = props.get("id")

                if sequence_id:
                    pano_sequence_ids.add(
                        sequence_id
                    )

        print("\nIMAGE LAYER")
        print("-" * 40)

        print(
            "Total image features:",
            len(image_features)
        )

        print(
            "is_pano distribution:",
            dict(image_flags)
        )

        print(
            "Panoramic image sequence IDs:",
            len(pano_image_sequences)
        )

        print("\nSEQUENCE LAYER")
        print("-" * 40)

        print(
            "Total sequences:",
            len(sequence_features)
        )

        print(
            "is_pano distribution:",
            dict(sequence_flags)
        )

        print(
            "Panoramic sequence IDs:",
            len(pano_sequence_ids)
        )

        # Compare both layers.
        print("\nCROSS-CHECK")
        print("-" * 40)

        common = (
            pano_image_sequences
            & pano_sequence_ids
        )

        print(
            "Pano sequence IDs present in both layers:",
            len(common)
        )

        if common:

            print("Matching IDs:")

            for sequence_id in list(common)[:5]:
                print(sequence_id)

    print("\n" + "=" * 60)
    print("PANORAMA TEST COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
