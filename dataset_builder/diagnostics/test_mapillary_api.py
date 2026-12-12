
import json

from dataset_builder.mapillary_client import initialize_client
from dataset_builder.config import COVERAGE_DIR


def main():

    print("=" * 55)
    print("MAPILLARY API CONNECTION TEST")
    print("=" * 55, flush=True)

    # 1. Initialize API
    client = initialize_client()

    # 2. Minsk coordinates
    latitude = 53.9006
    longitude = 27.5590

    print("\nSearching images near Minsk...")
    print(f"Latitude: {latitude}")
    print(f"Longitude: {longitude}")

    # 3. Request images
    result = client.get_image_close_to(
        latitude=latitude,
        longitude=longitude,
        radius=100,
        zoom=14,
        image_type="all"
    )

    # 4. Convert GeoJSON object to Python dictionary
    if hasattr(result, "to_dict"):
        result_data = result.to_dict()

    elif isinstance(result, dict):
        result_data = result

    else:
        raise TypeError(
            f"Unexpected API response type: {type(result)}"
        )

    # 5. Extract features
    features = result_data.get("features", [])

    print("\nAPI RESPONSE")
    print("-" * 55)
    print(f"Images found: {len(features)}")

    # 6. Display first 5 images
    for index, feature in enumerate(features[:5], start=1):

        properties = feature.get("properties", {})
        geometry = feature.get("geometry", {})

        coordinates = geometry.get("coordinates", [])

        print(f"\nIMAGE #{index}")

        print(
            "Image ID:",
            properties.get("id", feature.get("id"))
        )

        print(
            "Sequence ID:",
            properties.get("sequence_id")
        )

        print(
            "Coordinates:",
            coordinates
        )

        print(
            "Is panorama:",
            properties.get("is_pano")
        )

        print(
            "Captured at:",
            properties.get("captured_at")
        )

    # 7. Save GeoJSON
    output_file = COVERAGE_DIR / "minsk_sample.geojson"

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result_data,
            file,
            ensure_ascii=False,
            indent=2
        )

    # 8. Final report
    print("\n" + "=" * 55)
    print("[SUCCESS] API request completed!")
    print(f"Total images: {len(features)}")
    print(f"Saved to: {output_file}")
    print("=" * 55)


if __name__ == "__main__":
    main()
