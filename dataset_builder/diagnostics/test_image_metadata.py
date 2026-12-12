
import csv
import json
import time
import re

from mapillary.models.api.entities import EntityAdapter

from dataset_builder.config import COVERAGE_DIR
from dataset_builder.mapillary_client import initialize_client


# ==========================================
# CONFIGURATION
# ==========================================

FIELDS = [
    "id",
    "sequence",
    "captured_at",
    "compass_angle",
    "computed_compass_angle",
    "computed_geometry",
    "geometry",
    "creator",
    "camera_type",
    "make",
    "model",
    "width",
    "height",
    "thumb_1024_url",
    "thumb_2048_url",
    "thumb_original_url",
    "exif_orientation",
    "computed_rotation",
    "altitude",
    "computed_altitude",
    "quality_score"
]

CITIES = ["Minsk", "Grodno"]

FLAT_LIMIT = 2
PANO_LIMIT = 2

REQUEST_DELAY = 0.5


# ==========================================
# HELPERS
# ==========================================

def parse_bool(value):

    return str(value).lower() in (
        "true",
        "1",
        "yes"
    )


def safe_error(error):

    message = str(error)

    message = re.sub(
        r"(?i)(access_token=)[^&\s]+",
        r"\1<REDACTED>",
        message
    )

    message = re.sub(
        r"MLY\|[^&\s'\"<>]+",
        "MLY|<REDACTED>",
        message
    )

    return message[:500]


# ==========================================
# SELECT SAMPLE IMAGES
# ==========================================

def select_probe_images(city):

    directory = COVERAGE_DIR / "pilot_dataset"

    main_path = directory / (
        f"images_{city.lower()}_pilot.csv"
    )

    pano_path = directory / (
        f"images_{city.lower()}_panorama_supplement.csv"
    )

    selected = []
    used_ids = set()

    # Ordinary images.
    with open(
        main_path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        for row in csv.DictReader(file):

            if parse_bool(row.get("is_pano")):
                continue

            image_id = row.get("image_id")

            if not image_id or image_id in used_ids:
                continue

            selected.append({

                "image_id": image_id,

                "city": city,

                "sample_type": "flat"

            })

            used_ids.add(image_id)

            if sum(
                1 for item in selected
                if item["sample_type"] == "flat"
            ) >= FLAT_LIMIT:

                break

    # Panoramic images.
    if pano_path.exists():

        with open(
            pano_path,
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            for row in csv.DictReader(file):

                image_id = row.get("image_id")

                if not image_id or image_id in used_ids:
                    continue

                selected.append({

                    "image_id": image_id,

                    "city": city,

                    "sample_type": "panorama"

                })

                used_ids.add(image_id)

                pano_count = sum(

                    1 for item in selected

                    if item["sample_type"] == "panorama"

                )

                if pano_count >= PANO_LIMIT:
                    break

    return selected


# ==========================================
# FETCH IMAGE METADATA
# ==========================================

def get_image_metadata(adapter, image_id):

    # EntityAdapter returns the image entity
    # directly as a Python dictionary.

    metadata = adapter.fetch_image(

        image_id=int(image_id),

        fields=FIELDS

    )

    if not isinstance(metadata, dict):

        raise TypeError(
            "Expected dictionary from EntityAdapter, "
            f"got {type(metadata)}"
        )

    if "error" in metadata:

        raise RuntimeError(
            f"Mapillary API error: {metadata['error']}"
        )

    return metadata


# ==========================================
# PRINT METADATA
# ==========================================

def print_metadata(metadata, requested_id):

    print("\nReturned fields:")
    print(list(metadata.keys()))

    print("\nIMAGE INFORMATION")
    print("-" * 45)

    print(
        "Image ID:",
        metadata.get("id")
    )

    print(
        "Requested ID:",
        requested_id
    )

    print(
        "ID matches:",
        str(metadata.get("id")) == str(requested_id)
    )

    print(
        "Sequence ID:",
        metadata.get("sequence")
    )

    print(
        "Creator:",
        metadata.get("creator")
    )

    print(
        "Camera type:",
        metadata.get("camera_type")
    )

    print(
        "Camera make:",
        metadata.get("make")
    )

    print(
        "Camera model:",
        metadata.get("model")
    )

    print(
        "Resolution:",
        metadata.get("width"),
        "x",
        metadata.get("height")
    )

    print(
        "Thumbnail 1024 available:",
        bool(metadata.get("thumb_1024_url"))
    )

    print(
        "Thumbnail 2048 available:",
        bool(metadata.get("thumb_2048_url"))
    )

    print(
        "Thumbnail original available:",
        bool(metadata.get("thumb_original_url"))
    )

    print(
        "Computed geometry available:",
        bool(metadata.get("computed_geometry"))
    )

    print(
        "Compass angle:",
        metadata.get("compass_angle")
    )

    print(
        "Computed compass angle:",
        metadata.get("computed_compass_angle")
    )

    print(
        "Quality score:",
        metadata.get("quality_score")
    )


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 65)
    print("GELOCATE AI - IMAGE METADATA PROBE")
    print("=" * 65)

    # Initialize authentication.
    initialize_client()

    # Create adapter after authentication.
    adapter = EntityAdapter()

    all_results = []

    successful = 0
    failed = 0

    for city in CITIES:

        print("\n" + "=" * 65)
        print(f"CITY: {city.upper()}")
        print("=" * 65)

        selected = select_probe_images(city)

        print(
            f"Selected images for testing: {len(selected)}"
        )

        for index, item in enumerate(
            selected,
            start=1
        ):

            image_id = item["image_id"]

            print(
                f"\n[{index}/{len(selected)}] "
                f"Image ID: {image_id}"
            )

            print(
                "Sample type:",
                item["sample_type"]
            )

            try:

                metadata = get_image_metadata(
                    adapter,
                    image_id
                )

                print_metadata(
                    metadata,
                    image_id
                )

                all_results.append({

                    **item,

                    "metadata": metadata

                })

                successful += 1

                print("\n[OK] Metadata retrieved.")

            except Exception as error:

                failed += 1

                print(
                    "\n[ERROR]",
                    type(error).__name__
                )

                print(
                    safe_error(error)
                )

            time.sleep(REQUEST_DELAY)

    # ======================================
    # SAVE RESULTS
    # ======================================

    output_dir = COVERAGE_DIR / "metadata_probe"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = output_dir / (
        "image_metadata_probe.json"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_results,
            file,
            ensure_ascii=False,
            indent=2
        )

    # ======================================
    # FINAL REPORT
    # ======================================

    print("\n" + "=" * 65)
    print("METADATA PROBE COMPLETED")
    print("=" * 65)

    print("Successful requests:", successful)
    print("Failed requests:", failed)

    print(
        "Saved to:",
        output_file
    )


if __name__ == "__main__":
    main()
