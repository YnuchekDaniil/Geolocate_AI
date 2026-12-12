
import argparse
import io
import json
import logging
import time
from datetime import datetime, timezone
from urllib.parse import urlsplit

import mapillary as mly
import pandas as pd
import requests
from PIL import Image
from mapillary.models.api.entities import EntityAdapter

from dataset_builder.config import MAPILLARY_ACCESS_TOKEN


# ---------------------------------------------------------
# PATHS AND SETTINGS
# ---------------------------------------------------------

from dataset_builder._paths import PROJECT_ROOT

PILOT_DIR = (
    PROJECT_ROOT
    / "data"
    / "coverage"
    / "pilot_dataset"
)

DATASET_DIR = PROJECT_ROOT / "data" / "dataset"

METADATA_DIR = DATASET_DIR / "metadata"

IMAGES_MANIFEST = METADATA_DIR / "images.csv"
DOWNLOAD_REPORT = METADATA_DIR / "download_report.csv"

SOURCE_FILES = [
    "images_minsk_pilot.csv",
    "images_grodno_pilot.csv",
    "images_minsk_panorama_supplement.csv",
    "images_grodno_panorama_supplement.csv",
]

API_FIELDS = [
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
    "quality_score",
]

REQUEST_TIMEOUT = 45
MAX_RETRIES = 3
CHECKPOINT_EVERY = 10


# ---------------------------------------------------------
# DATASET LOADING
# ---------------------------------------------------------

def load_pilot_dataset():
    frames = []

    for filename in SOURCE_FILES:
        path = PILOT_DIR / filename

        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_csv(
            path,
            dtype={
                "image_id": "string",
                "sequence_id": "string",
            },
        )

        df["source_file"] = filename

        df["is_pano"] = (
            df["is_pano"]
            .astype("string")
            .str.lower()
            .map({
                "true": True,
                "false": False,
            })
        )

        if df["is_pano"].isna().any():
            raise ValueError(
                f"Invalid is_pano values in {filename}"
            )

        frames.append(df)

    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    if combined["image_id"].duplicated().any():
        raise ValueError(
            "Duplicate image IDs detected. "
            "Download cancelled."
        )

    print("Loaded pilot records:", len(combined))
    print("Unique image IDs:", combined["image_id"].nunique())

    return combined


def select_balanced_batch(df, limit):
    """
    Select a balanced test batch across:
    Minsk flat, Minsk panorama,
    Grodno flat, Grodno panorama.
    """

    groups = [
        group.to_dict("records")
        for _, group in df.groupby(
            ["city", "is_pano"],
            sort=True,
        )
    ]

    selected = []
    position = 0

    while len(selected) < min(limit, len(df)):
        added = False

        for group in groups:
            if position < len(group):
                selected.append(group[position])
                added = True

                if len(selected) >= limit:
                    break

        if not added:
            break

        position += 1

    return pd.DataFrame(selected)


# ---------------------------------------------------------
# METADATA API
# ---------------------------------------------------------


def extract_metadata(payload):
    """
    Normalize the response returned by EntityAdapter.fetch_image().
    Supports a direct image object and GeoJSON responses.
    """

    if isinstance(payload, str):
        payload = json.loads(payload)

    if not isinstance(payload, dict):
        raise ValueError(
            f"Unexpected response type: {type(payload).__name__}"
        )

    response_type = payload.get("type")

    # GeoJSON FeatureCollection
    if response_type == "FeatureCollection":
        features = payload.get("features", [])

        if not features:
            raise ValueError("Empty FeatureCollection")

        feature = features[0]
        metadata = dict(feature.get("properties") or {})
        metadata.setdefault("id", feature.get("id"))

        if "geometry" not in metadata:
            metadata["geometry"] = feature.get("geometry")

        return metadata

    # GeoJSON Feature
    if response_type == "Feature":
        metadata = dict(payload.get("properties") or {})
        metadata.setdefault("id", payload.get("id"))
        metadata.setdefault("geometry", payload.get("geometry"))

        return metadata

    # Direct image entity returned by EntityAdapter
    if payload.get("id") is not None:
        return payload

    # Possible wrapped response
    data = payload.get("data")

    if isinstance(data, list) and data:
        if isinstance(data[0], dict):
            return data[0]

    raise ValueError(
        f"Unsupported API response. "
        f"Response keys: {list(payload.keys())}"
    )



def fetch_metadata(adapter, image_id):
    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = adapter.fetch_image(
                image_id=int(image_id),
                fields=API_FIELDS,
            )

            metadata = extract_metadata(response)

            returned_id = metadata.get("id")

            if returned_id is not None:
                if str(returned_id) != str(image_id):
                    raise ValueError(
                        f"API returned wrong ID: {returned_id}"
                    )

            return metadata


        except ValueError:

            # Parsing/validation errors are not fixed by retrying.

            raise


        except Exception as exc:

            last_error = exc

            print(

                f"Metadata attempt {attempt}/{MAX_RETRIES} "

                f"failed: {type(exc).__name__}"

            )

            if attempt < MAX_RETRIES:
                time.sleep(2 ** attempt)

            print(
                f"Metadata attempt {attempt}/{MAX_RETRIES} "
                f"failed: {type(exc).__name__}"
            )

            if attempt < MAX_RETRIES:
                time.sleep(2 ** attempt)

    raise last_error


# ---------------------------------------------------------
# IMAGE DOWNLOAD
# ---------------------------------------------------------

def normalize_image_url(url):
    if not url:
        raise ValueError("No thumbnail URL in metadata")

    # Handle escaped slashes in API responses.
    url = str(url).strip().replace("\\/", "/")

    parsed = urlsplit(url)

    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError("Invalid image URL")

    return url


def validate_existing_image(path):
    if not path.exists():
        return False

    try:
        with Image.open(path) as image:
            image.verify()

        return True

    except Exception:
        return False


def download_image(session, url, target_path):
    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = session.get(
                url,
                timeout=REQUEST_TIMEOUT,
                allow_redirects=True,
            )

            if response.status_code in (
                429, 500, 502, 503, 504
            ):
                raise requests.HTTPError(
                    f"Temporary HTTP status: "
                    f"{response.status_code}"
                )

            response.raise_for_status()

            content_type = response.headers.get(
                "Content-Type",
                "",
            )

            if not content_type.startswith("image/"):
                raise ValueError(
                    f"Unexpected content type: {content_type}"
                )

            image_bytes = response.content

            # Validate the downloaded image in memory.
            with Image.open(io.BytesIO(image_bytes)) as image:
                image_format = image.format
                image.verify()

            with Image.open(io.BytesIO(image_bytes)) as image:
                width, height = image.size

            if not image_format or width <= 0 or height <= 0:
                raise ValueError("Invalid image data")

            # Save atomically to avoid incomplete files.
            target_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            temp_path = target_path.with_suffix(
                target_path.suffix + ".part"
            )

            temp_path.write_bytes(image_bytes)

            # Validate the saved copy as well.
            with Image.open(temp_path) as image:
                image.verify()

            temp_path.replace(target_path)

            return {
                "file_format": image_format,
                "width_downloaded": width,
                "height_downloaded": height,
                "file_size_bytes": len(image_bytes),
            }

        except Exception as exc:
            last_error = exc

            print(
                f"Download attempt {attempt}/{MAX_RETRIES} "
                f"failed: {type(exc).__name__}"
            )

            if attempt < MAX_RETRIES:
                time.sleep(2 ** attempt)

    raise last_error


# ---------------------------------------------------------
# MANIFEST
# ---------------------------------------------------------

def load_existing_manifest():
    if not IMAGES_MANIFEST.exists():
        return {}

    df = pd.read_csv(
        IMAGES_MANIFEST,
        dtype={"image_id": "string"},
    )

    return {
        str(row["image_id"]): row.to_dict()
        for _, row in df.iterrows()
    }


def save_manifest(records):
    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.DataFrame(list(records.values()))

    if not df.empty:
        df = df.sort_values(
            ["city", "is_pano", "image_id"],
        )

    df.to_csv(
        IMAGES_MANIFEST,
        index=False,
        encoding="utf-8-sig",
    )


def json_field(value):
    if value is None:
        return ""

    return json.dumps(
        value,
        ensure_ascii=False,
    )


def build_manifest_row(base, metadata, target_path, stats):
    creator = metadata.get("creator") or {}

    if isinstance(creator, dict):
        creator_id = creator.get("id", "")
        creator_username = creator.get("username", "")
    else:
        creator_id = ""
        creator_username = str(creator)

    return {
        **base,

        "api_sequence_id": metadata.get("sequence", ""),
        "api_captured_at_ms": metadata.get("captured_at", ""),

        "creator_id": creator_id,
        "creator_username": creator_username,

        "camera_type": metadata.get("camera_type", ""),
        "camera_make": metadata.get("make", ""),
        "camera_model": metadata.get("model", ""),

        "original_width": metadata.get("width", ""),
        "original_height": metadata.get("height", ""),

        "api_compass_angle": metadata.get("compass_angle", ""),
        "computed_compass_angle": metadata.get(
            "computed_compass_angle", ""
        ),

        "altitude": metadata.get("altitude", ""),
        "computed_altitude": metadata.get(
            "computed_altitude", ""
        ),

        "quality_score": metadata.get("quality_score", ""),
        "exif_orientation": metadata.get("exif_orientation", ""),
        "computed_rotation": metadata.get("computed_rotation", ""),

        "geometry_json": json_field(
            metadata.get("geometry")
        ),

        "computed_geometry_json": json_field(
            metadata.get("computed_geometry")
        ),

        "local_path": str(target_path.resolve()),

        **stats,

        "download_status": "downloaded",
        "error_message": "",
        "downloaded_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "source": "Mapillary",
    }


# ---------------------------------------------------------
# MAIN DOWNLOAD PROCESS
# ---------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--all",
        action="store_true",
        help="Process the entire pilot dataset",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Number of records for the test run",
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Delay between API requests in seconds",
    )

    args = parser.parse_args()

    print("=" * 65)
    print("GELOCATE AI — DATASET DOWNLOADER")
    print("=" * 65)

    if not MAPILLARY_ACCESS_TOKEN:
        raise RuntimeError(
            "MAPILLARY_ACCESS_TOKEN is missing from .env"
        )

    # Keep SDK informational logs from exposing request URLs.
    logging.getLogger("mapillary").setLevel(logging.WARNING)

    mly.interface.set_access_token(
        MAPILLARY_ACCESS_TOKEN
    )

    adapter = EntityAdapter()

    session = requests.Session()
    session.headers.update({
        "User-Agent": "GeolocateAI-DatasetBuilder/1.0"
    })

    df = load_pilot_dataset()

    if args.all:
        selected = df
        print("\nMode: FULL PILOT DATASET")
    else:
        selected = select_balanced_batch(
            df,
            max(1, args.limit),
        )
        print("\nMode: BALANCED TEST BATCH")

    print("Selected records:", len(selected))

    DATASET_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = load_existing_manifest()
    run_report = []

    processed = 0
    downloaded = 0
    skipped = 0
    failed = 0

    for _, row in selected.iterrows():
        base = row.to_dict()

        image_id = str(base["image_id"])
        city = str(base["city"]).strip().lower()

        image_type = (
            "panorama"
            if bool(base["is_pano"])
            else "flat"
        )

        target_path = (
            DATASET_DIR
            / city
            / image_type
            / f"{image_id}.jpg"
        )

        print("\n" + "-" * 65)
        print(
            f"{base['city']} / {image_type} / "
            f"Image ID: {image_id}"
        )

        # Resume: skip a previously downloaded and valid image.
        previous = records.get(image_id)

        if (
            previous
            and previous.get("download_status") == "downloaded"
            and validate_existing_image(target_path)
        ):
            print("[SKIP] Already downloaded and validated")

            skipped += 1
            run_report.append({
                "image_id": image_id,
                "city": base["city"],
                "image_type": image_type,
                "status": "skipped_existing",
                "error": "",
            })

            continue

        try:
            metadata = fetch_metadata(
                adapter,
                image_id,
            )

            image_url = (
                metadata.get("thumb_2048_url")
                or metadata.get("thumb_1024_url")
                or metadata.get("thumb_original_url")
            )

            image_url = normalize_image_url(image_url)

            print(
                "Image host:",
                urlsplit(image_url).netloc,
            )

            if validate_existing_image(target_path):
                print(
                    "[INFO] Valid image already exists "
                    "without a complete manifest entry"
                )

                stats = {
                    "file_format": "JPEG",
                    "width_downloaded": "",
                    "height_downloaded": "",
                    "file_size_bytes": target_path.stat().st_size,
                }

            else:
                stats = download_image(
                    session,
                    image_url,
                    target_path,
                )

            manifest_row = build_manifest_row(
                base,
                metadata,
                target_path,
                stats,
            )

            records[image_id] = manifest_row

            downloaded += 1

            print("[SUCCESS] Image ready")
            print("Saved:", target_path)

            run_report.append({
                "image_id": image_id,
                "city": base["city"],
                "image_type": image_type,
                "status": "downloaded",
                "error": "",
            })

        except Exception as exc:
            error_message = str(exc)

            # Never write an access token into the report.
            if MAPILLARY_ACCESS_TOKEN:
                error_message = error_message.replace(
                    MAPILLARY_ACCESS_TOKEN,
                    "[REDACTED]",
                )

            print(
                "[FAILED]",
                type(exc).__name__,
                error_message[:250],
            )

            records[image_id] = {
                **base,
                "local_path": str(target_path.resolve()),
                "download_status": "failed",
                "error_message": error_message[:500],
                "source": "Mapillary",
            }

            failed += 1

            run_report.append({
                "image_id": image_id,
                "city": base["city"],
                "image_type": image_type,
                "status": "failed",
                "error": error_message[:500],
            })

        processed += 1

        # Periodic checkpoint for safe resuming.
        if processed % CHECKPOINT_EVERY == 0:
            save_manifest(records)
            print("\n[CHECKPOINT] Manifest saved")

        if args.delay > 0:
            time.sleep(args.delay)

    save_manifest(records)

    report_df = pd.DataFrame(run_report)

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_df.to_csv(
        DOWNLOAD_REPORT,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 65)
    print("DOWNLOAD RUN COMPLETED")
    print("=" * 65)

    print("Processed:", processed)
    print("Downloaded:", downloaded)
    print("Skipped existing:", skipped)
    print("Failed:", failed)

    print("\nManifest:", IMAGES_MANIFEST)
    print("Report:", DOWNLOAD_REPORT)

    print("=" * 65)


if __name__ == "__main__":
    main()
