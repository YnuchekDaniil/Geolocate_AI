
import json
import requests
from urllib.parse import urlsplit
from io import BytesIO
from pathlib import Path
from PIL import Image

from dataset_builder.config import COVERAGE_DIR


# ==========================================
# CONFIGURATION
# ==========================================

METADATA_FILE = (
    COVERAGE_DIR
    / "metadata_probe"
    / "image_metadata_probe.json"
)

OUTPUT_DIR = (
    COVERAGE_DIR
    / "download_test"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

REQUEST_TIMEOUT = 60


# ==========================================
# SELECT TEST IMAGES
# ==========================================

def select_images(records):

    selected = []

    for city in ("Minsk", "Grodno"):

        for sample_type in ("flat", "panorama"):

            item = next(

                (
                    record
                    for record in records

                    if record.get("city") == city

                    and record.get("sample_type") == sample_type

                    and record.get("metadata", {}).get(
                        "thumb_2048_url"
                    )
                ),

                None

            )

            if item:
                selected.append(item)

    return selected


def normalize_image_url(url):

    if not url:
        raise ValueError("Image URL is empty")

    if not isinstance(url, str):
        raise TypeError("Image URL must be a string")

    # Remove surrounding whitespace.
    url = url.strip()

    # Replace escaped forward slashes.
    # Example: https:\/\/example.com\/image.jpg
    # becomes: https://example.com/image.jpg

    url = url.replace("\\/", "/")

    # Validate URL.
    parsed = urlsplit(url)

    if parsed.scheme != "https":
        raise ValueError(
            f"Unexpected URL scheme: {parsed.scheme}"
        )

    if not parsed.netloc:
        raise ValueError("Invalid image URL: hostname missing")

    return url

# ==========================================
# DOWNLOAD AND VALIDATE IMAGE
# ==========================================

def download_image(item):

    metadata = item["metadata"]

    image_id = str(metadata["id"])

    city = item["city"]

    sample_type = item["sample_type"]

    raw_url = metadata.get("thumb_2048_url")

    url = normalize_image_url(raw_url)

    print(
        "Image host:",
        urlsplit(url).netloc
    )

    if not url:

        raise ValueError(
            "thumb_2048_url is missing"
        )

    print("\n" + "-" * 55)

    print(
        f"Downloading {city} / {sample_type}"
    )

    print(f"Image ID: {image_id}")

    # Request image.
    response = requests.get(

        url,

        timeout=REQUEST_TIMEOUT,

        headers={
            "User-Agent": "GeolocateAI-Research/1.0"
        }

    )

    response.raise_for_status()

    content_type = response.headers.get(
        "Content-Type", ""
    )

    print(
        "HTTP status:",
        response.status_code
    )

    print(
        "Content type:",
        content_type
    )

    print(
        "Downloaded bytes:",
        len(response.content)
    )

    if not content_type.startswith("image/"):

        raise ValueError(
            f"Unexpected content type: {content_type}"
        )

    if not response.content:

        raise ValueError(
            "Downloaded file is empty"
        )

    # Validate that the file is a real image.
    image = Image.open(
        BytesIO(response.content)
    )

    image.verify()

    # Reopen after verify.
    image = Image.open(
        BytesIO(response.content)
    )

    width, height = image.size

    image_format = image.format or "JPEG"

    extensions = {

        "JPEG": ".jpg",

        "PNG": ".png",

        "WEBP": ".webp",

        "TIFF": ".tiff"

    }

    extension = extensions.get(
        image_format,
        ".img"
    )

    filename = (
        f"{city.lower()}_"
        f"{sample_type}_"
        f"{image_id}"
        f"{extension}"
    )

    output_path = OUTPUT_DIR / filename

    # Preserve the original downloaded bytes.
    output_path.write_bytes(
        response.content
    )

    print(
        "Image format:",
        image_format
    )

    print(
        "Actual dimensions:",
        f"{width} x {height}"
    )

    print(
        "[SUCCESS] Image downloaded and validated"
    )

    print(
        "Saved:",
        output_path
    )

    creator = metadata.get("creator") or {}

    return {

        "image_id": image_id,

        "city": city,

        "sample_type": sample_type,

        "filename": filename,

        "source": (
            "https://www.mapillary.com/app/"
            f"?pKey={image_id}"
        ),

        "creator_username": creator.get(
            "username"
        ),

        "creator_id": creator.get("id"),

        "camera_type": metadata.get(
            "camera_type"
        ),

        "camera_make": metadata.get(
            "make"
        ),

        "camera_model": metadata.get(
            "model"
        ),

        "width": width,

        "height": height,

        "quality_score": metadata.get(
            "quality_score"
        ),

        "downloaded_bytes": len(
            response.content
        )

    }


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 65)

    print(
        "GELOCATE AI - IMAGE DOWNLOAD TEST"
    )

    print("=" * 65)

    if not METADATA_FILE.exists():

        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_FILE}"
        )

    with open(
        METADATA_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        records = json.load(file)

    selected = select_images(records)

    print(
        f"\nSelected images: {len(selected)}"
    )

    manifest = []

    successful = 0
    failed = 0

    for item in selected:

        try:

            record = download_image(item)

            manifest.append(record)

            successful += 1

        except Exception as error:

            failed += 1

            print(
                "\n[ERROR]",
                type(error).__name__
            )

            print(
                str(error)[:300]
            )

    # Save attribution and download manifest.
    manifest_path = OUTPUT_DIR / (
        "download_manifest.json"
    )

    with open(
        manifest_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\n" + "=" * 65)

    print("DOWNLOAD TEST COMPLETED")

    print(
        f"Successful: {successful}"
    )

    print(
        f"Failed: {failed}"
    )

    print(
        f"Manifest: {manifest_path}"
    )

    print("=" * 65)


if __name__ == "__main__":
    main()
