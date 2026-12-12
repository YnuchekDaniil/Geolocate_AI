
import pandas as pd
from PIL import Image

from dataset_builder._paths import PROJECT_ROOT as ROOT

PILOT_DIR = ROOT / "data" / "coverage" / "pilot_dataset"
DATASET_DIR = ROOT / "data" / "dataset"
MANIFEST_PATH = DATASET_DIR / "metadata" / "images.csv"

SOURCE_FILES = [
    "images_minsk_pilot.csv",
    "images_grodno_pilot.csv",
    "images_minsk_panorama_supplement.csv",
    "images_grodno_panorama_supplement.csv",
]


def load_expected():
    frames = []

    for filename in SOURCE_FILES:
        df = pd.read_csv(
            PILOT_DIR / filename,
            dtype={"image_id": "string"},
        )
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def validate_image(path):
    try:
        with Image.open(path) as image:
            image.verify()

        with Image.open(path) as image:
            return {
                "valid": True,
                "format": image.format,
                "width": image.width,
                "height": image.height,
            }

    except Exception as exc:
        return {
            "valid": False,
            "error": str(exc),
        }


def main():
    print("=" * 65)
    print("GELOCATE AI — DOWNLOADED DATASET AUDIT")
    print("=" * 65)

    expected = load_expected()

    if expected["image_id"].duplicated().any():
        raise ValueError("Duplicate IDs in pilot source files")

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(MANIFEST_PATH)

    manifest = pd.read_csv(
        MANIFEST_PATH,
        dtype={"image_id": "string"},
    )

    print("\nExpected images:", len(expected))
    print("Manifest records:", len(manifest))
    print("Unique manifest IDs:", manifest["image_id"].nunique())

    if manifest["image_id"].duplicated().any():
        print("[WARNING] Duplicate IDs in manifest")

    manifest_by_id = manifest.drop_duplicates(
        "image_id"
    ).set_index("image_id")

    missing = []
    failed = []
    broken = []
    valid_count = 0

    category_stats = {}

    for _, row in expected.iterrows():
        image_id = str(row["image_id"])
        city = str(row["city"]).strip().lower()

        is_pano = str(row["is_pano"]).lower() == "true"
        image_type = "panorama" if is_pano else "flat"

        category = f"{city}/{image_type}"
        category_stats.setdefault(category, {
            "expected": 0,
            "valid": 0,
        })
        category_stats[category]["expected"] += 1

        if image_id not in manifest_by_id.index:
            missing.append(image_id)
            continue

        record = manifest_by_id.loc[image_id]

        status = str(
            record.get("download_status", "")
        ).lower()

        if status != "downloaded":
            failed.append((image_id, status))
            continue

        path = (
            DATASET_DIR
            / city
            / image_type
            / f"{image_id}.jpg"
        )

        if not path.exists():
            missing.append(image_id)
            continue

        result = validate_image(path)

        if not result["valid"]:
            broken.append((image_id, result["error"]))
            continue

        valid_count += 1
        category_stats[category]["valid"] += 1

    print("\nCATEGORY RESULTS")
    print("-" * 65)

    for category, stats in sorted(category_stats.items()):
        print(
            f"{category:20s} "
            f"{stats['valid']:4d}/{stats['expected']:4d} valid"
        )

    print("\nFINAL AUDIT")
    print("-" * 65)

    print("Valid images:", valid_count)
    print("Missing images:", len(missing))
    print("Failed manifest records:", len(failed))
    print("Broken images:", len(broken))

    if missing:
        print("\nMissing examples:", missing[:10])

    if failed:
        print("\nFailed examples:", failed[:10])

    if broken:
        print("\nBroken examples:", broken[:10])

    print("\n" + "=" * 65)

    if (
        valid_count == len(expected)
        and not missing
        and not failed
        and not broken
    ):
        print("[SUCCESS] ALL IMAGES PASSED THE AUDIT")
    else:
        print("[WARNING] DATASET NEEDS ATTENTION")

    print("=" * 65)


if __name__ == "__main__":
    main()
