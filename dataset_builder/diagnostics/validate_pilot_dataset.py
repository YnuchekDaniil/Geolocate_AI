
import pandas as pd

from dataset_builder._paths import PROJECT_ROOT
PILOT_DIR = PROJECT_ROOT / "data" / "coverage" / "pilot_dataset"

FILES = {
    "images_minsk_pilot.csv": "Minsk",
    "images_grodno_pilot.csv": "Grodno",
    "images_minsk_panorama_supplement.csv": "Minsk",
    "images_grodno_panorama_supplement.csv": "Grodno",
}

REQUIRED_COLUMNS = [
    "image_id",
    "sequence_id",
    "city",
    "latitude",
    "longitude",
    "captured_at_ms",
    "captured_at_utc",
    "is_pano",
    "compass_angle",
]


def main():
    print("=" * 65)
    print("GELOCATE AI — PILOT DATASET VALIDATION")
    print("=" * 65)

    datasets = []
    errors = []

    for filename, expected_city in FILES.items():
        path = PILOT_DIR / filename
        print(f"\nChecking: {filename}")

        if not path.exists():
            errors.append(f"File not found: {filename}")
            continue

        df = pd.read_csv(
            path,
            dtype={
                "image_id": "string",
                "sequence_id": "string",
            },
        )

        missing_columns = [
            col for col in REQUIRED_COLUMNS
            if col not in df.columns
        ]

        if missing_columns:
            errors.append(
                f"{filename}: missing columns {missing_columns}"
            )
            continue

        df["source_file"] = filename

        # Check expected city
        wrong_city = df["city"].ne(expected_city).sum()
        if wrong_city:
            errors.append(
                f"{filename}: {wrong_city} rows have wrong city"
            )

        # Normalize panorama flags
        df["is_pano"] = (
            df["is_pano"]
            .astype("string")
            .str.lower()
            .map({"true": True, "false": False})
        )

        if df["is_pano"].isna().any():
            errors.append(
                f"{filename}: invalid or missing is_pano values"
            )

        # Supplemental files must contain panoramas only
        if "panorama_supplement" in filename:
            if not df["is_pano"].eq(True).all():
                errors.append(
                    f"{filename}: contains non-panorama records"
                )

        datasets.append(df)

        print(f"  Rows: {len(df)}")
        print(f"  Unique image IDs: {df['image_id'].nunique()}")
        print(f"  Flat images: {df['is_pano'].eq(False).sum()}")
        print(f"  Panoramas: {df['is_pano'].eq(True).sum()}")

    if not datasets:
        print("\n[FAILED] No datasets could be loaded.")
        return

    combined = pd.concat(datasets, ignore_index=True)

    print("\n" + "=" * 65)
    print("COMBINED DATASET")
    print("=" * 65)

    print("Total rows:", len(combined))
    print("Unique image IDs:", combined["image_id"].nunique())
    print("Unique sequences:", combined["sequence_id"].nunique())

    # Global duplicates
    duplicates = combined[
        combined.duplicated("image_id", keep=False)
    ].sort_values("image_id")

    print("\nDuplicate image ID rows:", len(duplicates))

    if not duplicates.empty:
        print("\nFirst duplicate records:")
        print(
            duplicates[
                ["image_id", "city", "is_pano", "source_file"]
            ].head(20).to_string(index=False)
        )

    # Check missing values
    print("\nMissing values:")
    for column in REQUIRED_COLUMNS:
        count = combined[column].isna().sum()
        print(f"  {column}: {count}")
        if count:
            errors.append(f"Missing values in {column}: {count}")

    # Check coordinate ranges
    lat = pd.to_numeric(combined["latitude"], errors="coerce")
    lon = pd.to_numeric(combined["longitude"], errors="coerce")

    invalid_coords = (
        lat.isna()
        | lon.isna()
        | ~lat.between(50, 57)
        | ~lon.between(22, 34)
    )

    print("\nInvalid coordinates:", invalid_coords.sum())

    if invalid_coords.any():
        errors.append(
            f"Invalid coordinates: {invalid_coords.sum()}"
        )

    # Check timestamps
    timestamp_ms = pd.to_numeric(
        combined["captured_at_ms"],
        errors="coerce",
    )

    # Parse every ISO timestamp independently.
    # This handles strings both with and without fractional seconds.
    timestamp_utc = combined["captured_at_utc"].map(
        lambda value: pd.to_datetime(
            value,
            utc=True,
            errors="coerce",
        )
    )

    timestamp_from_ms = pd.to_datetime(
        timestamp_ms,
        unit="ms",
        utc=True,
        errors="coerce",
    )

    time_difference = (
            timestamp_utc - timestamp_from_ms
    ).abs().dt.total_seconds()

    invalid_iso = timestamp_utc.isna()
    invalid_ms = timestamp_from_ms.isna()
    large_difference = time_difference.gt(1)

    bad_timestamps = (
            invalid_iso
            | invalid_ms
            | large_difference
    )

    print("\nTimestamp diagnostics:")
    print("  Invalid ISO timestamps:", invalid_iso.sum())
    print("  Invalid millisecond timestamps:", invalid_ms.sum())
    print("  Differences greater than 1 second:", large_difference.sum())
    print("  Total invalid or inconsistent:", bad_timestamps.sum())

    if bad_timestamps.any():
        print("\nExamples of problematic timestamps:")
        print(
            combined.loc[
                bad_timestamps,
                [
                    "image_id",
                    "captured_at_ms",
                    "captured_at_utc",
                ],
            ].head(10).to_string(index=False)
        )

        errors.append(
            f"Invalid or inconsistent timestamps: {bad_timestamps.sum()}"
        )

    # City and image type summary
    print("\nImage distribution:")
    print(
        combined.groupby(["city", "is_pano"])
        .size()
        .to_string()
    )

    print("\n" + "=" * 65)

    if errors:
        print("[VALIDATION FAILED]")
        for error in errors:
            print(" -", error)
    elif not duplicates.empty:
        print("[VALIDATION WARNING] Duplicate image IDs found.")
        print("We must deduplicate before downloading.")
    else:
        print("[SUCCESS] Pilot dataset passed all checks.")
        print("Ready for the download stage.")

    print("=" * 65)


if __name__ == "__main__":
    main()
