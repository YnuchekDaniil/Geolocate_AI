
import json
import random

import pandas as pd


from dataset_builder._paths import PROJECT_ROOT as ROOT

DATASET_DIR = ROOT / "data" / "dataset"
METADATA_DIR = DATASET_DIR / "metadata"
SPLITS_DIR = DATASET_DIR / "splits"

MANIFEST = METADATA_DIR / "images.csv"

SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15


def normalize_bool(value):
    if isinstance(value, bool):
        return value

    value = str(value).strip().lower()

    if value in ("true", "1", "yes"):
        return True

    if value in ("false", "0", "no"):
        return False

    raise ValueError(f"Invalid boolean value: {value}")


def main():

    print("=" * 65)
    print("GELOCATE AI — TRAIN / VAL / TEST SPLIT")
    print("=" * 65)

    if not MANIFEST.exists():
        raise FileNotFoundError(MANIFEST)

    df = pd.read_csv(
        MANIFEST,
        dtype={
            "image_id": "string",
            "sequence_id": "string",
            "grid_cell_1km": "string",
        },
    )

    required = [
        "image_id",
        "sequence_id",
        "city",
        "grid_cell_1km",
        "is_pano",
    ]

    missing_columns = [
        column for column in required
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if df[required].isna().any().any():
        raise ValueError(
            "Missing values in required split columns"
        )

    if df["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs detected")

    df["is_pano"] = df["is_pano"].map(normalize_bool)

    df["city"] = df["city"].astype(str).str.strip()

    # Each sequence must belong to exactly one city.
    cities_per_sequence = (
        df.groupby("sequence_id")["city"].nunique()
    )

    if cities_per_sequence.gt(1).any():
        raise ValueError(
            "Some sequences contain images from multiple cities"
        )

    print("Total images:", len(df))
    print("Unique sequences:", df["sequence_id"].nunique())

    # --------------------------------------------------
    # Assign whole sequences to individual splits.
    # Split independently by city to retain both cities.
    # --------------------------------------------------

    rng = random.Random(SEED)

    sequence_to_split = {}

    for city in sorted(df["city"].unique()):

        sequences = sorted(
            df.loc[
                df["city"] == city,
                "sequence_id",
            ].unique().tolist()
        )

        rng.shuffle(sequences)

        total = len(sequences)

        n_train = int(total * TRAIN_RATIO)
        n_val = int(total * VAL_RATIO)

        # Ensure all three subsets receive sequences.
        if total < 3:
            raise ValueError(
                f"Not enough sequences in {city}"
            )

        if n_train == 0:
            n_train = 1

        if n_val == 0:
            n_val = 1

        if n_train + n_val >= total:
            n_train = total - 2
            n_val = 1

        train_sequences = sequences[:n_train]

        val_sequences = sequences[
            n_train:n_train + n_val
        ]

        test_sequences = sequences[
            n_train + n_val:
        ]

        for sequence in train_sequences:
            sequence_to_split[sequence] = "train"

        for sequence in val_sequences:
            sequence_to_split[sequence] = "val"

        for sequence in test_sequences:
            sequence_to_split[sequence] = "test"

        print(f"\n{city}:")
        print("  Total sequences:", total)
        print("  Train:", len(train_sequences))
        print("  Val:", len(val_sequences))
        print("  Test:", len(test_sequences))

    df["split"] = df["sequence_id"].map(
        sequence_to_split
    )

    if df["split"].isna().any():
        raise ValueError("Some sequences were not assigned")

    # --------------------------------------------------
    # Verify no sequence leakage.
    # --------------------------------------------------

    sequence_split_counts = (
        df.groupby("sequence_id")["split"].nunique()
    )

    if sequence_split_counts.gt(1).any():
        raise ValueError(
            "Sequence leakage detected!"
        )

    # --------------------------------------------------
    # Save image-level CSV files.
    # --------------------------------------------------

    SPLITS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for split_name in ["train", "val", "test"]:

        subset = df[
            df["split"] == split_name
        ].copy()

        output = SPLITS_DIR / f"{split_name}.csv"

        subset.to_csv(
            output,
            index=False,
            encoding="utf-8-sig",
        )

        print(
            f"\nSaved {split_name}: "
            f"{len(subset)} images"
        )

    # --------------------------------------------------
    # Save sequence-level assignment.
    # --------------------------------------------------

    sequence_manifest = (
        df.groupby("sequence_id")
        .agg(
            city=("city", "first"),
            split=("split", "first"),
            image_count=("image_id", "count"),
            panorama_count=("is_pano", "sum"),
            grid_cell_count=("grid_cell_1km", "nunique"),
        )
        .reset_index()
    )

    sequence_manifest.to_csv(
        SPLITS_DIR / "sequence_split.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------
    # Detect spatial overlap between subsets.
    # --------------------------------------------------

    spatial_sets = {}

    for split_name in ["train", "val", "test"]:

        subset = df[df["split"] == split_name]

        spatial_sets[split_name] = set(
            zip(
                subset["city"],
                subset["grid_cell_1km"],
            )
        )

    overlap = {}

    pairs = [
        ("train", "val"),
        ("train", "test"),
        ("val", "test"),
    ]

    for first, second in pairs:

        shared = (
            spatial_sets[first]
            & spatial_sets[second]
        )

        overlap[f"{first}_{second}"] = len(shared)

    # --------------------------------------------------
    # Statistics.
    # --------------------------------------------------

    summary = {
        "seed": SEED,
        "total_images": len(df),
        "total_sequences": df["sequence_id"].nunique(),
        "split_ratios": {
            name: {
                "images": int((df["split"] == name).sum()),
                "sequences": int(
                    df.loc[
                        df["split"] == name,
                        "sequence_id",
                    ].nunique()
                ),
            }
            for name in ["train", "val", "test"]
        },
        "city_distribution": {},
        "image_type_distribution": {},
        "spatial_overlap_shared_cells": overlap,
    }

    city_stats = (
        df.groupby(["split", "city"])
        .size()
        .reset_index(name="images")
    )

    type_stats = (
        df.assign(
            image_type=df["is_pano"].map(
                {True: "panorama", False: "flat"}
            )
        )
        .groupby(["split", "image_type"])
        .size()
        .reset_index(name="images")
    )

    summary["city_distribution"] = (
        city_stats.to_dict(orient="records")
    )

    summary["image_type_distribution"] = (
        type_stats.to_dict(orient="records")
    )

    with open(
        SPLITS_DIR / "split_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=4,
        )

    # --------------------------------------------------
    # Final report.
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("SPLIT SUMMARY")
    print("=" * 65)

    for split_name in ["train", "val", "test"]:

        subset = df[df["split"] == split_name]

        print(f"\n{split_name.upper()}")
        print("  Images:", len(subset))
        print(
            "  Sequences:",
            subset["sequence_id"].nunique()
        )
        print(
            "  Flat:",
            (~subset["is_pano"]).sum()
        )
        print(
            "  Panoramas:",
            subset["is_pano"].sum()
        )

        print("\n  Cities:")
        print(subset["city"].value_counts().to_string())

    print("\nSPATIAL OVERLAP")
    for pair, count in overlap.items():
        print(f"  {pair}: {count} shared 1km cells")

    print("\nSequence leakage:", sequence_split_counts.gt(1).sum())
    print("Duplicate image IDs:", df["image_id"].duplicated().sum())

    print("\nOutput directory:", SPLITS_DIR)

    print("\n[SUCCESS] SPLITS CREATED")
    print("=" * 65)


if __name__ == "__main__":
    main()
