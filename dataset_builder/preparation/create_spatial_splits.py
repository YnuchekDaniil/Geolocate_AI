
import argparse
import json
import random

import pandas as pd

from dataset_builder._paths import PROJECT_ROOT as ROOT

DATASET_DIR = ROOT / "data" / "dataset"
MANIFEST = DATASET_DIR / "metadata" / "images.csv"

OUTPUT_DIR = DATASET_DIR / "spatial_splits_v2"

SEED = 42
BLOCK_SIZE_KM = 5

RATIOS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}


def parse_grid_cell(value):
    """
    grid_cell_1km format example: 548_5977.
    Values represent 1 km UTM grid indices.
    """

    parts = str(value).split("_")

    if len(parts) != 2:
        raise ValueError(f"Invalid grid cell: {value}")

    x, y = map(int, parts)

    return (
        f"{x // BLOCK_SIZE_KM}_"
        f"{y // BLOCK_SIZE_KM}"
    )


def normalize_bool(value):
    if isinstance(value, bool):
        return value

    value = str(value).strip().lower()

    if value in ("true", "1", "yes"):
        return True

    if value in ("false", "0", "no"):
        return False

    raise ValueError(f"Invalid boolean value: {value}")


def assign_blocks(block_counts, seed):
    """
    Assign complete spatial blocks to splits.

    Balance the number of geographic blocks,
    rather than the number of individual images.
    """

    rng = random.Random(seed)

    blocks = list(block_counts.keys())
    rng.shuffle(blocks)

    total = len(blocks)

    if total < 3:
        raise ValueError(
            "At least 3 spatial blocks are required"
        )

    n_train = max(
        1,
        int(total * 0.70),
    )

    n_val = max(
        1,
        round(total * 0.15),
    )

    # Keep at least one block for test.
    while n_train + n_val >= total:
        if n_train > 1:
            n_train -= 1
        else:
            n_val -= 1

    train_blocks = blocks[:n_train]

    val_blocks = blocks[
        n_train:n_train + n_val
    ]

    test_blocks = blocks[
        n_train + n_val:
    ]

    assignment = {}

    for block in train_blocks:
        assignment[block] = "train"

    for block in val_blocks:
        assignment[block] = "val"

    for block in test_blocks:
        assignment[block] = "test"

    return assignment


def main():

    print("=" * 65)
    print("GELOCATE AI — SPATIAL DATASET SPLIT")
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

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df[required].isna().any().any():
        raise ValueError(
            "Missing values in required columns"
        )

    if df["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs")

    df["is_pano"] = df["is_pano"].map(normalize_bool)

    df["city"] = (
        df["city"].astype(str).str.strip()
    )

    if (
        df.groupby("sequence_id")["city"]
        .nunique()
        .gt(1)
        .any()
    ):
        raise ValueError(
            "A sequence belongs to multiple cities"
        )

    df["spatial_block"] = (
        df["grid_cell_1km"].map(parse_grid_cell)
    )

    print("Original images:", len(df))
    print("Original sequences:", df["sequence_id"].nunique())
    print("Spatial block size:", BLOCK_SIZE_KM, "x", BLOCK_SIZE_KM, "km")

    # --------------------------------------------------
    # Keep only sequences completely inside one block.
    # This prevents one sequence from crossing splits.
    # --------------------------------------------------

    sequence_blocks = (
        df.groupby("sequence_id")["spatial_block"]
        .nunique()
    )

    eligible_sequences = sequence_blocks[
        sequence_blocks == 1
    ].index

    excluded_sequences = sequence_blocks[
        sequence_blocks > 1
    ].index

    excluded = df[
        df["sequence_id"].isin(excluded_sequences)
    ]

    df = df[
        df["sequence_id"].isin(eligible_sequences)
    ].copy()

    print("\nBoundary-crossing sequences excluded:",
          len(excluded_sequences))

    print("Excluded images:", len(excluded))
    print("Retained images:", len(df))
    print("Retained sequences:", df["sequence_id"].nunique())

    if df.empty:
        raise ValueError(
            "No sequences remain after spatial filtering"
        )

    # --------------------------------------------------
    # Assign blocks independently inside each city.
    # --------------------------------------------------

    block_to_split = {}
    block_records = []

    for city in sorted(df["city"].unique()):

        city_df = df[df["city"] == city]

        block_counts = (
            city_df.groupby("spatial_block")
            .size()
            .to_dict()
        )

        if len(block_counts) < 3:
            raise ValueError(
                f"{city}: only {len(block_counts)} "
                "eligible spatial blocks. "
                "Consider changing BLOCK_SIZE_KM."
            )

        assignment = assign_blocks(
            block_counts,
            SEED + len(city),
        )

        for block, split in assignment.items():

            block_to_split[(city, block)] = split

            block_records.append({
                "city": city,
                "spatial_block": block,
                "split": split,
                "image_count": block_counts[block],
            })

        print(f"\n{city}:")
        print("  Spatial blocks:", len(block_counts))

        for split in RATIOS:
            count = sum(
                1
                for value in assignment.values()
                if value == split
            )

            print(f"  {split}: {count} blocks")

    # --------------------------------------------------
    # Assign every image by its spatial block.
    # --------------------------------------------------

    df["split"] = [
        block_to_split[(city, block)]
        for city, block in zip(
            df["city"],
            df["spatial_block"],
        )
    ]

    # --------------------------------------------------
    # Leakage checks.
    # --------------------------------------------------

    sequence_leakage = (
        df.groupby("sequence_id")["split"]
        .nunique()
        .gt(1)
        .sum()
    )

    block_leakage = (
        df.groupby(["city", "spatial_block"])["split"]
        .nunique()
        .gt(1)
        .sum()
    )

    if sequence_leakage:
        raise ValueError("Sequence leakage detected")

    if block_leakage:
        raise ValueError("Spatial block leakage detected")

    cell_sets = {}

    for split in RATIOS:

        subset = df[df["split"] == split]

        cell_sets[split] = set(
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
        overlap[f"{first}_{second}"] = len(
            cell_sets[first] & cell_sets[second]
        )

    # --------------------------------------------------
    # Save spatial splits separately.
    # Original sequence split is not overwritten.
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for split in RATIOS:

        subset = df[
            df["split"] == split
        ].copy()

        subset.to_csv(
            OUTPUT_DIR / f"{split}.csv",
            index=False,
            encoding="utf-8-sig",
        )

    pd.DataFrame(block_records).to_csv(
        OUTPUT_DIR / "block_assignment.csv",
        index=False,
        encoding="utf-8-sig",
    )

    sequence_assignment = (
        df.groupby("sequence_id")
        .agg(
            city=("city", "first"),
            split=("split", "first"),
            spatial_block=("spatial_block", "first"),
            image_count=("image_id", "count"),
        )
        .reset_index()
    )

    sequence_assignment.to_csv(
        OUTPUT_DIR / "sequence_assignment.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------
    # Summary
    # --------------------------------------------------

    summary = {
        "seed": SEED,
        "block_size_km": BLOCK_SIZE_KM,
        "original_images": int(
            len(df) + len(excluded)
        ),
        "retained_images": int(len(df)),
        "excluded_images": int(len(excluded)),
        "excluded_sequences": int(
            len(excluded_sequences)
        ),
        "retained_sequences": int(
            df["sequence_id"].nunique()
        ),
        "split_statistics": {},
        "shared_1km_cells": overlap,
        "sequence_leakage": int(sequence_leakage),
        "spatial_block_leakage": int(block_leakage),
    }

    print("\n" + "=" * 65)
    print("SPATIAL SPLIT SUMMARY")
    print("=" * 65)

    for split in RATIOS:

        subset = df[df["split"] == split]

        flat_count = int((~subset["is_pano"]).sum())
        pano_count = int(subset["is_pano"].sum())

        stats = {
            "images": len(subset),
            "sequences": int(
                subset["sequence_id"].nunique()
            ),
            "spatial_blocks": int(
                subset["spatial_block"].nunique()
            ),
            "flat": flat_count,
            "panorama": pano_count,
            "cities": (
                subset["city"].value_counts().to_dict()
            ),
        }

        summary["split_statistics"][split] = stats

        print(f"\n{split.upper()}")
        print("  Images:", stats["images"])
        print("  Sequences:", stats["sequences"])
        print("  Spatial blocks:", stats["spatial_blocks"])
        print("  Flat:", flat_count)
        print("  Panoramas:", pano_count)
        print("  Cities:", stats["cities"])

    print("\nSHARED 1 KM CELLS")

    for pair, count in overlap.items():
        print(f"  {pair}: {count}")

    print("\nSequence leakage:", sequence_leakage)
    print("Spatial block leakage:", block_leakage)

    with open(
        OUTPUT_DIR / "spatial_split_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=4,
        )

    print("\nOutput:", OUTPUT_DIR)

    print("\n[SUCCESS] SPATIAL SPLITS CREATED")
    print("=" * 65)


if __name__ == "__main__":
    argparse.ArgumentParser(description="Create reproducible train, validation and test splits by spatial block.").parse_args()
    main()
