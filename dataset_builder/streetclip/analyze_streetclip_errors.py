
from pathlib import Path
import math

import pandas as pd
from PIL import Image, ImageDraw

from dataset_builder._paths import PROJECT_ROOT as ROOT

DATASET_DIR = ROOT / "data" / "dataset"

RESULTS = (
    DATASET_DIR
    / "experiments"
    / "streetclip_baseline"
    / "spatial_city_evaluation.csv"
)

TEST_CSV = (
    DATASET_DIR
    / "spatial_splits"
    / "test.csv"
)

OUTPUT_DIR = (
    DATASET_DIR
    / "experiments"
    / "streetclip_baseline"
    / "error_analysis"
)


def make_contact_sheet(df, filename, title):
    if df.empty:
        print(f"No images for {title}")
        return

    cols = 3
    cell_w = 360
    image_h = 210
    label_h = 65

    rows = math.ceil(len(df) / cols)

    sheet = Image.new(
        "RGB",
        (cols * cell_w, rows * (image_h + label_h)),
        "white",
    )

    draw = ImageDraw.Draw(sheet)

    for index, (_, row) in enumerate(df.iterrows()):

        x = (index % cols) * cell_w
        y = (index // cols) * (image_h + label_h)

        path = Path(str(row["image_path"]))

        if path.exists():
            try:
                with Image.open(path) as source:
                    image = source.convert("RGB")
                    image.thumbnail((cell_w - 12, image_h - 12))

                sheet.paste(
                    image,
                    (
                        x + (cell_w - image.width) // 2,
                        y + (image_h - image.height) // 2,
                    ),
                )
            except Exception:
                draw.text((x + 10, y + 10), "Image error", fill="red")

        text = (
            f"ID: {row['image_id']}\n"
            f"{row['true_city']} -> {row['predicted_city']}\n"
            f"Margin: {row['confidence_margin']:.3f}"
        )

        draw.text(
            (x + 8, y + image_h + 3),
            text,
            fill="black",
        )

    output = OUTPUT_DIR / filename
    sheet.save(output)

    print("Contact sheet saved:", output)


def main():

    print("=" * 65)
    print("GELOCATE AI — STREETCLIP ERROR ANALYSIS")
    print("=" * 65)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = pd.read_csv(
        RESULTS,
        dtype={"image_id": "string"},
    )

    test = pd.read_csv(
        TEST_CSV,
        dtype={
            "image_id": "string",
            "sequence_id": "string",
            "grid_cell_1km": "string",
        },
    )

    merged = results.merge(
        test,
        on="image_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_source"),
    )

    if merged["city"].isna().any():
        raise ValueError("Some results have no test metadata")

    if (merged["true_city"] != merged["city"]).any():
        raise ValueError("Ground truth mismatch")

    merged["correct"] = (
        merged["true_city"] == merged["predicted_city"]
    )

    errors = merged[
        (merged["status"] == "ok")
        & (~merged["correct"])
    ].copy()

    errors = errors.sort_values(
        "confidence_margin",
        ascending=False,
    )

    columns = [
        "image_id",
        "true_city",
        "predicted_city",
        "score_minsk",
        "score_grodno",
        "confidence_margin",
        "latitude",
        "longitude",
        "grid_cell_1km",
        "spatial_block",
        "sequence_id",
        "image_path",
    ]

    error_path = OUTPUT_DIR / "misclassified_images.csv"

    errors[columns].to_csv(
        error_path,
        index=False,
        encoding="utf-8-sig",
    )

    # Error summary by true city.
    city_summary = (
        merged[merged["status"] == "ok"]
        .groupby("true_city")
        .agg(
            images=("image_id", "count"),
            accuracy=("correct", "mean"),
        )
        .reset_index()
    )

    city_summary.to_csv(
        OUTPUT_DIR / "city_error_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Error concentration by spatial block.
    block_summary = (
        merged[merged["status"] == "ok"]
        .groupby(["city", "spatial_block"])
        .agg(
            images=("image_id", "count"),
            correct=("correct", "sum"),
        )
        .reset_index()
    )

    block_summary["errors"] = (
        block_summary["images"] - block_summary["correct"]
    )

    block_summary["accuracy"] = (
        block_summary["correct"] / block_summary["images"]
    )

    block_summary.to_csv(
        OUTPUT_DIR / "block_error_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Separate error directions.
    grodno_as_minsk = errors[
        (errors["true_city"] == "Grodno")
        & (errors["predicted_city"] == "Minsk")
    ]

    minsk_as_grodno = errors[
        (errors["true_city"] == "Minsk")
        & (errors["predicted_city"] == "Grodno")
    ]

    # Show up to 20 highest-confidence errors per direction.
    make_contact_sheet(
        grodno_as_minsk.head(20),
        "grodno_predicted_minsk.png",
        "Grodno predicted as Minsk",
    )

    make_contact_sheet(
        minsk_as_grodno.head(20),
        "minsk_predicted_grodno.png",
        "Minsk predicted as Grodno",
    )

    print("\nERROR SUMMARY")
    print("-" * 65)

    print("Total errors:", len(errors))
    print("Grodno -> Minsk:", len(grodno_as_minsk))
    print("Minsk -> Grodno:", len(minsk_as_grodno))

    print("\nCity summary:")
    print(city_summary.to_string(index=False))

    print("\nResults saved to:", OUTPUT_DIR)

    print("\n[SUCCESS] ERROR ANALYSIS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
