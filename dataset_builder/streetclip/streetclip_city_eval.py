
from pathlib import Path
import json
import os
import time

import pandas as pd
import torch

from PIL import Image
from transformers import CLIPModel, CLIPProcessor


from dataset_builder._paths import PROJECT_ROOT as ROOT

DATASET_DIR = ROOT / "data" / "dataset"

TEST_CSV = (
    DATASET_DIR
    / "spatial_splits"
    / "test.csv"
)

OUTPUT_DIR = (
    DATASET_DIR
    / "experiments"
    / "streetclip_baseline"
)

RESULTS_PATH = (
    OUTPUT_DIR / "spatial_city_evaluation.csv"
)

SUMMARY_PATH = (
    OUTPUT_DIR / "spatial_city_summary.json"
)

MODEL_NAME = "geolocal/StreetCLIP"

# Keep exactly the same prompts as in the
# initial two-image experiment.
CANDIDATE_LABELS = [
    "Minsk, Belarus",
    "Grodno, Belarus",
]

LABEL_TO_CITY = {
    "Minsk, Belarus": "Minsk",
    "Grodno, Belarus": "Grodno",
}

DEVICE = torch.device("cpu")
CHECKPOINT_EVERY = 5


def normalize_bool(value):
    if isinstance(value, bool):
        return value

    value = str(value).strip().lower()

    if value in ("true", "1", "yes"):
        return True

    if value in ("false", "0", "no"):
        return False

    raise ValueError(f"Invalid boolean: {value}")


def load_test_data():

    df = pd.read_csv(
        TEST_CSV,
        dtype={
            "image_id": "string",
            "sequence_id": "string",
        },
    )

    required = [
        "image_id",
        "city",
        "is_pano",
        "local_path",
    ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    if df["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs in test data")

    df["is_pano"] = df["is_pano"].map(normalize_bool)

    # Exclude panoramas for the first city baseline.
    df = df[~df["is_pano"]].copy()

    df["city"] = (
        df["city"].astype(str).str.strip()
    )

    if not df["city"].isin(["Minsk", "Grodno"]).all():
        raise ValueError("Unexpected city labels")

    df = df.sort_values(
        ["city", "image_id"]
    ).reset_index(drop=True)

    return df


def resolve_image_path(row):

    value = row["local_path"]

    if pd.notna(value) and str(value).strip():
        path = Path(str(value))
    else:
        city = row["city"].lower()
        image_id = str(row["image_id"])

        path = (
            DATASET_DIR
            / city
            / "flat"
            / f"{image_id}.jpg"
        )

    if not path.exists():
        raise FileNotFoundError(path)

    return path


def load_model():

    print("\nLoading cached StreetCLIP model...")
    print("Device:", DEVICE)

    start = time.perf_counter()

    processor = CLIPProcessor.from_pretrained(
        MODEL_NAME,
        local_files_only=True,
    )

    model = CLIPModel.from_pretrained(
        MODEL_NAME,
        local_files_only=True,
    )

    model.to(DEVICE)
    model.eval()

    print(
        "Model load time:",
        round(time.perf_counter() - start, 2),
        "seconds",
    )

    return model, processor


def predict(model, processor, image_path):

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    inputs = processor(
        text=CANDIDATE_LABELS,
        images=image,
        return_tensors="pt",
        padding=True,
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    start = time.perf_counter()

    with torch.inference_mode():
        outputs = model(**inputs)

        probabilities = (
            outputs.logits_per_image
            .softmax(dim=1)[0]
            .cpu()
            .tolist()
        )

    elapsed = time.perf_counter() - start

    best_index = max(
        range(len(probabilities)),
        key=lambda index: probabilities[index],
    )

    sorted_probs = sorted(
        probabilities,
        reverse=True,
    )

    return {
        "predicted_city": LABEL_TO_CITY[
            CANDIDATE_LABELS[best_index]
        ],
        "score_minsk": probabilities[0],
        "score_grodno": probabilities[1],
        "confidence_margin": (
            sorted_probs[0] - sorted_probs[1]
        ),
        "inference_seconds": elapsed,
    }


def save_results(records):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame(records).to_csv(
        RESULTS_PATH,
        index=False,
        encoding="utf-8-sig",
    )


def main():

    print("=" * 65)
    print("GELOCATE AI — STREETCLIP SPATIAL CITY EVALUATION")
    print("=" * 65)

    torch.set_num_threads(
        min(4, os.cpu_count() or 1)
    )

    if not TEST_CSV.exists():
        raise FileNotFoundError(TEST_CSV)

    df = load_test_data()

    print("\nFlat test images:", len(df))
    print("\nGround truth distribution:")
    print(df["city"].value_counts().to_string())

    # Resume previously completed predictions.
    records = []

    if RESULTS_PATH.exists():

        previous = pd.read_csv(
            RESULTS_PATH,
            dtype={"image_id": "string"},
        )

        records = previous.to_dict("records")

    completed = {
        str(record["image_id"])
        for record in records
        if record.get("status") == "ok"
    }

    model, processor = load_model()

    total = len(df)
    processed_now = 0

    for index, row in df.iterrows():

        image_id = str(row["image_id"])

        if image_id in completed:
            continue

        true_city = row["city"]

        print(
            f"\n[{index + 1}/{total}] "
            f"{true_city} | {image_id}"
        )

        try:
            image_path = resolve_image_path(row)

            result = predict(
                model,
                processor,
                image_path,
            )

            correct = (
                result["predicted_city"] == true_city
            )

            record = {
                "image_id": image_id,
                "true_city": true_city,
                "predicted_city": result["predicted_city"],
                "score_minsk": result["score_minsk"],
                "score_grodno": result["score_grodno"],
                "confidence_margin": result["confidence_margin"],
                "correct": correct,
                "inference_seconds": result["inference_seconds"],
                "image_path": str(image_path),
                "status": "ok",
            }

            print(
                "Predicted:", result["predicted_city"],
                "| Correct:", correct,
                "| Time:",
                round(result["inference_seconds"], 2),
                "sec",
            )

        except Exception as exc:

            record = {
                "image_id": image_id,
                "true_city": true_city,
                "predicted_city": "",
                "correct": False,
                "inference_seconds": 0,
                "image_path": "",
                "status": "failed",
                "error": str(exc)[:300],
            }

            print(
                "[ERROR]",
                type(exc).__name__,
                str(exc)[:200],
            )

        records = [
            item for item in records
            if str(item["image_id"]) != image_id
        ]

        records.append(record)
        processed_now += 1

        if processed_now % CHECKPOINT_EVERY == 0:
            save_results(records)
            print("[CHECKPOINT] Results saved")

    save_results(records)

    # Keep only results belonging to the current test set.
    valid_records = [
        record for record in records
        if record.get("status") == "ok"
        and str(record["image_id"]) in set(df["image_id"])
    ]

    results = pd.DataFrame(valid_records)

    if results.empty:
        raise RuntimeError("No successful predictions")

    # Accuracy and per-city recall.
    accuracy = float(results["correct"].mean())

    per_city = (
        results.groupby("true_city")
        .agg(
            images=("image_id", "count"),
            accuracy=("correct", "mean"),
        )
        .reset_index()
    )

    confusion = pd.crosstab(
        results["true_city"],
        results["predicted_city"],
    )

    balanced_accuracy = float(
        per_city["accuracy"].mean()
    )

    summary = {
        "model": MODEL_NAME,
        "device": str(DEVICE),
        "test_source": str(TEST_CSV),
        "candidate_labels": CANDIDATE_LABELS,
        "image_type": "flat_only",
        "test_images_total": len(df),
        "successful_predictions": len(results),
        "failed_predictions": len(df) - len(results),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "mean_inference_seconds": float(
            results["inference_seconds"].mean()
        ),
        "per_city": per_city.to_dict(orient="records"),
        "confusion_matrix": confusion.to_dict(),
    }

    with open(
        SUMMARY_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=4,
        )

    print("\n" + "=" * 65)
    print("FINAL EVALUATION")
    print("=" * 65)

    print("Test images:", len(df))
    print("Successful:", len(results))
    print("Failed:", len(df) - len(results))

    print("\nAccuracy:", round(accuracy, 4))
    print("Balanced accuracy:", round(balanced_accuracy, 4))

    print("\nPer-city results:")
    print(per_city.to_string(index=False))

    print("\nConfusion matrix:")
    print(confusion.to_string())

    print(
        "\nMean inference time:",
        round(summary["mean_inference_seconds"], 2),
        "seconds",
    )

    print("\nSaved:", RESULTS_PATH)
    print("Saved:", SUMMARY_PATH)

    print("\n[SUCCESS] EVALUATION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
