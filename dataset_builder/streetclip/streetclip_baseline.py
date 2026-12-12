
from pathlib import Path
import json
import os
import time

import pandas as pd
import torch

from PIL import Image
from transformers import CLIPModel, CLIPProcessor


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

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

MODEL_NAME = "geolocal/StreetCLIP"

CANDIDATE_LABELS = [
    "Minsk, Belarus",
    "Grodno, Belarus",
]

CITIES = ["Minsk", "Grodno"]

SEED = 42

DEVICE = torch.device("cpu")


# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------

def normalize_bool(value):
    if isinstance(value, bool):
        return value

    value = str(value).strip().lower()

    if value in ("true", "1", "yes"):
        return True

    if value in ("false", "0", "no"):
        return False

    raise ValueError(f"Invalid is_pano value: {value}")


def select_test_images():

    if not TEST_CSV.exists():
        raise FileNotFoundError(TEST_CSV)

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
            f"Missing columns in test.csv: {missing}"
        )

    df["is_pano"] = df["is_pano"].map(normalize_bool)

    selected = []

    for city in CITIES:

        candidates = df[
            (df["city"].str.lower() == city.lower())
            & (~df["is_pano"])
        ]

        if candidates.empty:
            raise ValueError(
                f"No flat images found for {city}"
            )

        sample = candidates.sample(
            n=1,
            random_state=SEED,
        )

        selected.append(sample.iloc[0])

    return selected


def resolve_image_path(row):

    local_path = row["local_path"]

    if pd.notna(local_path) and str(local_path).strip():
        path = Path(str(local_path))
    else:
        city = str(row["city"]).strip().lower()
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


# ---------------------------------------------------------
# MODEL LOADING
# ---------------------------------------------------------

def load_model():

    print("\nLoading StreetCLIP...")
    print("Model:", MODEL_NAME)
    print("Device:", DEVICE)

    start = time.perf_counter()

    processor = CLIPProcessor.from_pretrained(
        MODEL_NAME
    )

    model = CLIPModel.from_pretrained(
        MODEL_NAME
    )

    model.to(DEVICE)
    model.eval()

    elapsed = time.perf_counter() - start

    print("\n[SUCCESS] StreetCLIP loaded")
    print(f"Model loading time: {elapsed:.2f} seconds")

    return model, processor, elapsed


# ---------------------------------------------------------
# INFERENCE
# ---------------------------------------------------------

def predict_city(
    model,
    processor,
    image_path,
):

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

    inference_time = time.perf_counter() - start

    predicted_index = max(
        range(len(probabilities)),
        key=lambda index: probabilities[index],
    )

    predicted_city = (
        CANDIDATE_LABELS[predicted_index]
    )

    return {
        "predicted_city": predicted_city,
        "score_minsk": probabilities[0],
        "score_grodno": probabilities[1],
        "inference_seconds": inference_time,
    }


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    print("=" * 65)
    print("GELOCATE AI — STREETCLIP BASELINE")
    print("=" * 65)

    print("\nPyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("Device:", DEVICE)

    torch.set_num_threads(
        min(4, os.cpu_count() or 1)
    )

    selected = select_test_images()

    print("\nSelected test images:")

    for row in selected:
        print(
            f"  {row['city']} | "
            f"Image ID: {row['image_id']}"
        )

    model, processor, load_time = load_model()

    results = []

    for row in selected:

        image_path = resolve_image_path(row)

        true_city = str(row["city"]).strip()

        print("\n" + "-" * 65)
        print("Image ID:", row["image_id"])
        print("True city:", true_city)
        print("Image:", image_path)

        prediction = predict_city(
            model,
            processor,
            image_path,
        )

        predicted_city = prediction["predicted_city"]

        # Candidate label contains the city and country.
        predicted_city_name = predicted_city.split(",")[0]

        correct = (
            predicted_city_name.lower()
            == true_city.lower()
        )

        print("\nPrediction:")
        print("  Predicted:", predicted_city)
        print("  Score Minsk:", round(
            prediction["score_minsk"], 4
        ))
        print("  Score Grodno:", round(
            prediction["score_grodno"], 4
        ))
        print("  Correct:", correct)

        print(
            "  Inference time:",
            round(prediction["inference_seconds"], 2),
            "seconds",
        )

        results.append({
            "image_id": str(row["image_id"]),
            "true_city": true_city,
            "predicted_city": predicted_city_name,
            "score_minsk": prediction["score_minsk"],
            "score_grodno": prediction["score_grodno"],
            "correct": correct,
            "inference_seconds": prediction["inference_seconds"],
            "image_path": str(image_path),
            "is_pano": False,
        })

    # -----------------------------------------------------
    # SAVE RESULTS
    # -----------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df = pd.DataFrame(results)

    results_path = (
        OUTPUT_DIR / "city_baseline_2_images.csv"
    )

    results_df.to_csv(
        results_path,
        index=False,
        encoding="utf-8-sig",
    )

    summary = {
        "model": MODEL_NAME,
        "device": str(DEVICE),
        "test_source": str(TEST_CSV),
        "candidate_labels": CANDIDATE_LABELS,
        "number_of_images": len(results),
        "correct_predictions": int(
            results_df["correct"].sum()
        ),
        "accuracy": float(
            results_df["correct"].mean()
        ),
        "model_loading_seconds": load_time,
        "mean_inference_seconds": float(
            results_df["inference_seconds"].mean()
        ),
    }

    summary_path = (
        OUTPUT_DIR / "baseline_summary.json"
    )

    with open(
        summary_path,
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
    print("BASELINE RESULTS")
    print("=" * 65)

    print("Images:", summary["number_of_images"])
    print("Correct:", summary["correct_predictions"])
    print("Accuracy:", summary["accuracy"])
    print(
        "Average inference time:",
        round(summary["mean_inference_seconds"], 2),
        "seconds",
    )

    print("\nResults saved:")
    print(results_path)
    print(summary_path)

    print("\n[SUCCESS] STREETCLIP BASELINE COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
