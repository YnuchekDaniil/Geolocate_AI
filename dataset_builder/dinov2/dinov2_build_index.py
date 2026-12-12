
from pathlib import Path
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from PIL import Image
from transformers import AutoModel, AutoImageProcessor

from dataset_builder._paths import PROJECT_ROOT as ROOT

DATASET_DIR = ROOT / "data" / "dataset"

SPLITS_DIR = DATASET_DIR / "spatial_splits_v2"

OUTPUT_DIR = (
    DATASET_DIR
    / "experiments"
    / "dinov2_retrieval"
)

MODEL_NAME = "facebook/dinov2-small"

DEVICE = torch.device("cpu")

CHECKPOINT_EVERY = 10

EXPECTED_DIMENSION = 384


def normalize_bool(value):
    if isinstance(value, bool):
        return value

    value = str(value).strip().lower()

    if value in ("true", "1", "yes"):
        return True

    if value in ("false", "0", "no"):
        return False

    raise ValueError(f"Invalid boolean: {value}")


def load_dataset(split):

    csv_path = SPLITS_DIR / f"{split}.csv"

    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    df = pd.read_csv(
        csv_path,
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
        "latitude",
        "longitude",
        "grid_cell_1km",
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
        raise ValueError("Duplicate image IDs")

    df["is_pano"] = df["is_pano"].map(normalize_bool)

    # Work with ordinary images first.
    df = df[~df["is_pano"]].copy()

    df = df.sort_values("image_id").reset_index(drop=True)

    print("Split:", split)
    print("Flat images:", len(df))
    print("Unique sequences:", df["sequence_id"].nunique())

    return df


def load_checkpoint(path):

    records = {}

    if not path.exists():
        return records

    print("\nLoading existing checkpoint:", path)

    with np.load(path, allow_pickle=False) as data:

        embeddings = data["embeddings"]

        if embeddings.ndim != 2:
            raise ValueError("Invalid embedding matrix")

        if embeddings.shape[1] != EXPECTED_DIMENSION:
            raise ValueError(
                f"Unexpected dimension: {embeddings.shape}"
            )

        for i, image_id in enumerate(data["image_ids"]):

            image_id = str(image_id)

            records[image_id] = {
                "image_id": image_id,
                "sequence_id": str(data["sequence_ids"][i]),
                "city": str(data["cities"][i]),
                "latitude": float(data["latitudes"][i]),
                "longitude": float(data["longitudes"][i]),
                "grid_cell_1km": str(data["grid_cells"][i]),
                "spatial_block": str(data["spatial_blocks"][i]),
                "embedding": embeddings[i].copy(),
            }

    print("Recovered embeddings:", len(records))

    return records


def save_embeddings(records, image_order, path):

    ordered = [
        records[image_id]
        for image_id in image_order
        if image_id in records
    ]

    if not ordered:
        return

    embeddings = np.stack([
        item["embedding"]
        for item in ordered
    ]).astype(np.float32)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Write atomically so an interrupted save
    # does not corrupt the previous checkpoint.
    temp_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with open(temp_path, "wb") as file:

        np.savez_compressed(
            file,
            image_ids=np.array(
                [item["image_id"] for item in ordered],
                dtype=str,
            ),
            sequence_ids=np.array(
                [item["sequence_id"] for item in ordered],
                dtype=str,
            ),
            cities=np.array(
                [item["city"] for item in ordered],
                dtype=str,
            ),
            latitudes=np.array(
                [item["latitude"] for item in ordered],
                dtype=np.float64,
            ),
            longitudes=np.array(
                [item["longitude"] for item in ordered],
                dtype=np.float64,
            ),
            grid_cells=np.array(
                [item["grid_cell_1km"] for item in ordered],
                dtype=str,
            ),
            spatial_blocks=np.array(
                [item["spatial_block"] for item in ordered],
                dtype=str,
            ),
            embeddings=embeddings,
        )

    temp_path.replace(path)


def load_model():

    print("\nLoading DINOv2 Small...")

    processor = AutoImageProcessor.from_pretrained(
        MODEL_NAME
    )

    model = AutoModel.from_pretrained(
        MODEL_NAME,
        use_safetensors=True,
    )

    model.to(DEVICE)
    model.eval()

    return model, processor


def extract_embedding(model, processor, image_path):

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    inputs = processor(
        images=image,
        return_tensors="pt",
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        outputs = model(**inputs)

        # CLS token represents the entire image.
        features = outputs.last_hidden_state[:, 1, :]

        features = F.normalize(
            features.float(),
            p=2,
            dim=-1,
        )

    vector = features.squeeze(0).cpu().numpy()

    if vector.shape != (EXPECTED_DIMENSION,):
        raise ValueError(
            f"Unexpected embedding shape: {vector.shape}"
        )

    if not np.isfinite(vector).all():
        raise ValueError(
            "Embedding contains NaN or infinity"
        )

    return vector


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="train",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit the number of dataset records for a test run",
    )

    args = parser.parse_args()

    print("=" * 65)
    print("GELOCATE AI — DINOV2 EMBEDDING INDEX")
    print("=" * 65)

    torch.set_num_threads(4)

    df = load_dataset(args.split)

    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")

        df = df.head(args.limit).copy()

        print("Limited records:", len(df))

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_path = (
        OUTPUT_DIR
        / f"{args.split}_flat_embeddings_checkpoint.npz"
    )

    final_path = (
        OUTPUT_DIR
        / f"{args.split}_flat_embeddings.npz"
    )

    # Resume from checkpoint, or from the final index.
    resume_path = (
        checkpoint_path
        if checkpoint_path.exists()
        else final_path
    )

    records = load_checkpoint(resume_path)

    image_order = df["image_id"].astype(str).tolist()

    expected_ids = set(image_order)

    unexpected_ids = set(records) - expected_ids

    if unexpected_ids:
        raise ValueError(
            "Checkpoint contains IDs outside the selected dataset. "
            "Use a separate checkpoint for this split or limit."
        )

    pending = df[
        ~df["image_id"].astype(str).isin(records)
    ].copy()

    print("\nAlready embedded:", len(records))
    print("Remaining images:", len(pending))

    if pending.empty:
        print("\nAll requested images are already embedded.")
        save_embeddings(records, image_order, final_path)
        print("Final index:", final_path)
        return

    model, processor = load_model()

    completed_now = 0
    failed = []

    start_total = time.perf_counter()

    try:

        for _, row in pending.iterrows():

            image_id = str(row["image_id"])
            image_path = Path(str(row["local_path"]))

            print(
                f"\n[{len(records) + 1}/{len(df)}] "
                f"{row['city']} | {image_id}"
            )

            try:

                if not image_path.exists():
                    raise FileNotFoundError(image_path)

                start = time.perf_counter()

                vector = extract_embedding(
                    model,
                    processor,
                    image_path,
                )

                elapsed = time.perf_counter() - start

                records[image_id] = {
                    "image_id": image_id,
                    "sequence_id": str(row["sequence_id"]),
                    "city": str(row["city"]),
                    "latitude": float(row["latitude"]),
                    "longitude": float(row["longitude"]),
                    "grid_cell_1km": str(row["grid_cell_1km"]),
                    "spatial_block": str(
                        row.get("spatial_block", "")
                    ),
                    "embedding": vector,
                }

                completed_now += 1

                print(
                    "Embedding dimension:", len(vector),
                    "| Norm:", round(float(np.linalg.norm(vector)), 5),
                    "| Time:", round(elapsed, 2), "sec",
                )

            except Exception as exc:

                failed.append({
                    "image_id": image_id,
                    "error": str(exc)[:300],
                })

                print(
                    "[FAILED]",
                    type(exc).__name__,
                    str(exc)[:200],
                )

            if completed_now > 0 and (
                completed_now % CHECKPOINT_EVERY == 0
            ):
                save_embeddings(
                    records,
                    image_order,
                    checkpoint_path,
                )

                print(
                    "\n[CHECKPOINT] Saved:",
                    len(records),
                    "embeddings",
                )

    except KeyboardInterrupt:

        print("\n[INTERRUPTED] Saving progress...")

        save_embeddings(
            records,
            image_order,
            checkpoint_path,
        )

        print("Checkpoint saved:", checkpoint_path)
        raise

    # Final checkpoint, even if fewer than 10 records were processed.
    save_embeddings(
        records,
        image_order,
        checkpoint_path,
    )

    errors_path = (
        OUTPUT_DIR
        / f"{args.split}_embedding_errors.csv"
    )

    pd.DataFrame(failed).to_csv(
        errors_path,
        index=False,
        encoding="utf-8-sig",
    )

    missing_ids = expected_ids - set(records)

    elapsed_total = time.perf_counter() - start_total

    print("\n" + "=" * 65)
    print("INDEX BUILD SUMMARY")
    print("=" * 65)

    print("Expected:", len(df))
    print("Successful embeddings:", len(records))
    print("Missing embeddings:", len(missing_ids))
    print("Failed this run:", len(failed))
    print("Time this run:", round(elapsed_total / 60, 2), "minutes")

    if missing_ids:
        print("\n[INCOMPLETE] Run this script again to retry missing images.")
        print("Checkpoint:", checkpoint_path)
    else:
        save_embeddings(
            records,
            image_order,
            final_path,
        )

        print("\n[SUCCESS] Complete embedding index created")
        print("Final index:", final_path)

    print("Error report:", errors_path)
    print("=" * 65)


if __name__ == "__main__":
    main()
