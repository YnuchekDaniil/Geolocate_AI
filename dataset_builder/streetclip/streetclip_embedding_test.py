
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from PIL import Image
from transformers import CLIPModel, CLIPProcessor


from dataset_builder._paths import PROJECT_ROOT as ROOT

DATASET_DIR = ROOT / "data" / "dataset"

TRAIN_CSV = (
    DATASET_DIR
    / "spatial_splits_v2"
    / "train.csv"
)

OUTPUT_DIR = (
    DATASET_DIR
    / "experiments"
    / "streetclip_retrieval"
)

MODEL_NAME = "geolocal/StreetCLIP"

DEVICE = torch.device("cpu")


def normalize_bool(value):
    if isinstance(value, bool):
        return value

    value = str(value).strip().lower()

    if value in ("true", "1", "yes"):
        return True

    if value in ("false", "0", "no"):
        return False

    raise ValueError(f"Invalid boolean: {value}")


def select_images():

    df = pd.read_csv(
        TRAIN_CSV,
        dtype={
            "image_id": "string",
            "sequence_id": "string",
        },
    )

    df["is_pano"] = df["is_pano"].map(
        normalize_bool
    )

    # Only ordinary photographs for the first experiment.
    df = df[~df["is_pano"]].copy()

    selected = []

    for city in ["Minsk", "Grodno"]:

        candidates = df[
            df["city"].str.lower() == city.lower()
        ]

        if len(candidates) < 2:
            raise ValueError(
                f"Not enough flat images for {city}"
            )

        sample = candidates.sample(
            n=2,
            random_state=42,
        )

        selected.extend(
            sample.to_dict("records")
        )

    return selected


def main():

    print("=" * 65)
    print("GELOCATE AI — STREETCLIP EMBEDDING TEST")
    print("=" * 65)

    torch.set_num_threads(4)

    print("\nLoading cached model...")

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

    selected = select_images()

    embeddings = []
    image_ids = []
    cities = []

    for item in selected:

        image_id = str(item["image_id"])
        city = item["city"]
        image_path = Path(str(item["local_path"]))

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        print("\n" + "-" * 65)
        print("City:", city)
        print("Image ID:", image_id)

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        inputs = processor(
            images=image,
            return_tensors="pt",
        )

        start = time.perf_counter()

        with torch.inference_mode():

            output = model.get_image_features(
                pixel_values=inputs["pixel_values"].to(DEVICE)
            )

            # Transformers 5.5.4 returns projected
            # image features inside pooler_output.
            if hasattr(output, "pooler_output"):
                features = output.pooler_output
            else:
                features = output[1]

            features = F.normalize(
                features.float(),
                p=2,
                dim=-1,
            )

        elapsed = time.perf_counter() - start

        vector = features.squeeze(0).cpu().numpy()

        norm = float(np.linalg.norm(vector))

        embeddings.append(vector)
        image_ids.append(image_id)
        cities.append(city)

        print("Embedding dimension:", len(vector))
        print("Vector norm:", round(norm, 6))
        print("Inference time:", round(elapsed, 2), "sec")

    # --------------------------------------------------
    # Cosine similarity matrix
    # --------------------------------------------------

    matrix = np.vstack(embeddings)

    similarity = matrix @ matrix.T

    similarity_df = pd.DataFrame(
        similarity,
        index=image_ids,
        columns=image_ids,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    similarity_df.to_csv(
        OUTPUT_DIR / "smoke_test_similarity.csv",
        encoding="utf-8-sig",
    )

    np.savez_compressed(
        OUTPUT_DIR / "smoke_test_embeddings.npz",
        image_ids=np.array(image_ids),
        cities=np.array(cities),
        embeddings=matrix,
    )

    print("\n" + "=" * 65)
    print("COSINE SIMILARITY MATRIX")
    print("=" * 65)

    print(similarity_df.round(4).to_string())

    print("\nEmbedding matrix shape:", matrix.shape)
    print("Embedding matrix dtype:", matrix.dtype)

    print("\nFiles saved to:", OUTPUT_DIR)

    print("\n[SUCCESS] EMBEDDING TEST COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
