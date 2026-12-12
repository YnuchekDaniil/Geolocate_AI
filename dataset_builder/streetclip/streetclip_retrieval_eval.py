
import json

import numpy as np
import pandas as pd


from dataset_builder._paths import PROJECT_ROOT as ROOT

DATASET_DIR = ROOT / "data" / "dataset"

INDEX_DIR = (
    DATASET_DIR
    / "experiments"
    / "streetclip_retrieval"
)

TRAIN_PATH = INDEX_DIR / "train_flat_embeddings.npz"
VAL_PATH = INDEX_DIR / "val_flat_embeddings.npz"

OUTPUT_DIR = INDEX_DIR / "validation_results"

K_VALUES = [1, 3, 5, 10, 20]
TEMPERATURES = [0.02, 0.05, 0.10, 0.20]

EARTH_RADIUS_M = 6_371_008.8


# ---------------------------------------------------------
# LOAD AND VALIDATE EMBEDDINGS
# ---------------------------------------------------------

def load_index(path):

    if not path.exists():
        raise FileNotFoundError(path)

    with np.load(path, allow_pickle=False) as data:

        result = {
            key: data[key].copy()
            for key in data.files
        }

    required = [
        "image_ids",
        "sequence_ids",
        "cities",
        "latitudes",
        "longitudes",
        "grid_cells",
        "spatial_blocks",
        "embeddings",
    ]

    missing = [
        key for key in required
        if key not in result
    ]

    if missing:
        raise ValueError(
            f"Missing arrays in {path.name}: {missing}"
        )

    embeddings = result["embeddings"]

    if embeddings.ndim != 2 or embeddings.shape[1] != 768:
        raise ValueError(
            f"Invalid embedding shape: {embeddings.shape}"
        )

    n = len(embeddings)

    for key in required:
        if len(result[key]) != n:
            raise ValueError(
                f"Array length mismatch: {key}"
            )

    if not np.isfinite(embeddings).all():
        raise ValueError("Non-finite embedding values")

    norms = np.linalg.norm(
        embeddings,
        axis=1,
    )

    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError(
            "Embeddings are not normalized"
        )

    if not np.isfinite(result["latitudes"]).all():
        raise ValueError("Invalid latitudes")

    if not np.isfinite(result["longitudes"]).all():
        raise ValueError("Invalid longitudes")

    return result


# ---------------------------------------------------------
# LEAKAGE CHECKS
# ---------------------------------------------------------

def check_independence(train, val):

    def overlap(first, second, key):
        return (
            set(first[key].astype(str))
            & set(second[key].astype(str))
        )

    checks = {
        "image_ids": overlap(train, val, "image_ids"),
        "sequence_ids": overlap(train, val, "sequence_ids"),
        "spatial_blocks": overlap(train, val, "spatial_blocks"),
        "grid_cells": overlap(train, val, "grid_cells"),
    }

    print("\nINDEPENDENCE CHECK")

    for name, shared in checks.items():
        print(f"  Shared {name}: {len(shared)}")

        if shared:
            raise ValueError(
                f"Data leakage detected: {name}"
            )

    print("[SUCCESS] No train/validation leakage")


# ---------------------------------------------------------
# GEOGRAPHIC CALCULATIONS
# ---------------------------------------------------------

def latlon_to_unit_sphere(latitudes, longitudes):

    lat = np.radians(latitudes)
    lon = np.radians(longitudes)

    return np.column_stack([
        np.cos(lat) * np.cos(lon),
        np.cos(lat) * np.sin(lon),
        np.sin(lat),
    ])


def unit_sphere_to_latlon(vectors):

    vectors = np.asarray(vectors, dtype=np.float64)

    norms = np.linalg.norm(vectors, axis=-1)

    if np.any(norms < 1e-12):
        raise ValueError(
            "Cannot calculate geographic mean"
        )

    vectors = vectors / norms[..., None]

    latitude = np.degrees(
        np.arcsin(
            np.clip(vectors[..., 2], -1, 1)
        )
    )

    longitude = np.degrees(
        np.arctan2(
            vectors[..., 1],
            vectors[..., 0],
        )
    )

    return latitude, longitude


def haversine_m(lat1, lon1, lat2, lon2):

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)

    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    return (
        2
        * EARTH_RADIUS_M
        * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    )


# ---------------------------------------------------------
# NEAREST NEIGHBORS
# ---------------------------------------------------------

def calculate_weights(similarities, mode, temperature=None):

    if mode == "uniform":
        return np.full(
            len(similarities),
            1.0 / len(similarities),
        )

    if mode == "softmax":

        logits = (
            similarities - np.max(similarities)
        ) / temperature

        weights = np.exp(logits)

        return weights / weights.sum()

    raise ValueError(f"Unknown weighting mode: {mode}")


def predict_location(
    neighbor_indices,
    similarity_row,
    train,
    k,
    mode,
    temperature=None,
):

    indices = neighbor_indices[:k]

    similarities = similarity_row[indices]

    weights = calculate_weights(
        similarities,
        mode,
        temperature,
    )

    neighbor_vectors = latlon_to_unit_sphere(
        train["latitudes"][indices],
        train["longitudes"][indices],
    )

    estimated_vector = np.sum(
        neighbor_vectors * weights[:, None],
        axis=0,
    )

    pred_lat, pred_lon = unit_sphere_to_latlon(
        estimated_vector
    )

    return float(pred_lat), float(pred_lon)


# ---------------------------------------------------------
# METRICS
# ---------------------------------------------------------

def calculate_metrics(errors):

    return {
        "mean_error_m": float(np.mean(errors)),
        "median_error_m": float(np.median(errors)),
        "p90_error_m": float(np.percentile(errors, 90)),
        "within_100m_pct": float(
            np.mean(errors <= 100) * 100
        ),
        "within_500m_pct": float(
            np.mean(errors <= 500) * 100
        ),
        "within_1km_pct": float(
            np.mean(errors <= 1000) * 100
        ),
        "within_5km_pct": float(
            np.mean(errors <= 5000) * 100
        ),
    }


# ---------------------------------------------------------
# EXPERIMENT
# ---------------------------------------------------------

def main():

    print("=" * 65)
    print("GELOCATE AI — STREETCLIP GEOGRAPHIC RETRIEVAL")
    print("=" * 65)

    train = load_index(TRAIN_PATH)
    val = load_index(VAL_PATH)

    print("\nTrain images:", len(train["image_ids"]))
    print("Validation images:", len(val["image_ids"]))
    print("Embedding dimension:", train["embeddings"].shape[1])

    if len(train["image_ids"]) < max(K_VALUES):
        raise ValueError("Not enough train images")

    check_independence(train, val)

    # Cosine similarity because vectors are normalized.
    similarity_matrix = (
        val["embeddings"] @ train["embeddings"].T
    )

    # Highest similarities first.
    neighbor_order = np.argsort(
        -similarity_matrix,
        axis=1,
    )[:, :max(K_VALUES)]

    print("\nSimilarity matrix:", similarity_matrix.shape)

    # Generate candidate configurations.
    configurations = []

    for k in K_VALUES:

        configurations.append({
            "k": k,
            "mode": "uniform",
            "temperature": None,
        })

        if k > 1:
            for temperature in TEMPERATURES:

                configurations.append({
                    "k": k,
                    "mode": "softmax",
                    "temperature": temperature,
                })

    metric_records = []
    prediction_records = {}

    true_latitudes = val["latitudes"]
    true_longitudes = val["longitudes"]

    # Top-1 city retrieval accuracy.
    top1_indices = neighbor_order[:, 0]

    top1_cities = train["cities"][top1_indices]

    top1_city_accuracy = float(
        np.mean(
            top1_cities.astype(str)
            == val["cities"].astype(str)
        )
    )

    print(
        "\nNearest-neighbor city accuracy:",
        round(top1_city_accuracy * 100, 2),
        "%",
    )

    # -----------------------------------------------------
    # Evaluate each configuration.
    # -----------------------------------------------------

    for config in configurations:

        k = config["k"]
        mode = config["mode"]
        temperature = config["temperature"]

        errors = []
        predictions = []

        for i in range(len(val["image_ids"])):

            indices = neighbor_order[i]

            pred_lat, pred_lon = predict_location(
                neighbor_indices=indices,
                similarity_row=similarity_matrix[i],
                train=train,
                k=k,
                mode=mode,
                temperature=temperature,
            )

            error = haversine_m(
                true_latitudes[i],
                true_longitudes[i],
                pred_lat,
                pred_lon,
            )

            errors.append(float(error))

            predictions.append({
                "image_id": str(val["image_ids"][i]),
                "true_city": str(val["cities"][i]),
                "predicted_latitude": pred_lat,
                "predicted_longitude": pred_lon,
                "true_latitude": float(true_latitudes[i]),
                "true_longitude": float(true_longitudes[i]),
                "error_m": float(error),
            })

        errors = np.asarray(errors)

        metrics = calculate_metrics(errors)

        record = {
            "k": k,
            "weighting": mode,
            "temperature": temperature,
            "top1_city_accuracy_pct": top1_city_accuracy * 100,
            **metrics,
        }

        metric_records.append(record)

        config_name = (
            f"k{k}_{mode}_"
            f"{temperature if temperature is not None else 'none'}"
        )

        prediction_records[config_name] = predictions

        print(
            f"K={k:2d} | {mode:7s} | "
            f"median={metrics['median_error_m']:8.1f} m | "
            f"mean={metrics['mean_error_m']:8.1f} m | "
            f"within 1km={metrics['within_1km_pct']:5.1f}%"
        )

    # -----------------------------------------------------
    # Select best configuration on validation.
    # -----------------------------------------------------

    metrics_df = pd.DataFrame(metric_records)

    metrics_df = metrics_df.sort_values(
        ["median_error_m", "mean_error_m"]
    ).reset_index(drop=True)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics_path = (
        OUTPUT_DIR / "validation_retrieval_metrics.csv"
    )

    metrics_df.to_csv(
        metrics_path,
        index=False,
        encoding="utf-8-sig",
    )

    best = metrics_df.iloc[0]

    best_k = int(best["k"])
    best_mode = str(best["weighting"])

    best_temperature = (
        None
        if pd.isna(best["temperature"])
        else float(best["temperature"])
    )

    best_name = (
        f"k{best_k}_{best_mode}_"
        f"{best_temperature if best_temperature is not None else 'none'}"
    )

    best_predictions = pd.DataFrame(
        prediction_records[best_name]
    )

    # Add nearest retrieved image information.
    nearest_rows = []

    for i in range(len(val["image_ids"])):

        nearest_idx = neighbor_order[i, 0]

        nearest_rows.append({
            "nearest_image_id": str(
                train["image_ids"][nearest_idx]
            ),
            "nearest_city": str(
                train["cities"][nearest_idx]
            ),
            "nearest_similarity": float(
                similarity_matrix[i, nearest_idx]
            ),
        })

    nearest_df = pd.DataFrame(nearest_rows)

    best_predictions = pd.concat(
        [best_predictions, nearest_df],
        axis=1,
    )

    best_predictions["k"] = best_k
    best_predictions["weighting"] = best_mode
    best_predictions["temperature"] = best_temperature

    best_predictions["true_grid_cell"] = val["grid_cells"]
    best_predictions["true_spatial_block"] = val["spatial_blocks"]

    predictions_path = (
        OUTPUT_DIR / "validation_best_predictions.csv"
    )

    best_predictions.to_csv(
        predictions_path,
        index=False,
        encoding="utf-8-sig",
    )

    # Breakdown by city using selected configuration.
    city_records = []

    for city, group in best_predictions.groupby("true_city"):

        city_metrics = calculate_metrics(
            group["error_m"].to_numpy()
        )

        city_records.append({
            "city": city,
            "images": len(group),
            **city_metrics,
        })

    city_df = pd.DataFrame(city_records)

    city_path = (
        OUTPUT_DIR / "validation_best_by_city.csv"
    )

    city_df.to_csv(
        city_path,
        index=False,
        encoding="utf-8-sig",
    )

    summary = {
        "model": "geolocal/StreetCLIP",
        "retrieval_method": "cosine_similarity",
        "coordinate_estimation": "weighted_spherical_centroid",
        "train_images": len(train["image_ids"]),
        "validation_images": len(val["image_ids"]),
        "embedding_dimension": 768,
        "nearest_neighbor_city_accuracy_pct": (
            top1_city_accuracy * 100
        ),
        "best_configuration": {
            "k": best_k,
            "weighting": best_mode,
            "temperature": best_temperature,
        },
        "best_metrics": {
            key: float(best[key])
            for key in [
                "mean_error_m",
                "median_error_m",
                "p90_error_m",
                "within_100m_pct",
                "within_500m_pct",
                "within_1km_pct",
                "within_5km_pct",
            ]
        },
    }

    summary_path = (
        OUTPUT_DIR / "validation_retrieval_summary.json"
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
    print("BEST VALIDATION CONFIGURATION")
    print("=" * 65)

    print("K:", best_k)
    print("Weighting:", best_mode)
    print("Temperature:", best_temperature)

    print("\nGeographic errors:")

    for key, value in summary["best_metrics"].items():
        print(f"  {key}: {value:.2f}")

    print("\nBest configuration by city:")
    print(city_df.to_string(index=False))

    print("\nSaved:")
    print(metrics_path)
    print(predictions_path)
    print(city_path)
    print(summary_path)

    print("\n[SUCCESS] RETRIEVAL VALIDATION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
