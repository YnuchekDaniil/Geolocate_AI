
import json

import numpy as np
import pandas as pd


from dataset_builder._paths import PROJECT_ROOT as ROOT

INDEX_DIR = (
    ROOT / "data" / "dataset"
    / "experiments" / "streetclip_retrieval"
)

TRAIN_PATH = INDEX_DIR / "train_flat_embeddings.npz"
VAL_PATH = INDEX_DIR / "val_flat_embeddings.npz"

OUTPUT_DIR = INDEX_DIR / "sequence_retrieval"

CITY_K_VALUES = [1, 3, 5, 10, 20]
LOCATION_K_VALUES = [1, 3, 5, 10]

WEIGHTING_MODES = ["uniform", "softmax_005"]

EARTH_RADIUS_M = 6_371_008.8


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

    for key in required:
        if key not in result:
            raise ValueError(f"Missing field: {key}")

    embeddings = result["embeddings"]

    if embeddings.ndim != 2 or embeddings.shape[1] != 768:
        raise ValueError(
            f"Invalid embedding shape: {embeddings.shape}"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Non-finite embeddings")

    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError("Embeddings are not normalized")

    if len(set(result["image_ids"].astype(str))) != len(
        result["image_ids"]
    ):
        raise ValueError("Duplicate image IDs")

    return result


def check_leakage(train, val):

    fields = [
        "image_ids",
        "sequence_ids",
        "spatial_blocks",
        "grid_cells",
    ]

    print("\nINDEPENDENCE CHECK")

    for field in fields:

        first = set(train[field].astype(str))
        second = set(val[field].astype(str))

        shared = first & second

        print(f"  Shared {field}: {len(shared)}")

        if shared:
            raise ValueError(
                f"Data leakage: {field}"
            )

    print("[SUCCESS] No leakage detected")


# --------------------------------------------------
# SEQUENCE-AWARE RANKING
# --------------------------------------------------

def unique_sequence_ranking(
    similarities,
    train_sequence_ids,
):
    """
    Rank all train images by similarity.
    Keep only the best matching image per sequence.
    """

    order = np.argsort(-similarities)

    seen_sequences = set()
    representatives = []

    for index in order:

        sequence_id = str(
            train_sequence_ids[index]
        )

        if sequence_id in seen_sequences:
            continue

        seen_sequences.add(sequence_id)
        representatives.append(int(index))

    return np.asarray(
        representatives,
        dtype=int,
    )


# --------------------------------------------------
# WEIGHTS
# --------------------------------------------------

def calculate_weights(similarities, mode):

    if mode == "uniform":
        return np.ones(
            len(similarities),
            dtype=np.float64,
        ) / len(similarities)

    if mode == "softmax_005":

        logits = (
            similarities - np.max(similarities)
        ) / 0.05

        weights = np.exp(logits)

        return weights / weights.sum()

    raise ValueError(
        f"Unknown weighting mode: {mode}"
    )


# --------------------------------------------------
# GEOGRAPHIC COORDINATES
# --------------------------------------------------

def spherical_centroid(
    latitudes,
    longitudes,
    weights,
):

    lat = np.radians(latitudes)
    lon = np.radians(longitudes)

    vectors = np.column_stack([
        np.cos(lat) * np.cos(lon),
        np.cos(lat) * np.sin(lon),
        np.sin(lat),
    ])

    center = np.average(
        vectors,
        axis=0,
        weights=weights,
    )

    norm = np.linalg.norm(center)

    if norm < 1e-12:
        raise ValueError("Invalid geographic centroid")

    center /= norm

    latitude = np.degrees(
        np.arcsin(
            np.clip(center[2], -1, 1)
        )
    )

    longitude = np.degrees(
        np.arctan2(center[1], center[0])
    )

    return float(latitude), float(longitude)


def haversine_m(lat1, lon1, lat2, lon2):

    lat1, lon1, lat2, lon2 = np.radians(
        [lat1, lon1, lat2, lon2]
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    return float(
        2 * EARTH_RADIUS_M
        * np.arcsin(
            np.sqrt(np.clip(a, 0, 1))
        )
    )


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

def predict_city(
    ranked_indices,
    similarities,
    train,
    city_k,
    weighting,
):

    selected = ranked_indices[:city_k]

    weights = calculate_weights(
        similarities[selected],
        weighting,
    )

    scores = {}

    for index, weight in zip(selected, weights):

        city = str(train["cities"][index])

        scores[city] = (
            scores.get(city, 0.0) + float(weight)
        )

    predicted_city = max(
        scores,
        key=scores.get,
    )

    return predicted_city, scores


def predict_coordinates(
    ranked_indices,
    similarities,
    train,
    predicted_city,
    location_k,
    weighting,
):

    # Filter the sequence representatives by
    # the automatically predicted city.
    eligible = ranked_indices[
        train["cities"][ranked_indices].astype(str)
        == predicted_city
    ]

    if len(eligible) == 0:
        raise ValueError(
            f"No train candidates for {predicted_city}"
        )

    selected = eligible[:location_k]

    weights = calculate_weights(
        similarities[selected],
        weighting,
    )

    latitude, longitude = spherical_centroid(
        train["latitudes"][selected],
        train["longitudes"][selected],
        weights,
    )

    return latitude, longitude, selected


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_metrics(errors):

    errors = np.asarray(
        errors,
        dtype=float,
    )

    return {
        "mean_error_m": float(errors.mean()),
        "median_error_m": float(np.median(errors)),
        "p90_error_m": float(np.percentile(errors, 90)),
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


# --------------------------------------------------
# MAIN EXPERIMENT
# --------------------------------------------------

def main():

    print("=" * 65)
    print("GELOCATE AI — SEQUENCE-AWARE RETRIEVAL")
    print("=" * 65)

    train = load_index(TRAIN_PATH)
    val = load_index(VAL_PATH)

    print("\nTrain images:", len(train["image_ids"]))
    print("Train sequences:", len(set(
        train["sequence_ids"].astype(str)
    )))

    print("Validation images:", len(val["image_ids"]))
    print("Validation sequences:", len(set(
        val["sequence_ids"].astype(str)
    )))

    check_leakage(train, val)

    train_sequences = train["sequence_ids"].astype(str)
    train_cities = train["cities"].astype(str)
    val_cities = val["cities"].astype(str)

    similarity_matrix = (
        val["embeddings"]
        @ train["embeddings"].T
    )

    # Precompute unique sequence representatives
    # for every validation image.
    ranked_candidates = []

    for i in range(len(val["image_ids"])):

        ranking = unique_sequence_ranking(
            similarity_matrix[i],
            train_sequences,
        )

        ranked_candidates.append(ranking)

    city_configs = [
        (k, weighting)
        for k in CITY_K_VALUES
        for weighting in WEIGHTING_MODES
    ]

    location_configs = [
        (k, weighting)
        for k in LOCATION_K_VALUES
        for weighting in WEIGHTING_MODES
    ]

    configurations = [
        {
            "city_k": city_k,
            "city_weighting": city_weighting,
            "location_k": location_k,
            "location_weighting": location_weighting,
        }
        for city_k, city_weighting in city_configs
        for location_k, location_weighting in location_configs
    ]

    metric_records = []
    saved_predictions = {}

    for config_number, config in enumerate(
        configurations,
        start=1,
    ):

        records = []

        for i, ranking in enumerate(ranked_candidates):

            similarities = similarity_matrix[i]

            predicted_city, city_scores = predict_city(
                ranking,
                similarities,
                train,
                config["city_k"],
                config["city_weighting"],
            )

            pred_lat, pred_lon, selected = predict_coordinates(
                ranking,
                similarities,
                train,
                predicted_city,
                config["location_k"],
                config["location_weighting"],
            )

            true_city = str(val_cities[i])

            error = haversine_m(
                val["latitudes"][i],
                val["longitudes"][i],
                pred_lat,
                pred_lon,
            )

            records.append({
                "image_id": str(val["image_ids"][i]),
                "true_city": true_city,
                "predicted_city": predicted_city,
                "city_correct": predicted_city == true_city,
                "predicted_latitude": pred_lat,
                "predicted_longitude": pred_lon,
                "error_m": error,
                "selected_sequence_count": len(selected),
                "selected_sequence_ids": json.dumps([
                    str(train_sequences[index])
                    for index in selected
                ]),
                "city_score_minsk": city_scores.get("Minsk", 0.0),
                "city_score_grodno": city_scores.get("Grodno", 0.0),
            })

        prediction_df = pd.DataFrame(records)

        errors = prediction_df["error_m"].to_numpy()

        per_city = (
            prediction_df.groupby("true_city")["city_correct"]
            .mean()
        )

        record = {
            **config,
            "city_accuracy_pct": float(
                prediction_df["city_correct"].mean() * 100
            ),
            "balanced_city_accuracy_pct": float(
                per_city.mean() * 100
            ),
            "correct_city_median_error_m": float(
                prediction_df.loc[
                    prediction_df["city_correct"],
                    "error_m",
                ].median()
            ),
            **calculate_metrics(errors),
        }

        metric_records.append(record)

        name = (
            f"cityK{config['city_k']}_"
            f"{config['city_weighting']}_"
            f"locK{config['location_k']}_"
            f"{config['location_weighting']}"
        )

        saved_predictions[name] = prediction_df

        print(
            f"[{config_number}/{len(configurations)}] "
            f"CityK={config['city_k']:2d} "
            f"LocK={config['location_k']:2d} "
            f"{config['city_weighting']:12s} "
            f"{config['location_weighting']:12s} "
            f"CityAcc={record['city_accuracy_pct']:5.1f}% "
            f"Median={record['median_error_m']:8.1f}m "
            f"CorrectCityMedian="
            f"{record['correct_city_median_error_m']:8.1f}m"
        )

    metrics_df = pd.DataFrame(metric_records)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics_df = metrics_df.sort_values(
        ["median_error_m", "mean_error_m"]
    ).reset_index(drop=True)

    metrics_path = OUTPUT_DIR / "sequence_metrics.csv"

    metrics_df.to_csv(
        metrics_path,
        index=False,
        encoding="utf-8-sig",
    )

    best = metrics_df.iloc[0]

    best_name = (
        f"cityK{int(best['city_k'])}_"
        f"{best['city_weighting']}_"
        f"locK{int(best['location_k'])}_"
        f"{best['location_weighting']}"
    )

    predictions = saved_predictions[best_name]

    predictions_path = (
        OUTPUT_DIR / "best_sequence_predictions.csv"
    )

    predictions.to_csv(
        predictions_path,
        index=False,
        encoding="utf-8-sig",
    )

    city_summary = (
        predictions.groupby("true_city")
        .agg(
            images=("image_id", "count"),
            city_accuracy=("city_correct", "mean"),
            median_error_m=("error_m", "median"),
            mean_error_m=("error_m", "mean"),
        )
        .reset_index()
    )

    city_path = (
        OUTPUT_DIR / "best_sequence_by_city.csv"
    )

    city_summary.to_csv(
        city_path,
        index=False,
        encoding="utf-8-sig",
    )

    summary = {
        "method": "sequence_deduplicated_retrieval",
        "train_images": len(train["image_ids"]),
        "train_sequences": len(set(train_sequences)),
        "validation_images": len(val["image_ids"]),
        "best_configuration": {
            "city_k": int(best["city_k"]),
            "city_weighting": str(best["city_weighting"]),
            "location_k": int(best["location_k"]),
            "location_weighting": str(best["location_weighting"]),
        },
        "metrics": {
            key: float(best[key])
            for key in [
                "city_accuracy_pct",
                "balanced_city_accuracy_pct",
                "correct_city_median_error_m",
                "mean_error_m",
                "median_error_m",
                "p90_error_m",
                "within_500m_pct",
                "within_1km_pct",
                "within_5km_pct",
            ]
        },
    }

    summary_path = OUTPUT_DIR / "sequence_summary.json"

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n" + "=" * 65)
    print("BEST SEQUENCE-AWARE CONFIGURATION")
    print("=" * 65)

    print(summary["best_configuration"])

    for key, value in summary["metrics"].items():
        print(f"{key}: {value:.2f}")

    print("\nRESULTS BY CITY")
    print(city_summary.round(2).to_string(index=False))

    print("\nSaved:")
    print(metrics_path)
    print(predictions_path)
    print(city_path)
    print(summary_path)

    print("\n[SUCCESS] SEQUENCE RETRIEVAL COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
