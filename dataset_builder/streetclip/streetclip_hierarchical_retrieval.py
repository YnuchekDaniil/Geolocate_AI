
import numpy as np
import pandas as pd
import json

from dataset_builder._paths import PROJECT_ROOT as ROOT

INDEX_DIR = (
    ROOT / "data" / "dataset"
    / "experiments" / "streetclip_retrieval"
)

TRAIN_PATH = INDEX_DIR / "train_flat_embeddings.npz"
VAL_PATH = INDEX_DIR / "val_flat_embeddings.npz"

OUTPUT_DIR = INDEX_DIR / "hierarchical_results"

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

    if result["embeddings"].shape[1] != 768:
        raise ValueError("Invalid embedding dimension")

    norms = np.linalg.norm(result["embeddings"], axis=1)

    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError("Embeddings are not normalized")

    return result


def check_leakage(train, val):

    for field in [
        "image_ids",
        "sequence_ids",
        "spatial_blocks",
        "grid_cells",
    ]:

        shared = (
            set(train[field].astype(str))
            & set(val[field].astype(str))
        )

        print(f"Shared {field}: {len(shared)}")

        if shared:
            raise ValueError(
                f"Data leakage: {field}"
            )


def get_weights(similarities, mode):

    if mode == "uniform":
        return np.ones(len(similarities)) / len(similarities)

    if mode == "softmax_005":
        logits = (
            similarities - similarities.max()
        ) / 0.05

        weights = np.exp(logits)

        return weights / weights.sum()

    raise ValueError(mode)


def spherical_coordinates(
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
        raise ValueError("Invalid spherical centroid")

    center /= norm

    latitude = np.degrees(
        np.arcsin(np.clip(center[2], -1, 1))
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
        * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    )


def predict_city(
    similarity,
    train_cities,
    city_k,
    weighting,
):

    order = np.argsort(-similarity)[:city_k]

    weights = get_weights(
        similarity[order],
        weighting,
    )

    scores = {}

    for index, weight in zip(order, weights):

        city = str(train_cities[index])

        scores[city] = (
            scores.get(city, 0.0) + float(weight)
        )

    predicted_city = max(
        scores,
        key=scores.get,
    )

    return predicted_city, scores


def predict_coordinates(
    similarity,
    train,
    predicted_city,
    location_k,
    weighting,
):

    city_indices = np.where(
        train["cities"].astype(str) == predicted_city
    )[0]

    if len(city_indices) == 0:
        raise ValueError(
            f"No training images for {predicted_city}"
        )

    order = city_indices[
        np.argsort(-similarity[city_indices])
    ]

    selected = order[:location_k]

    weights = get_weights(
        similarity[selected],
        weighting,
    )

    lat, lon = spherical_coordinates(
        train["latitudes"][selected],
        train["longitudes"][selected],
        weights,
    )

    return lat, lon


def metrics(errors):

    errors = np.asarray(errors)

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


def main():

    print("=" * 65)
    print("GELOCATE AI — HIERARCHICAL RETRIEVAL")
    print("=" * 65)

    train = load_index(TRAIN_PATH)
    val = load_index(VAL_PATH)

    print("\nTrain:", len(train["image_ids"]))
    print("Validation:", len(val["image_ids"]))

    print("\nINDEPENDENCE CHECK")
    check_leakage(train, val)
    print("[SUCCESS] No leakage")

    similarities = (
        val["embeddings"]
        @ train["embeddings"].T
    )

    train_cities = train["cities"].astype(str)
    val_cities = val["cities"].astype(str)

    configurations = []

    for city_k in CITY_K_VALUES:
        for city_weighting in WEIGHTING_MODES:
            for location_k in LOCATION_K_VALUES:
                for location_weighting in WEIGHTING_MODES:

                    configurations.append({
                        "city_k": city_k,
                        "city_weighting": city_weighting,
                        "location_k": location_k,
                        "location_weighting": location_weighting,
                    })

    metric_records = []
    best_predictions = {}

    for config_number, config in enumerate(
        configurations, start=1
    ):

        records = []

        for i in range(len(val["image_ids"])):

            predicted_city, city_scores = predict_city(
                similarities[i],
                train_cities,
                config["city_k"],
                config["city_weighting"],
            )

            pred_lat, pred_lon = predict_coordinates(
                similarities[i],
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
                "true_latitude": float(val["latitudes"][i]),
                "true_longitude": float(val["longitudes"][i]),
                "error_m": error,
                "city_score_minsk": city_scores.get("Minsk", 0.0),
                "city_score_grodno": city_scores.get("Grodno", 0.0),
            })

        prediction_df = pd.DataFrame(records)

        errors = prediction_df["error_m"].to_numpy()

        per_city_accuracy = (
            prediction_df.groupby("true_city")["city_correct"]
            .mean()
        )

        balanced_accuracy = float(
            per_city_accuracy.mean()
        )

        record = {
            **config,
            "city_accuracy_pct": float(
                prediction_df["city_correct"].mean() * 100
            ),
            "balanced_city_accuracy_pct": (
                balanced_accuracy * 100
            ),
            **metrics(errors),
        }

        metric_records.append(record)

        name = (
            f"cityK{config['city_k']}_"
            f"{config['city_weighting']}_"
            f"locK{config['location_k']}_"
            f"{config['location_weighting']}"
        )

        best_predictions[name] = prediction_df

        print(
            f"[{config_number}/{len(configurations)}] "
            f"CityK={config['city_k']:2d} "
            f"LocK={config['location_k']:2d} "
            f"{config['city_weighting']:12s} "
            f"{config['location_weighting']:12s} "
            f"CityAcc={record['city_accuracy_pct']:5.1f}% "
            f"Median={record['median_error_m']:8.1f}m"
        )

    metrics_df = pd.DataFrame(metric_records)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics_df = metrics_df.sort_values(
        ["median_error_m", "mean_error_m"]
    ).reset_index(drop=True)

    metrics_path = OUTPUT_DIR / "hierarchical_metrics.csv"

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

    predictions = best_predictions[best_name]

    predictions_path = (
        OUTPUT_DIR / "best_validation_predictions.csv"
    )

    predictions.to_csv(
        predictions_path,
        index=False,
        encoding="utf-8-sig",
    )

    per_city = (
        predictions.groupby("true_city")
        .agg(
            images=("image_id", "count"),
            city_accuracy=("city_correct", "mean"),
            median_error_m=("error_m", "median"),
            mean_error_m=("error_m", "mean"),
        )
        .reset_index()
    )

    city_path = OUTPUT_DIR / "best_validation_by_city.csv"

    per_city.to_csv(
        city_path,
        index=False,
        encoding="utf-8-sig",
    )

    summary = {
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
                "mean_error_m",
                "median_error_m",
                "p90_error_m",
                "within_500m_pct",
                "within_1km_pct",
                "within_5km_pct",
            ]
        },
    }

    summary_path = OUTPUT_DIR / "hierarchical_summary.json"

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
    print("BEST HIERARCHICAL CONFIGURATION")
    print("=" * 65)

    print(summary["best_configuration"])

    for key, value in summary["metrics"].items():
        print(f"{key}: {value:.2f}")

    print("\nRESULTS BY CITY")
    print(per_city.round(2).to_string(index=False))

    print("\nSaved:")
    print(metrics_path)
    print(predictions_path)
    print(city_path)
    print(summary_path)

    print("\n[SUCCESS] HIERARCHICAL RETRIEVAL COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
