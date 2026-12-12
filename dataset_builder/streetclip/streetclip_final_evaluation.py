
import json

import numpy as np
import pandas as pd


from dataset_builder._paths import PROJECT_ROOT as ROOT

INDEX_DIR = (
    ROOT / "data" / "dataset"
    / "experiments" / "streetclip_retrieval"
)

TRAIN_PATH = INDEX_DIR / "train_flat_embeddings.npz"
TEST_PATH = INDEX_DIR / "test_flat_embeddings.npz"

OUTPUT_DIR = INDEX_DIR / "final_evaluation"

# Frozen parameters selected on Validation.
CITY_K = 10
LOCATION_K = 10
TEMPERATURE = 0.05

EARTH_RADIUS_M = 6_371_008.8


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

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
        raise ValueError("Invalid embedding values")

    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError("Embeddings are not normalized")

    if len(set(result["image_ids"].astype(str))) != len(
        result["image_ids"]
    ):
        raise ValueError("Duplicate image IDs")

    return result


# --------------------------------------------------
# DATA LEAKAGE CHECK
# --------------------------------------------------

def check_independence(train, test):

    fields = [
        "image_ids",
        "sequence_ids",
        "spatial_blocks",
        "grid_cells",
    ]

    print("\nINDEPENDENCE CHECK")
    print("-" * 65)

    for field in fields:

        first = set(train[field].astype(str))
        second = set(test[field].astype(str))

        shared = first & second

        print(f"Shared {field}: {len(shared)}")

        if shared:
            raise ValueError(
                f"Data leakage detected: {field}"
            )

    print("[SUCCESS] No data leakage")


# --------------------------------------------------
# SEQUENCE-AWARE RANKING
# --------------------------------------------------

def unique_sequence_ranking(
    similarities,
    sequence_ids,
):
    """
    Rank images by similarity.
    Keep only the best image from each sequence.
    """

    order = np.argsort(
        -similarities,
        kind="stable",
    )

    seen = set()
    representatives = []

    for index in order:

        sequence_id = str(sequence_ids[index])

        if sequence_id in seen:
            continue

        seen.add(sequence_id)
        representatives.append(int(index))

    return np.asarray(
        representatives,
        dtype=int,
    )


# --------------------------------------------------
# CITY PREDICTION
# --------------------------------------------------

def predict_city(
    ranking,
    train_cities,
):

    selected = ranking[:CITY_K]

    city_counts = {}

    for index in selected:

        city = str(train_cities[index])

        city_counts[city] = (
            city_counts.get(city, 0) + 1
        )

    # Uniform vote. If tied, the city whose
    # representative appears first wins.
    predicted_city = max(
        city_counts,
        key=city_counts.get,
    )

    city_scores = {
        city: count / len(selected)
        for city, count in city_counts.items()
    }

    return predicted_city, city_scores


# --------------------------------------------------
# COORDINATE PREDICTION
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
        raise ValueError("Invalid spherical centroid")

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


def predict_coordinates(
    ranking,
    similarities,
    train,
    predicted_city,
):

    # Restrict the search to the automatically
    # predicted city.
    eligible = ranking[
        train["cities"][ranking].astype(str)
        == predicted_city
    ]

    if len(eligible) == 0:
        raise ValueError(
            f"No candidates for {predicted_city}"
        )

    selected = eligible[:LOCATION_K]

    scores = similarities[selected]

    logits = (
        scores - scores.max()
    ) / TEMPERATURE

    weights = np.exp(logits)
    weights /= weights.sum()

    latitude, longitude = spherical_centroid(
        train["latitudes"][selected],
        train["longitudes"][selected],
        weights,
    )

    return latitude, longitude, selected, weights


# --------------------------------------------------
# DISTANCE AND METRICS
# --------------------------------------------------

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


def calculate_metrics(errors):

    errors = np.asarray(errors, dtype=float)

    return {
        "images": int(len(errors)),
        "mean_error_m": float(errors.mean()),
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


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def main():

    print("=" * 65)
    print("GELOCATE AI — FINAL STREETCLIP EVALUATION")
    print("=" * 65)

    print("\nFrozen parameters:")
    print("  City K:", CITY_K)
    print("  City weighting: uniform")
    print("  Location K:", LOCATION_K)
    print("  Location weighting: softmax")
    print("  Temperature:", TEMPERATURE)

    train = load_index(TRAIN_PATH)
    test = load_index(TEST_PATH)

    print("\nTrain images:", len(train["image_ids"]))
    print("Test images:", len(test["image_ids"]))

    print(
        "Train sequences:",
        len(set(train["sequence_ids"].astype(str)))
    )

    print(
        "Test sequences:",
        len(set(test["sequence_ids"].astype(str)))
    )

    check_independence(train, test)

    # Cosine similarity.
    similarity_matrix = (
        test["embeddings"]
        @ train["embeddings"].T
    )

    train_cities = train["cities"].astype(str)
    test_cities = test["cities"].astype(str)

    records = []

    for i in range(len(test["image_ids"])):

        ranking = unique_sequence_ranking(
            similarity_matrix[i],
            train["sequence_ids"],
        )

        similarities = similarity_matrix[i]

        predicted_city, city_scores = predict_city(
            ranking,
            train_cities,
        )

        pred_lat, pred_lon, selected, weights = (
            predict_coordinates(
                ranking,
                similarities,
                train,
                predicted_city,
            )
        )

        true_city = str(test_cities[i])

        true_lat = float(test["latitudes"][i])
        true_lon = float(test["longitudes"][i])

        error = haversine_m(
            true_lat,
            true_lon,
            pred_lat,
            pred_lon,
        )

        selected_ids = [
            str(train["image_ids"][index])
            for index in selected
        ]

        selected_sequences = [
            str(train["sequence_ids"][index])
            for index in selected
        ]

        records.append({
            "image_id": str(test["image_ids"][i]),
            "true_city": true_city,
            "predicted_city": predicted_city,
            "city_correct": predicted_city == true_city,

            "true_latitude": true_lat,
            "true_longitude": true_lon,

            "predicted_latitude": pred_lat,
            "predicted_longitude": pred_lon,

            "error_m": error,

            "city_score_minsk": city_scores.get(
                "Minsk", 0.0
            ),
            "city_score_grodno": city_scores.get(
                "Grodno", 0.0
            ),

            "selected_train_image_ids": json.dumps(
                selected_ids
            ),
            "selected_train_sequence_ids": json.dumps(
                selected_sequences
            ),
            "selected_weights": json.dumps(
                weights.tolist()
            ),
        })

        if (i + 1) % 25 == 0:
            print(
                f"Evaluated {i + 1}/{len(test['image_ids'])}"
            )

    results = pd.DataFrame(records)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions_path = (
        OUTPUT_DIR / "final_test_predictions.csv"
    )

    results.to_csv(
        predictions_path,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------
    # OVERALL METRICS
    # --------------------------------------------------

    overall = calculate_metrics(
        results["error_m"]
    )

    city_accuracy = float(
        results["city_correct"].mean()
    )

    per_city_accuracy = (
        results.groupby("true_city")["city_correct"]
        .mean()
    )

    balanced_accuracy = float(
        per_city_accuracy.mean()
    )

    correct_city = results[
        results["city_correct"]
    ]

    incorrect_city = results[
        ~results["city_correct"]
    ]

    # --------------------------------------------------
    # PER-CITY METRICS
    # --------------------------------------------------

    city_records = []

    for city, group in results.groupby("true_city"):

        city_metrics = calculate_metrics(
            group["error_m"]
        )

        city_records.append({
            "city": city,
            "city_accuracy_pct": float(
                group["city_correct"].mean() * 100
            ),
            **city_metrics,
        })

    per_city = pd.DataFrame(city_records)

    # --------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------

    confusion = pd.crosstab(
        results["true_city"],
        results["predicted_city"],
    )

    confusion_path = (
        OUTPUT_DIR / "final_test_confusion_matrix.csv"
    )

    confusion.to_csv(
        confusion_path,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    summary = {
        "model": "geolocal/StreetCLIP",
        "method": "sequence_aware_hierarchical_retrieval",

        "parameters": {
            "city_k": CITY_K,
            "city_weighting": "uniform",
            "location_k": LOCATION_K,
            "location_weighting": "softmax",
            "temperature": TEMPERATURE,
        },

        "train_images": len(train["image_ids"]),
        "test_images": len(test["image_ids"]),

        "city_accuracy_pct": city_accuracy * 100,
        "balanced_city_accuracy_pct": (
            balanced_accuracy * 100
        ),

        "overall_geographic_metrics": overall,

        "city_correct_metrics": (
            calculate_metrics(correct_city["error_m"])
            if not correct_city.empty
            else None
        ),

        "city_incorrect_images": len(incorrect_city),

        "per_city": per_city.to_dict(
            orient="records"
        ),

        "confusion_matrix": confusion.to_dict(),

        "evaluation_note": (
            "Parameters were frozen using validation data. "
            "Test results were not used for parameter selection."
        ),
    }

    summary_path = (
        OUTPUT_DIR / "final_test_summary.json"
    )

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

    # Worst predictions for later inspection.
    worst = results.sort_values(
        "error_m",
        ascending=False,
    ).head(20)

    worst_path = (
        OUTPUT_DIR / "top_20_test_errors.csv"
    )

    worst.to_csv(
        worst_path,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------
    # REPORT
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("FINAL TEST RESULTS")
    print("=" * 65)

    print("\nCity Accuracy:")
    print(f"{city_accuracy * 100:.2f}%")

    print("Balanced City Accuracy:")
    print(f"{balanced_accuracy * 100:.2f}%")

    print("\nGeographic errors:")

    for key, value in overall.items():
        print(f"  {key}: {value:.2f}")

    print("\nCorrectly classified cities:")
    if not correct_city.empty:
        print(
            "  Median error:",
            round(correct_city["error_m"].median(), 2),
            "m",
        )

    print("\nIncorrectly classified cities:")
    if not incorrect_city.empty:
        print(
            "  Images:",
            len(incorrect_city),
        )

        print(
            "  Median error:",
            round(incorrect_city["error_m"].median(), 2),
            "m",
        )

    print("\nRESULTS BY CITY")
    print(per_city.round(2).to_string(index=False))

    print("\nCONFUSION MATRIX")
    print(confusion.to_string())

    print("\nSaved:")
    print(predictions_path)
    print(summary_path)
    print(confusion_path)
    print(worst_path)

    print("\n[SUCCESS] FINAL TEST EVALUATION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
