
import json

import numpy as np
import pandas as pd


from dataset_builder._paths import PROJECT_ROOT as ROOT

INDEX_DIR = (
    ROOT
    / "data"
    / "dataset"
    / "experiments"
    / "streetclip_retrieval"
)

TRAIN_PATH = INDEX_DIR / "train_flat_embeddings.npz"
VAL_PATH = INDEX_DIR / "val_flat_embeddings.npz"

OUTPUT_DIR = INDEX_DIR / "diagnostics"

K_VALUES = [1, 3, 5, 10]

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
        "cities",
        "latitudes",
        "longitudes",
        "embeddings",
    ]

    for key in required:
        if key not in result:
            raise ValueError(f"Missing field: {key}")

    if result["embeddings"].shape[1] != 768:
        raise ValueError("Unexpected embedding dimension")

    norms = np.linalg.norm(
        result["embeddings"],
        axis=1,
    )

    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError("Embeddings are not normalized")

    return result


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
        * np.arcsin(
            np.sqrt(np.clip(a, 0, 1))
        )
    )


def latlon_to_unit_sphere(lat, lon):

    lat = np.radians(lat)
    lon = np.radians(lon)

    return np.column_stack([
        np.cos(lat) * np.cos(lon),
        np.cos(lat) * np.sin(lon),
        np.sin(lat),
    ])


def unit_sphere_to_latlon(vector):

    vector = vector / np.linalg.norm(vector)

    lat = np.degrees(
        np.arcsin(
            np.clip(vector[2], -1, 1)
        )
    )

    lon = np.degrees(
        np.arctan2(vector[1], vector[0])
    )

    return float(lat), float(lon)


def estimate_location(
    train,
    neighbor_indices,
    k,
):

    indices = neighbor_indices[:k]

    coordinates = latlon_to_unit_sphere(
        train["latitudes"][indices],
        train["longitudes"][indices],
    )

    centroid = coordinates.mean(axis=0)

    return unit_sphere_to_latlon(centroid)


def error_metrics(errors):

    errors = np.asarray(errors, dtype=float)

    return {
        "images": int(len(errors)),
        "mean_m": float(np.mean(errors)),
        "median_m": float(np.median(errors)),
        "p90_m": float(np.percentile(errors, 90)),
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


def main():

    print("=" * 65)
    print("GELOCATE AI — RETRIEVAL DIAGNOSTICS")
    print("=" * 65)

    train = load_index(TRAIN_PATH)
    val = load_index(VAL_PATH)

    # Data leakage check
    for field in ["image_ids", "cities"]:
        pass

    similarity = (
        val["embeddings"]
        @ train["embeddings"].T
    )

    train_cities = train["cities"].astype(str)
    val_cities = val["cities"].astype(str)

    records = []

    for i in range(len(val["image_ids"])):

        true_city = val_cities[i]

        # A. Global nearest neighbor
        global_order = np.argsort(
            -similarity[i]
        )

        global_idx = int(global_order[0])

        global_city = train_cities[global_idx]

        global_lat = float(
            train["latitudes"][global_idx]
        )

        global_lon = float(
            train["longitudes"][global_idx]
        )

        global_error = haversine_m(
            val["latitudes"][i],
            val["longitudes"][i],
            global_lat,
            global_lon,
        )

        # B. Oracle city: candidates restricted
        # to the true city of the validation image.
        same_city_indices = np.where(
            train_cities == true_city
        )[0]

        same_city_order = same_city_indices[
            np.argsort(
                -similarity[i, same_city_indices]
            )
        ]

        record = {
            "image_id": str(val["image_ids"][i]),
            "true_city": true_city,
            "global_nearest_city": global_city,
            "global_city_correct": (
                global_city == true_city
            ),
            "global_similarity": float(
                similarity[i, global_idx]
            ),
            "global_error_m": float(global_error),
            "oracle_nearest_image_id": str(
                train["image_ids"][same_city_order[0]]
            ),
        }

        for k in K_VALUES:

            if len(same_city_order) < k:
                continue

            pred_lat, pred_lon = estimate_location(
                train,
                same_city_order,
                k,
            )

            oracle_error = haversine_m(
                val["latitudes"][i],
                val["longitudes"][i],
                pred_lat,
                pred_lon,
            )

            record[f"oracle_k{k}_error_m"] = float(
                oracle_error
            )

        records.append(record)

    results = pd.DataFrame(records)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_path = (
        OUTPUT_DIR / "retrieval_diagnostic_predictions.csv"
    )

    results.to_csv(
        results_path,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("\nGLOBAL NEAREST NEIGHBOR")
    print("-" * 65)

    global_city_accuracy = float(
        results["global_city_correct"].mean()
    )

    print(
        "Correct city:",
        round(global_city_accuracy * 100, 2),
        "%",
    )

    groups = {
        "All": results,
        "Correct city": results[
            results["global_city_correct"]
        ],
        "Wrong city": results[
            ~results["global_city_correct"]
        ],
    }

    summary = {
        "global_city_accuracy_pct": (
            global_city_accuracy * 100
        ),
        "groups": {},
        "oracle_city": {},
    }

    for name, group in groups.items():

        if group.empty:
            continue

        metrics = error_metrics(
            group["global_error_m"]
        )

        summary["groups"][name] = metrics

        print(f"\n{name}:")
        for key, value in metrics.items():
            print(f"  {key}: {value:.2f}")

    # Oracle city comparison
    print("\nORACLE CITY RETRIEVAL")
    print("-" * 65)

    for k in K_VALUES:

        column = f"oracle_k{k}_error_m"

        if column not in results:
            continue

        metrics = error_metrics(results[column])

        summary["oracle_city"][f"k{k}"] = metrics

        print(f"\nK={k}:")
        print(
            "  Median error:",
            round(metrics["median_m"], 1),
            "m",
        )
        print(
            "  Mean error:",
            round(metrics["mean_m"], 1),
            "m",
        )
        print(
            "  Within 1 km:",
            round(metrics["within_1km_pct"], 2),
            "%",
        )
        print(
            "  Within 5 km:",
            round(metrics["within_5km_pct"], 2),
            "%",
        )

    # City breakdown
    print("\nGLOBAL RESULTS BY CITY")
    print("-" * 65)

    for city, group in results.groupby("true_city"):

        print(f"\n{city}")

        metrics = error_metrics(
            group["global_error_m"]
        )

        print(
            "  Global median:",
            round(metrics["median_m"], 1),
            "m",
        )

        print(
            "  Global city accuracy:",
            round(
                group["global_city_correct"].mean() * 100,
                2,
            ),
            "%",
        )

        print(
            "  Oracle K=1 median:",
            round(
                group["oracle_k1_error_m"].median(),
                1,
            ),
            "m",
        )

    summary_path = (
        OUTPUT_DIR / "retrieval_diagnostic_summary.json"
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

    print("\nSaved:")
    print(results_path)
    print(summary_path)

    print("\n[SUCCESS] DIAGNOSTICS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
