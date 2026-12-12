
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

OUTPUT_DIR = INDEX_DIR / "coverage_diagnostics"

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
        raise ValueError("Unexpected embedding dimension")

    if not np.isfinite(result["embeddings"]).all():
        raise ValueError("Invalid embeddings")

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

        train_values = set(
            train[field].astype(str)
        )

        val_values = set(
            val[field].astype(str)
        )

        shared = train_values & val_values

        print(f"  Shared {field}: {len(shared)}")

        if shared:
            raise ValueError(
                f"Data leakage detected: {field}"
            )

    print("[SUCCESS] No data leakage")


def haversine_to_many(
    query_lat,
    query_lon,
    candidate_lats,
    candidate_lons,
):

    query_lat = np.radians(query_lat)
    query_lon = np.radians(query_lon)

    candidate_lats = np.radians(candidate_lats)
    candidate_lons = np.radians(candidate_lons)

    dlat = candidate_lats - query_lat
    dlon = candidate_lons - query_lon

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(query_lat)
        * np.cos(candidate_lats)
        * np.sin(dlon / 2) ** 2
    )

    a = np.clip(a, 0, 1)

    return (
        2
        * EARTH_RADIUS_M
        * np.arcsin(np.sqrt(a))
    )


def calculate_metrics(values):

    values = np.asarray(values, dtype=float)

    return {
        "images": int(len(values)),
        "mean_m": float(np.mean(values)),
        "median_m": float(np.median(values)),
        "p90_m": float(np.percentile(values, 90)),
        "within_100m_pct": float(
            np.mean(values <= 100) * 100
        ),
        "within_500m_pct": float(
            np.mean(values <= 500) * 100
        ),
        "within_1km_pct": float(
            np.mean(values <= 1000) * 100
        ),
        "within_5km_pct": float(
            np.mean(values <= 5000) * 100
        ),
    }


def main():

    print("=" * 65)
    print("GELOCATE AI — GEOGRAPHIC COVERAGE DIAGNOSTIC")
    print("=" * 65)

    train = load_index(TRAIN_PATH)
    val = load_index(VAL_PATH)

    print("\nTrain images:", len(train["image_ids"]))
    print("Validation images:", len(val["image_ids"]))

    check_leakage(train, val)

    train_cities = train["cities"].astype(str)
    val_cities = val["cities"].astype(str)

    # Similarity between all validation and train images.
    similarity = (
        val["embeddings"]
        @ train["embeddings"].T
    )

    records = []

    for i in range(len(val["image_ids"])):

        true_city = val_cities[i]

        true_lat = float(val["latitudes"][i])
        true_lon = float(val["longitudes"][i])

        # --------------------------------------------------
        # A. GPS-nearest photo inside the true city.
        # This is an oracle coverage reference, not a
        # deployable prediction method.
        # --------------------------------------------------

        same_city_indices = np.where(
            train_cities == true_city
        )[0]

        if len(same_city_indices) == 0:
            raise ValueError(
                f"No training images for {true_city}"
            )

        same_city_distances = haversine_to_many(
            true_lat,
            true_lon,
            train["latitudes"][same_city_indices],
            train["longitudes"][same_city_indices],
        )

        local_gps_position = int(
            np.argmin(same_city_distances)
        )

        gps_nearest_idx = int(
            same_city_indices[local_gps_position]
        )

        gps_nearest_distance = float(
            same_city_distances[local_gps_position]
        )

        # --------------------------------------------------
        # B. Visually nearest photo inside the true city.
        # This assumes the city is already known.
        # --------------------------------------------------

        local_visual_position = int(
            np.argmax(
                similarity[i, same_city_indices]
            )
        )

        visual_same_idx = int(
            same_city_indices[local_visual_position]
        )

        visual_same_distance = float(
            haversine_to_many(
                true_lat,
                true_lon,
                np.array([
                    train["latitudes"][visual_same_idx]
                ]),
                np.array([
                    train["longitudes"][visual_same_idx]
                ]),
            )[0]
        )

        # --------------------------------------------------
        # C. Globally nearest visual photo.
        # City is not known.
        # --------------------------------------------------

        global_visual_idx = int(
            np.argmax(similarity[i])
        )

        global_visual_distance = float(
            haversine_to_many(
                true_lat,
                true_lon,
                np.array([
                    train["latitudes"][global_visual_idx]
                ]),
                np.array([
                    train["longitudes"][global_visual_idx]
                ]),
            )[0]
        )

        records.append({
            "image_id": str(val["image_ids"][i]),
            "true_city": true_city,

            "gps_nearest_image_id": str(
                train["image_ids"][gps_nearest_idx]
            ),
            "gps_nearest_distance_m": gps_nearest_distance,

            "visual_nearest_same_city_id": str(
                train["image_ids"][visual_same_idx]
            ),
            "visual_nearest_same_city_similarity": float(
                similarity[i, visual_same_idx]
            ),
            "visual_nearest_same_city_error_m": (
                visual_same_distance
            ),

            "global_visual_nearest_id": str(
                train["image_ids"][global_visual_idx]
            ),
            "global_visual_nearest_city": str(
                train_cities[global_visual_idx]
            ),
            "global_visual_nearest_error_m": (
                global_visual_distance
            ),
        })

    results = pd.DataFrame(records)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = (
        OUTPUT_DIR / "geographic_coverage_predictions.csv"
    )

    results.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    columns = {
        "GPS-nearest in true city": (
            "gps_nearest_distance_m"
        ),
        "Visual-nearest in true city": (
            "visual_nearest_same_city_error_m"
        ),
        "Global visual-nearest": (
            "global_visual_nearest_error_m"
        ),
    }

    summary = {
        "train_images": len(train["image_ids"]),
        "validation_images": len(val["image_ids"]),
        "overall": {},
        "by_city": {},
    }

    print("\nOVERALL GEOGRAPHIC DISTANCE")
    print("-" * 65)

    for name, column in columns.items():

        metrics = calculate_metrics(
            results[column]
        )

        summary["overall"][name] = metrics

        print(f"\n{name}")

        for key, value in metrics.items():
            print(f"  {key}: {value:.2f}")

    print("\nRESULTS BY CITY")
    print("-" * 65)

    for city, group in results.groupby("true_city"):

        print(f"\n{city}")

        summary["by_city"][city] = {}

        for name, column in columns.items():

            metrics = calculate_metrics(
                group[column]
            )

            summary["by_city"][city][name] = metrics

            print(
                f"  {name}: "
                f"median={metrics['median_m']:.1f} m, "
                f"mean={metrics['mean_m']:.1f} m, "
                f"within 1km={metrics['within_1km_pct']:.2f}%"
            )

    summary_path = (
        OUTPUT_DIR / "geographic_coverage_summary.json"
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
    print(csv_path)
    print(summary_path)

    print("\n[SUCCESS] COVERAGE DIAGNOSTICS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
