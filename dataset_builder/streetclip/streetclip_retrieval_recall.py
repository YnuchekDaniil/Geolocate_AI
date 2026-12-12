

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

OUTPUT_DIR = INDEX_DIR / "recall_diagnostics"

K_VALUES = [1, 3, 5, 10, 20, 50, 100]
RADII_M = [500, 1000, 5000]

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
            f"Unexpected embedding shape: {embeddings.shape}"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Non-finite embeddings")

    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError("Embeddings are not normalized")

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
                f"Data leakage detected: {field}"
            )

    print("[SUCCESS] No leakage detected")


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


def evaluate_scope(
    similarity,
    distances,
    candidate_indices,
    scope_name,
    record,
):

    # Highest visual similarity first.
    order = candidate_indices[
        np.argsort(-similarity[candidate_indices])
    ]

    # Identify the physically nearest training photo.
    gps_nearest_idx = candidate_indices[
        np.argmin(distances[candidate_indices])
    ]

    rank_positions = np.empty(
        len(order),
        dtype=int,
    )

    rank_positions[np.arange(len(order))] = (
        np.arange(1, len(order) + 1)
    )

    gps_nearest_rank = int(
        np.where(order == gps_nearest_idx)[0][0] + 1
    )

    record[f"{scope_name}_gps_nearest_rank"] = (
        gps_nearest_rank
    )

    record[f"{scope_name}_gps_nearest_distance_m"] = (
        float(distances[gps_nearest_idx])
    )

    for k in K_VALUES:

        actual_k = min(k, len(order))

        top_indices = order[:actual_k]
        top_distances = distances[top_indices]

        # Closest geographic candidate found among
        # the visually retrieved top-K photos.
        best_distance = float(
            np.min(top_distances)
        )

        record[
            f"{scope_name}_top{k}_best_distance_m"
        ] = best_distance

        for radius in RADII_M:

            hit = bool(
                np.any(top_distances <= radius)
            )

            record[
                f"{scope_name}_top{k}_hit_{radius}m"
            ] = hit

    return record


def build_metrics(df):

    rows = []

    for scope in ["global", "oracle"]:

        for k in K_VALUES:

            distance_col = (
                f"{scope}_top{k}_best_distance_m"
            )

            if distance_col not in df.columns:
                continue

            distances = df[distance_col]

            row = {
                "scope": scope,
                "k": k,
                "images": len(df),
                "median_best_distance_m": float(
                    distances.median()
                ),
                "mean_best_distance_m": float(
                    distances.mean()
                ),
            }

            for radius in RADII_M:

                column = (
                    f"{scope}_top{k}_hit_{radius}m"
                )

                row[f"recall_{radius}m_pct"] = (
                    df[column].mean() * 100
                )

            rows.append(row)

    return pd.DataFrame(rows)


def main():

    print("=" * 65)
    print("GELOCATE AI — STREETCLIP RECALL@K")
    print("=" * 65)

    train = load_index(TRAIN_PATH)
    val = load_index(VAL_PATH)

    print("\nTrain images:", len(train["image_ids"]))
    print("Validation images:", len(val["image_ids"]))

    check_leakage(train, val)

    # Cosine similarities.
    similarities = (
        val["embeddings"]
        @ train["embeddings"].T
    )

    train_cities = train["cities"].astype(str)
    val_cities = val["cities"].astype(str)

    records = []

    for i in range(len(val["image_ids"])):

        true_city = val_cities[i]

        distances = haversine_to_many(
            val["latitudes"][i],
            val["longitudes"][i],
            train["latitudes"],
            train["longitudes"],
        )

        record = {
            "image_id": str(val["image_ids"][i]),
            "true_city": true_city,
        }

        # Global search: all training cities.
        global_indices = np.arange(
            len(train["image_ids"])
        )

        evaluate_scope(
            similarities[i],
            distances,
            global_indices,
            "global",
            record,
        )

        # Oracle search: only the known correct city.
        same_city_indices = np.where(
            train_cities == true_city
        )[0]

        evaluate_scope(
            similarities[i],
            distances,
            same_city_indices,
            "oracle",
            record,
        )

        records.append(record)

        if (i + 1) % 50 == 0:
            print(
                f"Processed {i + 1}/{len(val['image_ids'])}"
            )

    results = pd.DataFrame(records)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions_path = (
        OUTPUT_DIR / "recall_predictions.csv"
    )

    results.to_csv(
        predictions_path,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------
    # Overall metrics
    # --------------------------------------------------

    metrics = build_metrics(results)

    metrics_path = (
        OUTPUT_DIR / "recall_metrics.csv"
    )

    metrics.to_csv(
        metrics_path,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nOVERALL RECALL@K")
    print("-" * 65)

    print(
        metrics.round(2).to_string(index=False)
    )

    # --------------------------------------------------
    # Results by city
    # --------------------------------------------------

    city_records = []

    for city, group in results.groupby("true_city"):

        city_metrics = build_metrics(group)

        city_metrics.insert(
            0,
            "city",
            city,
        )

        city_records.append(city_metrics)

    by_city = pd.concat(
        city_records,
        ignore_index=True,
    )

    by_city_path = (
        OUTPUT_DIR / "recall_by_city.csv"
    )

    by_city.to_csv(
        by_city_path,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nRECALL@K BY CITY")
    print("-" * 65)

    print(
        by_city.round(2).to_string(index=False)
    )

    # --------------------------------------------------
    # Rank of physically nearest photo
    # --------------------------------------------------

    print("\nRANK OF GPS-NEAREST TRAIN IMAGE")
    print("-" * 65)

    for scope in ["global", "oracle"]:

        column = f"{scope}_gps_nearest_rank"

        print(f"\n{scope.upper()}")

        print(
            "Median rank:",
            round(float(results[column].median()), 1),
        )

        print(
            "Mean rank:",
            round(float(results[column].mean()), 1),
        )

    print("\nSaved:")
    print(predictions_path)
    print(metrics_path)
    print(by_city_path)

    print("\n[SUCCESS] RECALL DIAGNOSTICS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
