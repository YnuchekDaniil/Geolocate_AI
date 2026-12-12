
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

OUTPUT_DIR = INDEX_DIR / "spatial_consensus"

TOP_N_VALUES = [20, 50, 100]
RADII_M = [1000, 2000, 3000, 5000]

EARTH_RADIUS_M = 6_371_008.8


# ---------------------------------------------------------
# DATA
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

    for key in required:
        if key not in result:
            raise ValueError(f"Missing field: {key}")

    if result["embeddings"].shape[1] != 768:
        raise ValueError("Invalid embedding dimension")

    norms = np.linalg.norm(
        result["embeddings"],
        axis=1,
    )

    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError("Embeddings are not normalized")

    if not np.isfinite(result["embeddings"]).all():
        raise ValueError("Invalid embedding values")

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


# ---------------------------------------------------------
# GEOGRAPHY
# ---------------------------------------------------------

def haversine_pairwise(latitudes, longitudes):

    lat = np.radians(latitudes)
    lon = np.radians(longitudes)

    lat1 = lat[:, None]
    lat2 = lat[None, :]

    lon1 = lon[:, None]
    lon2 = lon[None, :]

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    a = np.clip(a, 0, 1)

    return (
        2
        * EARTH_RADIUS_M
        * np.arcsin(np.sqrt(a))
    )


def latlon_to_unit_sphere(latitudes, longitudes):

    lat = np.radians(latitudes)
    lon = np.radians(longitudes)

    return np.column_stack([
        np.cos(lat) * np.cos(lon),
        np.cos(lat) * np.sin(lon),
        np.sin(lat),
    ])


def unit_sphere_to_latlon(vector):

    norm = np.linalg.norm(vector)

    if norm < 1e-12:
        raise ValueError("Invalid spherical centroid")

    vector = vector / norm

    lat = np.degrees(
        np.arcsin(np.clip(vector[2], -1, 1))
    )

    lon = np.degrees(
        np.arctan2(vector[1], vector[0])
    )

    return float(lat), float(lon)


def haversine_m(lat1, lon1, lat2, lon2):

    distances = haversine_pairwise(
        np.array([lat1, lat2]),
        np.array([lon1, lon2]),
    )

    return float(distances[0, 1])


# ---------------------------------------------------------
# CLUSTER WEIGHTS
# ---------------------------------------------------------

def candidate_weights(similarities, mode):

    if mode == "uniform":
        return np.ones(
            len(similarities),
            dtype=np.float64,
        )

    if mode == "softmax_005":
        temperature = 0.05

    elif mode == "softmax_010":
        temperature = 0.10

    else:
        raise ValueError(f"Unknown mode: {mode}")

    logits = (
        similarities - np.max(similarities)
    ) / temperature

    return np.exp(logits)


# ---------------------------------------------------------
# SPATIAL CONSENSUS
# ---------------------------------------------------------

def find_best_cluster(
    candidate_indices,
    similarities,
    train,
    radius,
    weighting,
):

    candidate_lats = (
        train["latitudes"][candidate_indices]
    )

    candidate_lons = (
        train["longitudes"][candidate_indices]
    )

    pairwise = haversine_pairwise(
        candidate_lats,
        candidate_lons,
    )

    candidate_similarities = similarities[
        candidate_indices
    ]

    weights = candidate_weights(
        candidate_similarities,
        weighting,
    )

    best_key = None
    best_members = None

    # Each candidate acts as a possible cluster center.
    for anchor in range(len(candidate_indices)):

        members = np.flatnonzero(
            pairwise[anchor] <= radius
        )

        cluster_score = float(
            weights[members].sum()
        )

        max_similarity = float(
            candidate_similarities[members].max()
        )

        # Prefer total weighted support, then
        # cluster size, then maximum similarity.
        key = (
            cluster_score,
            len(members),
            max_similarity,
        )

        if best_key is None or key > best_key:
            best_key = key
            best_members = members

    selected_indices = candidate_indices[
        best_members
    ]

    selected_weights = weights[
        best_members
    ]

    coordinates = latlon_to_unit_sphere(
        train["latitudes"][selected_indices],
        train["longitudes"][selected_indices],
    )

    centroid = np.average(
        coordinates,
        axis=0,
        weights=selected_weights,
    )

    predicted_lat, predicted_lon = (
        unit_sphere_to_latlon(centroid)
    )

    cities, city_counts = np.unique(
        train["cities"][selected_indices].astype(str),
        return_counts=True,
    )

    predicted_cluster_city = str(
        cities[np.argmax(city_counts)]
    )

    return {
        "latitude": predicted_lat,
        "longitude": predicted_lon,
        "cluster_size": len(selected_indices),
        "cluster_city": predicted_cluster_city,
        "cluster_score": best_key[0],
        "nearest_candidate_similarity": float(
            candidate_similarities.max()
        ),
    }


# ---------------------------------------------------------
# METRICS
# ---------------------------------------------------------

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


# ---------------------------------------------------------
# EVALUATION
# ---------------------------------------------------------

def main():

    print("=" * 65)
    print("GELOCATE AI — SPATIAL CONSENSUS")
    print("=" * 65)

    train = load_index(TRAIN_PATH)
    val = load_index(VAL_PATH)

    print("\nTrain:", len(train["image_ids"]))
    print("Validation:", len(val["image_ids"]))

    check_leakage(train, val)

    similarities = (
        val["embeddings"]
        @ train["embeddings"].T
    )

    train_cities = train["cities"].astype(str)
    val_cities = val["cities"].astype(str)

    scopes = ["global", "oracle"]

    weighting_modes = [
        "uniform",
        "softmax_005",
        "softmax_010",
    ]

    configurations = []

    for scope in scopes:
        for top_n in TOP_N_VALUES:
            for radius in RADII_M:
                for weighting in weighting_modes:

                    configurations.append({
                        "scope": scope,
                        "top_n": top_n,
                        "radius_m": radius,
                        "weighting": weighting,
                    })

    metric_records = []
    best_predictions = {}

    total_configs = len(configurations)

    for config_number, config in enumerate(
        configurations,
        start=1,
    ):

        scope = config["scope"]
        top_n = config["top_n"]
        radius = config["radius_m"]
        weighting = config["weighting"]

        predictions = []

        for i in range(len(val["image_ids"])):

            if scope == "oracle":

                # Diagnostic only: true city is known.
                candidates = np.where(
                    train_cities == val_cities[i]
                )[0]

            else:

                candidates = np.arange(
                    len(train["image_ids"])
                )

            order = candidates[
                np.argsort(
                    -similarities[i, candidates]
                )
            ]

            candidate_indices = order[
                :min(top_n, len(order))
            ]

            result = find_best_cluster(
                candidate_indices,
                similarities[i],
                train,
                radius,
                weighting,
            )

            error = haversine_m(
                val["latitudes"][i],
                val["longitudes"][i],
                result["latitude"],
                result["longitude"],
            )

            predictions.append({
                "image_id": str(val["image_ids"][i]),
                "true_city": str(val_cities[i]),
                "predicted_cluster_city": result["cluster_city"],
                "predicted_latitude": result["latitude"],
                "predicted_longitude": result["longitude"],
                "error_m": error,
                "cluster_size": result["cluster_size"],
                "cluster_score": result["cluster_score"],
            })

        prediction_df = pd.DataFrame(predictions)

        errors = prediction_df["error_m"].to_numpy()

        metrics = calculate_metrics(errors)

        record = {
            **config,
            **metrics,
        }

        metric_records.append(record)

        config_name = (
            f"{scope}_top{top_n}_"
            f"r{radius}_{weighting}"
        )

        best_predictions[config_name] = prediction_df

        print(
            f"[{config_number}/{total_configs}] "
            f"{scope:6s} "
            f"Top={top_n:3d} "
            f"Radius={radius:4d}m "
            f"{weighting:12s} "
            f"Median={metrics['median_error_m']:8.1f}m "
            f"Within 5km={metrics['within_5km_pct']:5.1f}%"
        )

    metrics_df = pd.DataFrame(metric_records)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics_path = (
        OUTPUT_DIR / "consensus_metrics.csv"
    )

    metrics_df.to_csv(
        metrics_path,
        index=False,
        encoding="utf-8-sig",
    )

    summaries = {}

    for scope in scopes:

        subset = metrics_df[
            metrics_df["scope"] == scope
        ].sort_values(
            ["median_error_m", "mean_error_m"]
        )

        best = subset.iloc[0]

        best_config = {
            "scope": scope,
            "top_n": int(best["top_n"]),
            "radius_m": int(best["radius_m"]),
            "weighting": str(best["weighting"]),
        }

        name = (
            f"{scope}_top{best_config['top_n']}_"
            f"r{best_config['radius_m']}_"
            f"{best_config['weighting']}"
        )

        predictions = best_predictions[name].copy()

        config_path = (
            OUTPUT_DIR
            / f"best_{scope}_predictions.csv"
        )

        predictions.to_csv(
            config_path,
            index=False,
            encoding="utf-8-sig",
        )

        by_city = []

        for city, group in predictions.groupby("true_city"):

            by_city.append({
                "city": city,
                **calculate_metrics(group["error_m"]),
            })

        city_df = pd.DataFrame(by_city)

        city_path = (
            OUTPUT_DIR
            / f"best_{scope}_by_city.csv"
        )

        city_df.to_csv(
            city_path,
            index=False,
            encoding="utf-8-sig",
        )

        summaries[scope] = {
            "best_configuration": best_config,
            "metrics": {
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
            "by_city": city_df.to_dict(
                orient="records"
            ),
        }

    summary_path = (
        OUTPUT_DIR / "consensus_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summaries,
            file,
            ensure_ascii=False,
            indent=4,
        )

    print("\n" + "=" * 65)
    print("BEST SPATIAL CONSENSUS CONFIGURATIONS")
    print("=" * 65)

    for scope in scopes:

        result = summaries[scope]

        print(f"\n{scope.upper()}")
        print(
            "Configuration:",
            result["best_configuration"],
        )

        for key, value in result["metrics"].items():
            print(f"  {key}: {value:.2f}")

        print("\nBy city:")

        print(
            pd.DataFrame(
                result["by_city"]
            ).round(2).to_string(index=False)
        )

    print("\nSaved:")
    print(metrics_path)
    print(summary_path)

    print("\n[SUCCESS] SPATIAL CONSENSUS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
