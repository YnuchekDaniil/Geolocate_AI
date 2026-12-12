
import pandas as pd

from dataset_builder._paths import PROJECT_ROOT as ROOT

BASE = (
    ROOT / "data" / "dataset"
    / "experiments" / "streetclip_retrieval"
)

PREDICTIONS = (
    BASE / "hierarchical_results"
    / "best_validation_predictions.csv"
)

COVERAGE = (
    BASE / "coverage_diagnostics"
    / "geographic_coverage_predictions.csv"
)

OUTPUT = (
    BASE / "hierarchical_results"
    / "error_audit"
)


def summarize(group, label):

    if group.empty:
        print(f"\n{label}: no records")
        return

    errors = group["error_m"]

    print(f"\n{label}")
    print("-" * 55)
    print("Images:", len(group))
    print("Median error:", round(errors.median(), 1), "m")
    print("Mean error:", round(errors.mean(), 1), "m")
    print("P90 error:", round(errors.quantile(0.9), 1), "m")
    print("Within 500m:", round((errors <= 500).mean() * 100, 2), "%")
    print("Within 1km:", round((errors <= 1000).mean() * 100, 2), "%")
    print("Within 5km:", round((errors <= 5000).mean() * 100, 2), "%")

    if "gps_nearest_distance_m" in group.columns:
        gps = group["gps_nearest_distance_m"]

        print(
            "GPS-nearest Train median:",
            round(gps.median(), 1),
            "m",
        )

        print(
            "Excess over GPS-nearest median:",
            round(
                (errors - gps).median(),
                1,
            ),
            "m",
        )


def main():

    print("=" * 65)
    print("GELOCATE AI — HIERARCHICAL ERROR AUDIT")
    print("=" * 65)

    predictions = pd.read_csv(
        PREDICTIONS,
        dtype={"image_id": "string"},
    )

    coverage = pd.read_csv(
        COVERAGE,
        dtype={"image_id": "string"},
    )

    if predictions["image_id"].duplicated().any():
        raise ValueError("Duplicate prediction IDs")

    if coverage["image_id"].duplicated().any():
        raise ValueError("Duplicate coverage IDs")

    # Join geographic coverage diagnostics.
    df = predictions.merge(
        coverage[
            [
                "image_id",
                "gps_nearest_distance_m",
                "global_visual_nearest_error_m",
            ]
        ],
        on="image_id",
        how="left",
        validate="one_to_one",
    )

    if df["gps_nearest_distance_m"].isna().any():
        raise ValueError("Missing coverage diagnostics")

    df["city_correct"] = (
        df["true_city"].astype(str)
        == df["predicted_city"].astype(str)
    )

    df["city_score_margin"] = (
        df["city_score_minsk"]
        - df["city_score_grodno"]
    ).abs()

    print("\nCONFUSION MATRIX")
    print("-" * 55)

    print(
        pd.crosstab(
            df["true_city"],
            df["predicted_city"],
        ).to_string()
    )

    summarize(df, "ALL PREDICTIONS")

    summarize(
        df[df["city_correct"]],
        "CITY CORRECT",
    )

    summarize(
        df[~df["city_correct"]],
        "CITY INCORRECT",
    )

    print("\nRESULTS BY TRUE CITY")
    print("-" * 55)

    for city, group in df.groupby("true_city"):

        summarize(
            group[group["city_correct"]],
            f"{city} — CITY CORRECT",
        )

        summarize(
            group[~group["city_correct"]],
            f"{city} — CITY INCORRECT",
        )

    print("\nCITY CONFIDENCE")
    print("-" * 55)

    print(
        "Median score margin, all:",
        round(df["city_score_margin"].median(), 4),
    )

    if (~df["city_correct"]).any():

        wrong = df[~df["city_correct"]]

        print(
            "Median score margin, incorrect:",
            round(wrong["city_score_margin"].median(), 4),
        )

        print(
            "Median score margin, correct:",
            round(df.loc[
                df["city_correct"],
                "city_score_margin"
            ].median(), 4),
        )

    # Inspect the largest coordinate errors.
    worst = df.sort_values(
        "error_m",
        ascending=False,
    ).head(20)

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    worst_path = OUTPUT / "top_20_worst_errors.csv"

    worst.to_csv(
        worst_path,
        index=False,
        encoding="utf-8-sig",
    )

    df.to_csv(
        OUTPUT / "all_audited_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nTOP 20 ERRORS")
    print("-" * 65)

    print(
        worst[
            [
                "image_id",
                "true_city",
                "predicted_city",
                "city_correct",
                "error_m",
                "gps_nearest_distance_m",
                "city_score_margin",
            ]
        ].to_string(index=False)
    )

    print("\nSaved:", OUTPUT)

    print("\n[SUCCESS] ERROR AUDIT COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
