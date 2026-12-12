import hashlib
import json
from collections import Counter
from itertools import product

import numpy as np
from threadpoolctl import threadpool_limits

from evaluation.belarus import read_split, summarize
from evaluation.belarus_features import load_split_features
from evaluation.city_coverage import ARCHIVE, CITIES, REPORT, read_rows, reserved_sequences, write_rows
from evaluation.city_coverage_features import available_inventory, make_index
from evaluation.train_belarus import coords, distances, matrix_scores, nearest_reference_error
from models.belarus_v2 import INDEX_FIELDS, RELEASE as PREVIOUS_RELEASE, visual_scores
from models.dense_belarus import distance_matrix_m, nearby_candidates, refine_location
from utils import ROOT

CANDIDATE = ARCHIVE / "dense_index_candidate.npz"
BASELINE_REPORT = ROOT / "output" / "belarus_v2"


def holdout(index, split, include_cells=True):
    query_rows = read_split(split)
    exclusions = [("image_ids", "image_id"), ("sequence_ids", "sequence_id")]
    if not include_cells:
        exclusions.extend([("grid_cells", "grid_cell_1km"), ("spatial_blocks", "spatial_block")])
    for index_field, field in exclusions:
        overlap = set(index[index_field]).intersection(row[field] for row in query_rows)
        if overlap:
            raise ValueError(f"{split}: overlaps in {field}: {len(overlap)}")


def anchored_predictions(split, queries):
    baseline = {row["image_id"]: row for row in read_rows(BASELINE_REPORT / f"{split}_predictions.csv")}
    baseline = [baseline[image_id] for image_id in queries["image_ids"]]
    if any(row["true_city"] != city for row, city in zip(baseline, queries["cities"], strict=True)):
        raise ValueError("Baseline labels differ from query labels")
    return (
        np.asarray([row["predicted_city"] for row in baseline]),
        np.asarray([[float(row["predicted_latitude"]), float(row["predicted_longitude"])] for row in baseline]),
        np.asarray([float(row["error_m"]) for row in baseline]),
    )


def candidates(index, similarities, predicted_cities, blend):
    ref_coords = coords(index)
    scores = visual_scores(*similarities, blend)
    masks = {city: index["cities"] == city for city in CITIES}
    for scores_row, city in zip(scores, predicted_cities, strict=True):
        indexes = nearby_candidates(index, scores_row, masks[city])
        points = ref_coords[indexes]
        yield points, scores_row[indexes], distance_matrix_m(points)


def choose_configuration(index, queries, similarities, predicted_cities, anchors):
    expected = coords(queries)
    city_masks = [queries["cities"] == city for city in CITIES]

    def score(errors):
        # Preference for small errors, balanced across the two cities.
        return sum(
            0.45 * np.mean(errors[mask] <= 1000)
            + 0.30 * np.mean(errors[mask] <= 5000)
            + 0.25 * max(0, 1 - np.median(errors[mask]) / 10000)
            for mask in city_masks
        ) / len(city_masks)

    baseline = score(distances(expected, anchors))
    best = None
    for blend in (0.0, 0.35, 0.7):
        candidate_rows = tuple(candidates(index, similarities, predicted_cities, blend))
        for n, temperature, radius, anchor_fraction in product(
            (4, 12, 32), (0.022, 0.055), (0, 400, 1000), (0.0, 0.35, 0.7)
        ):
            config = dict(blend=blend, neighbors=n, temperature=temperature,
                          radius_m=radius, anchor_fraction=anchor_fraction)
            points = np.stack([
                refine_location(*row, anchor, config)
                for row, anchor in zip(candidate_rows, anchors, strict=True)
            ])
            errors = distances(expected, points)
            quality = score(errors), -float(np.median(errors))
            if best is None or quality > best[0]:
                best = quality, config
    print(f"Validation score: old={baseline:.4f}, expanded={best[0][0]:.4f}", flush=True)
    return best[1]


def make_results(index, queries, split, config, predicted_cities, anchors, previous_errors, similarities):
    actual = coords(queries)
    neighborhoods = candidates(index, similarities, predicted_cities, config["blend"])
    points = np.stack([
        refine_location(*row, anchor, config)
        for row, anchor in zip(neighborhoods, anchors, strict=True)
    ])
    errors = distances(actual, points)
    covered = Counter(zip(index["cities"], index["grid_cells"]))
    rows = []
    for i, error in enumerate(errors):
        city, cell = queries["cities"][i], queries["grid_cells"][i]
        rows.append({
            "image_id": str(queries["image_ids"][i]), "sequence_id": str(queries["sequence_ids"][i]),
            "spatial_block": str(queries["spatial_blocks"][i]), "grid_cell_1km": str(cell),
            "true_city": str(city), "predicted_city": str(predicted_cities[i]),
            "true_latitude": actual[i, 0], "true_longitude": actual[i, 1],
            "predicted_latitude": points[i, 0], "predicted_longitude": points[i, 1],
            "baseline_latitude": anchors[i, 0], "baseline_longitude": anchors[i, 1],
            "error_m": error, "center_error_m": previous_errors[i], "baseline_error_m": previous_errors[i],
            "reference_photos_in_query_cell": covered[city, cell],
            "mapillary_url": f"https://www.mapillary.com/app/?pKey={queries['image_ids'][i]}",
        })

    overall = summarize(rows)
    # summarize() names its baseline field after the original city-center report.
    def readable(summary):
        summary["v2_baseline_errors"] = summary.pop("center_baseline_errors")
        summary["v2_baseline_correct_city_errors"] = summary.pop("center_baseline_correct_city_errors")
        return summary

    metrics = {
        "split": split, "reference_images": len(index["image_ids"]),
        "configuration": config,
        "protocol": "Image IDs and complete capture sequences held out. Geographic cells may contain reference images.",
        "overall": readable(overall),
        "by_city": {city: readable(summarize([r for r in rows if r["true_city"] == city])) for city in CITIES},
        "by_reference_density": {
            label: readable(summarize([r for r in rows if predicate(r["reference_photos_in_query_cell"])]))
            for label, predicate in (
                ("at_least_10", lambda n: n >= 10),
                ("1_to_9", lambda n: 0 < n < 10),
                ("empty", lambda n: n == 0),
            )
        },
        "nearest_reference_in_true_city": nearest_reference_error(index, queries),
    }
    write_rows(REPORT / f"{split}_predictions.csv", [key for key in rows[0] if key != "center_error_m"], rows)
    (REPORT / f"{split}_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({field: metrics[field] for field in ("split", "reference_images", "overall")}, ensure_ascii=False), flush=True)


def build():
    rows = available_inventory()
    if len(rows) != len({row["image_id"] for row in rows}):
        raise ValueError("Duplicate image IDs in inventory")
    if set(row["sequence_id"] for row in rows) & reserved_sequences():
        raise ValueError("An entire validation/test sequence entered the inventory")
    index = make_index(rows)
    holdout(index, "val")
    validation = load_split_features("val")
    base_city, anchors, previous = anchored_predictions("validation", validation)
    similarities = matrix_scores(index, validation)
    config = choose_configuration(index, validation, similarities, base_city, anchors)
    make_results(index, validation, "validation", config, base_city, anchors, previous, similarities)
    temporary = CANDIDATE.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary, **{field: index[field] for field in INDEX_FIELDS},
        retrieval_configuration=np.asarray(json.dumps(config)),
        v2_sha256=np.asarray(hashlib.sha256(PREVIOUS_RELEASE.read_bytes()).hexdigest()),
    )
    temporary.replace(CANDIDATE)
    print(f"Expanded index saved with {len(rows)} images", flush=True)


def benchmark():
    with np.load(CANDIDATE, allow_pickle=False) as data:
        index = {field: data[field] for field in INDEX_FIELDS}
        config = json.loads(str(data["retrieval_configuration"].item()))
    holdout(index, "test")
    queries = load_split_features("test")
    base_city, anchors, previous = anchored_predictions("test", queries)
    make_results(index, queries, "test", config, base_city, anchors, previous, matrix_scores(index, queries))
    reserved_blocks = {row["spatial_block"] for row in read_split("test")}
    allowed = ~np.isin(index["spatial_blocks"], list(reserved_blocks))
    filtered = {name: values[allowed] for name, values in index.items()}
    holdout(filtered, "test", include_cells=False)
    make_results(filtered, queries, "test_cold_areas", config,
                 base_city, anchors, previous, matrix_scores(filtered, queries))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("build", "test"))
    args = parser.parse_args()
    with threadpool_limits(limits=6):
        (build if args.stage == "build" else benchmark)()
