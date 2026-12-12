import argparse
import csv
import hashlib
import json
from itertools import product

import numpy as np
from scipy.linalg import solve
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from dataset_builder.dinov2_vlad_retrieval import EARTH_RADIUS_M, TRAIN_PATH, load_index
from evaluation.belarus import error_summary, read_split, summarize
from evaluation.belarus_features import EXPANSION, load_split_features
from models.belarus_v2 import (
    CITIES, INDEX_FIELDS, estimate_point, neighbor_point, visual_kernel, visual_scores,
)
from models.geolocator import VOCABULARY
from utils import ROOT

OUTPUT = ROOT / "output" / "belarus_v2"
CANDIDATE = EXPANSION / "belarus_v2_candidate.npz"
BLENDS = (0.0, 0.35, 0.65, 0.9)


def check_disjoint(train, queries):
    for field in ("image_ids", "sequence_ids", "grid_cells", "spatial_blocks"):
        overlap = set(train[field]) & set(queries[field])
        if overlap:
            raise ValueError(f"{len(overlap)} shared {field}")


def matrix_scores(train, queries):
    return (queries["embeddings"] @ train["embeddings"].T, queries["means"] @ train["means"].T)


def coords(index):
    return np.column_stack((index["latitudes"], index["longitudes"]))


def distances(actual, predicted):
    a, b = np.radians(actual), np.radians(predicted)
    diff = (b - a) / 2
    hav = np.sin(diff[:, 0]) ** 2 + np.cos(a[:, 0]) * np.cos(b[:, 0]) * np.sin(diff[:, 1]) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(hav, 0, 1)))


def train_city(train, validation, train_sim, val_sim):
    truth = validation["cities"] == CITIES[1]
    labels = train["cities"] == CITIES[1]
    _, inverse, counts = np.unique(train["sequence_ids"], return_inverse=True, return_counts=True)
    sample_weights = 1 / np.sqrt(counts[inverse])
    best = None
    for blend in BLENDS:
        training_kernel = visual_kernel(visual_scores(*train_sim, blend))
        val_kernel = visual_kernel(visual_scores(*val_sim, blend))
        for cost in (0.1, 1, 10, 100):
            svc = SVC(C=cost, kernel="precomputed", class_weight="balanced")
            svc.fit(training_kernel, labels, sample_weight=sample_weights)
            weights = np.zeros(len(labels))
            weights[svc.support_] = svc.dual_coef_[0]
            bias = float(svc.intercept_[0])
            decisions = val_kernel @ weights + bias
            for threshold in (0.0, -0.1, 0.1, -0.2, 0.2, -0.4, 0.4):
                matches = (decisions >= threshold) == truth
                recalls = matches[truth].mean(), matches[~truth].mean()
                quality = (sum(recalls) / 2, min(recalls), matches.mean(), -abs(threshold))
                if best is None or quality > best[0]:
                    best = (quality, {"city_blend": blend, "city_threshold": threshold, "city_c": cost},
                            weights, bias)
    _, config, weights, bias = best
    return config, weights, bias


def train_location(train, validation, train_sim, val_sim):
    target = coords(train)
    expected = coords(validation)
    origins = np.stack([target[train["cities"] == city].mean(axis=0) for city in CITIES])
    configs = [
        {"ridge_fraction": 1.0, "neighbors": 10, "temperature": 0.06},
        *(
            {"ridge_fraction": fraction, "neighbors": count, "temperature": temperature}
            for fraction, count, temperature in product((0.0, 0.45, 0.75), (5, 15, 35), (0.035, 0.09))
        ),
    ]
    train_masks = [train["cities"] == city for city in CITIES]
    val_masks = [validation["cities"] == city for city in CITIES]
    best = None
    for blend in BLENDS:
        training_kernel = visual_kernel(visual_scores(*train_sim, blend))
        val_scores = visual_scores(*val_sim, blend)
        val_kernel = visual_kernel(val_scores)
        neighbors = {}
        for count, temperature in product((5, 15, 35), (0.035, 0.09)):
            positions = np.empty_like(expected)
            for mask, val_mask in zip(train_masks, val_masks):
                for row in np.flatnonzero(val_mask):
                    positions[row] = neighbor_point(
                        val_scores[row, mask], train["sequence_ids"][mask],
                        target[mask], count, temperature,
                    )
            neighbors[count, temperature] = positions
        for regularization in (0.12, 0.6, 3, 15):
            weights = np.zeros_like(target)
            ridge_points = np.empty_like(expected)
            for mask, val_mask, origin in zip(train_masks, val_masks, origins):
                block = training_kernel[np.ix_(mask, mask)].astype(float)
                block.flat[::len(block) + 1] += regularization
                weights[mask] = solve(block, target[mask] - origin, assume_a="pos")
                ridge_points[val_mask] = np.clip(
                    origin + val_kernel[np.ix_(val_mask, mask)] @ weights[mask],
                    target[mask].min(axis=0), target[mask].max(axis=0),
                )
            for config in configs:
                fraction = config["ridge_fraction"]
                predicted = ridge_points if fraction == 1 else (
                    fraction * ridge_points + (1 - fraction) * neighbors[config["neighbors"], config["temperature"]]
                )
                errors = distances(expected, predicted)
                city_medians = [np.median(errors[mask]) for mask in val_masks]
                # Give both cities equal weight during selection on validation.
                rank = (-sum(city_medians) / 2, np.mean(errors <= 5000))
                if best is None or rank > best[0]:
                    chosen = dict(config, location_blend=blend, ridge_regularization=regularization)
                    best = (rank, chosen, weights.copy())
    _, config, weights = best
    return config, weights, origins


def predict_index(index, queries, config, city_weights, city_bias, ridge_weights, origins):
    vlad, mean = matrix_scores(index, queries)
    decisions = visual_kernel(visual_scores(vlad, mean, config["city_blend"])) @ city_weights + city_bias
    city_numbers = (decisions >= config["city_threshold"]).astype(int)
    locations = visual_scores(vlad, mean, config["location_blend"])
    kernels = visual_kernel(locations)
    masks = [index["cities"] == city for city in CITIES]
    predicted = np.stack([
        estimate_point(score, kernel, index, masks[city], config, ridge_weights, origins[city])
        for score, kernel, city in zip(locations, kernels, city_numbers)
    ])
    return np.asarray(CITIES)[city_numbers], predicted


def evaluate(index, queries, config, city_weights, city_bias, ridge_weights, origins):
    true_coords = coords(queries)
    cities, points = predict_index(index, queries, config, city_weights, city_bias, ridge_weights, origins)
    reference_centers = np.stack([origins[CITIES.index(city)] for city in cities])
    rows = [
        dict(
            image_id=str(queries["image_ids"][i]), sequence_id=str(queries["sequence_ids"][i]),
            spatial_block=str(queries["spatial_blocks"][i]), true_city=str(queries["cities"][i]),
            predicted_city=str(cities[i]), true_latitude=true_coords[i, 0], true_longitude=true_coords[i, 1],
            predicted_latitude=points[i, 0], predicted_longitude=points[i, 1], error_m=error,
            center_error_m=center_error,
        )
        for i, (error, center_error) in enumerate(zip(
            distances(true_coords, points), distances(true_coords, reference_centers)
        ))
    ]
    metrics = {
        "train_images": len(index["image_ids"]),
        "train_by_city": {city: int(np.sum(index["cities"] == city)) for city in CITIES},
        "train_1km_cells": len(set(index["grid_cells"])),
        "downloaded_images": sum("/expansion_v2/photos/" in path for path in index["paths"]),
        "configuration": config,
        "overall": summarize(rows),
        "by_city": {city: summarize([row for row in rows if row["true_city"] == city]) for city in CITIES},
    }
    return metrics, rows


def write_results(name, metrics, rows):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / f"{name}_predictions.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT / f"{name}_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


def fit():
    index = load_split_features("train")
    if len(index["image_ids"]) != len(set(index["image_ids"])):
        raise ValueError("Expanded index has duplicate image IDs")
    validation = load_split_features("val")
    check_disjoint(index, validation)
    print(f"Training on {len(index['image_ids'])} and validating on {len(validation['image_ids'])} images", flush=True)
    train_sim = matrix_scores(index, index)
    val_sim = matrix_scores(index, validation)
    city_config, city_weights, bias = train_city(index, validation, train_sim, val_sim)
    print(f"City parameters frozen on validation: {city_config}", flush=True)
    location_config, ridge_weights, origins = train_location(index, validation, train_sim, val_sim)
    config = dict(city_config, **location_config, vocabulary_sha256=hashlib.sha256(VOCABULARY.read_bytes()).hexdigest())
    metrics, rows = evaluate(index, validation, config, city_weights, bias, ridge_weights, origins)
    temporary = CANDIDATE.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **{field: index[field] for field in INDEX_FIELDS},
                        configuration=np.asarray(json.dumps(config)), city_weights=city_weights,
                        city_bias=bias, ridge_weights=ridge_weights, origins=origins)
    temporary.replace(CANDIDATE)
    write_results("validation", metrics, rows)


def test():
    with np.load(CANDIDATE, allow_pickle=False) as data:
        index = {field: data[field] for field in INDEX_FIELDS}
        config = json.loads(str(data["configuration"].item()))
        learned = tuple(data[field] for field in ("city_weights", "city_bias", "ridge_weights", "origins"))
    queries = load_split_features("test")
    check_disjoint(index, queries)
    for key, field in (("image_ids", "image_id"), ("sequence_ids", "sequence_id"),
                       ("grid_cells", "grid_cell_1km"), ("spatial_blocks", "spatial_block")):
        if set(index[key]).intersection(row[field] for row in read_split("test")):
            raise ValueError(f"Expanded training index intersects full test split in {field}")
    metrics, rows = evaluate(index, queries, config, *learned)
    metrics["artifact_sha256"] = hashlib.sha256(CANDIDATE.read_bytes()).hexdigest()
    previous = load_index(TRAIN_PATH)
    metrics["coverage"] = {
        "previous": nearest_reference_error(previous, queries),
        "expanded": nearest_reference_error(index, queries),
    }
    write_results("test", metrics, rows)


def nearest_reference_error(index, queries):
    nearest = []
    for true_city, point in zip(queries["cities"], coords(queries)):
        references = coords(index)[index["cities"] == true_city]
        nearest.append(distances(np.broadcast_to(point, references.shape), references).min())
    return error_summary(nearest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("fit", "test"))
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        (fit if args.stage == "fit" else test)()
