import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from evaluation.belarus import error_summary
from evaluation.belarus_features import load_split_features
from evaluation.city_coverage import REPORT as DENSE_REPORT, read_rows, write_rows
from evaluation.finetune_belarus import CHECKPOINTS, REPORT, WORK
from evaluation.test_city_coverage import holdout
from evaluation.train_belarus import coords, distances
from models.belarus_geometry import local_features
from models.belarus_v2 import CITIES, INDEX_FIELDS
from models.dense_belarus import RELEASE, distance_matrix_m, nearby_candidates, refine_location
from models.finetuned_retrieval import (
    base_city_margin, estimate_dense, geometry_candidates, learned_city, load_state,
    read_classifier, score_geometry, verified_position,
)
from models.learned_belarus import GeoDescriptor, encode_index
from models.local_words import LocalWords
from utils import reference_path

CANDIDATE = WORK / "learned_index_candidate.npz"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def open_data(split):
    with np.load(RELEASE, allow_pickle=False) as archive:
        index = {field: archive[field] for field in INDEX_FIELDS}
        config = json.loads(str(archive["retrieval_configuration"].item()))
    holdout(index, split)
    queries = load_split_features(split)
    raw = 0.65 * (queries["embeddings"] @ index["embeddings"].T) + 0.35 * (queries["means"] @ index["means"].T)
    margin = base_city_margin(queries["embeddings"], queries["means"], read_classifier())
    return index, queries, raw, margin, config


def quality(errors, truth):
    values = []
    for city in CITIES:
        block = errors[truth == city]
        values.append((
            0.46 * np.mean(block <= 1000) + 0.22 * np.mean(block <= 500)
            + 0.24 * np.mean(block <= 5000)
            + 0.08 * max(0, 1 - np.median(block) / 15000)
        ))
    return float(np.mean(values))


def validation_choice(index, queries, raw, margin, checkpoint):
    expected, truth = coords(queries), queries["cities"]
    masks = {city: index["cities"] == city for city in CITIES}
    positions = coords(index)
    best = None
    curve = []
    for epoch in checkpoint:
        model = GeoDescriptor()
        model.load_state_dict(torch.load(WORK / f"epoch_{epoch:02d}.pt", weights_only=True, map_location="cpu"))
        train_vectors, _ = encode_index(model, index)
        query_vectors, logits = encode_index(model, queries)
        measured = query_vectors @ train_vectors.T
        city_weight = max(
            (0.0, 0.12, 0.25, 0.45),
            key=lambda weight: float(np.mean([
                np.mean(learned_city(margin, logits, weight)[truth == city] == city) for city in CITIES
            ])),
        )
        cities = learned_city(margin, logits, city_weight)
        epoch_best = -1
        for mix in (0.12, 0.28, 0.48, 0.68):
            scores = (1 - mix) * raw + mix * measured
            neighbors = []
            for score, city in zip(scores, cities, strict=True):
                ranked = nearby_candidates(index, score, masks[city])
                points = positions[ranked]
                neighbors.append((points, score[ranked], distance_matrix_m(points)))
            for n, radius, temperature in product((12, 32), (400, 700, 1000), (0.04, 0.075)):
                config = dict(epoch=epoch, metric_weight=mix, city_weight=city_weight, neighbors=n,
                              radius_m=radius, temperature=temperature, anchor_fraction=0.0)
                predicted = np.stack([refine_location(*row, (0, 0), config) for row in neighbors])
                val_error = distances(expected, predicted)
                value = quality(val_error, truth)
                epoch_best = max(epoch_best, value)
                if best is None or value > best[0]:
                    best = value, config, model, train_vectors, scores, cities, predicted
        print(f"epoch {epoch}: best validation score {epoch_best:.4f}", flush=True)
        curve.append({"epoch": epoch, "score": epoch_best})
    baseline = {row["image_id"]: float(row["error_m"])
                for row in read_rows(DENSE_REPORT / "validation_predictions.csv")}
    baseline_score = quality(np.asarray([baseline[image_id] for image_id in queries["image_ids"]]), truth)
    (REPORT / "checkpoint_validation.json").write_text(
        json.dumps({"baseline": baseline_score, "checkpoints": curve}, indent=2), encoding="utf-8",
    )
    return best


def local_evidence(index, queries, raw, mixed, cities):
    work = list(zip(queries["cities"], queries["image_ids"], raw, mixed, cities, strict=True))
    words = LocalWords(index["image_ids"])

    def one(row):
        actual_city, image_id, baseline_scores, scores, city = row
        with Image.open(reference_path(actual_city, image_id)) as image:
            query = local_features(ImageOps.exif_transpose(image))
        local_rank = words.rank(query[1])
        candidates = geometry_candidates(index, baseline_scores, scores, city, local_rank)
        frozen = geometry_candidates(index, baseline_scores, baseline_scores, city, local_rank)
        return candidates, score_geometry(index, query, candidates), np.isin(candidates, frozen)

    results = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, result in enumerate(pool.map(one, work), 1):
            results.append(result)
            if i % 40 == 0 or i == len(work):
                print(f"Geometry: {i}/{len(work)} queries", flush=True)
    return results


def apply_evidence(index, original_points, original_cities, evidence, threshold, margin, frozen=False):
    points, cities = original_points.copy(), original_cities.copy()
    verified = np.zeros(len(points), dtype=bool)
    for i, (indices, support, mask) in enumerate(evidence):
        if frozen:
            indices, support = indices[mask], support[mask]
        result = verified_position(index, indices, support, threshold, margin)
        if result is not None:
            city, point, _ = result
            cities[i], points[i] = city, point
            verified[i] = True
    return points, cities, verified


def select_evidence(index, queries, points, cities, evidence):
    truth, actual = queries["cities"], coords(queries)
    best = None
    for threshold, margin in product((9.0, 12.0, 16.0, 22.0), (0.0, 3.0, 7.0)):
        updated, updated_cities, verified = apply_evidence(index, points, cities, evidence, threshold, margin)
        value = quality(distances(actual, updated), truth)
        if best is None or value > best[0]:
            best = value, threshold, margin, updated, updated_cities, verified
    return best


def report(split, index, queries, points, cities, learned_points, learned_cities, verified, config, evidence):
    truth, actual = queries["cities"], coords(queries)
    new_error = distances(actual, points)
    learned_error = distances(actual, learned_points)
    baseline = {row["image_id"]: row for row in read_rows(DENSE_REPORT / f"{split}_predictions.csv")}
    if set(baseline) != set(queries["image_ids"]):
        raise ValueError("Baseline query IDs differ")
    baseline_rows = [baseline[image_id] for image_id in queries["image_ids"]]
    baseline_points = np.array([[float(row["predicted_latitude"]), float(row["predicted_longitude"])]
                                for row in baseline_rows])
    baseline_cities = np.array([row["predicted_city"] for row in baseline_rows])
    frozen_points, _, _ = apply_evidence(index, baseline_points, baseline_cities, evidence,
                                          config["threshold"], config["margin"], frozen=True)
    rows = [
        dict(image_id=str(image_id), true_city=str(truth[i]), predicted_city=str(cities[i]),
             sequence_id=str(queries["sequence_ids"][i]), geometrically_verified=bool(verified[i]),
             true_latitude=actual[i, 0], true_longitude=actual[i, 1],
             latitude=points[i, 0], longitude=points[i, 1], error_m=new_error[i],
             neural_only_error_m=learned_error[i], baseline_error_m=float(baseline[image_id]["error_m"]))
        for i, image_id in enumerate(queries["image_ids"])
    ]
    before = np.array([row["baseline_error_m"] for row in rows])
    metrics = dict(
        training_images=len(index["image_ids"]), test_images=len(rows), configuration=config,
        sequence_count=len(set(queries["sequence_ids"])),
        city_correct=int(sum(cities == truth)), neural_city_correct=int(sum(learned_cities == truth)),
        baseline_city_correct=sum(row["predicted_city"] == row["true_city"] for row in baseline.values()),
        verified_count=int(sum(verified)),
        baseline=error_summary(before), neural_only=error_summary(learned_error), final=error_summary(new_error),
        geometry_with_frozen_descriptors=error_summary(distances(actual, frozen_points)),
        by_city={
            city: dict(
                samples=int(sum(truth == city)), city_correct=int(sum((truth == city) & (cities == truth))),
                baseline=error_summary(before[truth == city]), final=error_summary(new_error[truth == city]),
            ) for city in CITIES
        },
    )
    write_rows(REPORT / f"{split}_predictions.csv", list(rows[0]), rows)
    (REPORT / f"{split}_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False), flush=True)


def calibrate():
    index, queries, raw, margin, _ = open_data("val")
    _, config, model, train_vectors, scores, cities, points = validation_choice(index, queries, raw, margin, CHECKPOINTS)
    print(f"Chosen neural configuration: {config}", flush=True)
    evidence = local_evidence(index, queries, raw, scores, cities)
    _, threshold, rival, final_points, final_cities, verified = select_evidence(index, queries, points, cities, evidence)
    config.update(threshold=threshold, margin=rival)
    report("validation", index, queries, final_points, final_cities, points, cities, verified, config, evidence)
    weights = {f"model.{key}": value.numpy() for key, value in model.state_dict().items()}
    temp = CANDIDATE.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **weights, learned_reference=train_vectors, configuration=np.asarray(json.dumps(config)),
                        dense_sha256=np.asarray(digest(RELEASE)))
    temp.replace(CANDIDATE)


def benchmark():
    index, queries, raw, margin, _ = open_data("test")
    with np.load(CANDIDATE, allow_pickle=False) as archive:
        model = load_state(GeoDescriptor(), archive)
        config = json.loads(str(archive["configuration"].item()))
        query_vectors, logits = encode_index(model, queries)
        measured = query_vectors @ archive["learned_reference"].T
    scores = (1 - config["metric_weight"]) * raw + config["metric_weight"] * measured
    cities = learned_city(margin, logits, config["city_weight"])
    points = np.stack([estimate_dense(index, row, city, config)[0] for row, city in zip(scores, cities, strict=True)])
    evidence = local_evidence(index, queries, raw, scores, cities)
    final_points, final_cities, verified = apply_evidence(index, points, cities, evidence, config["threshold"], config["margin"])
    report("test", index, queries, final_points, final_cities, points, cities, verified, config, evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("calibrate", "test"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        (calibrate if args.stage == "calibrate" else benchmark)()
