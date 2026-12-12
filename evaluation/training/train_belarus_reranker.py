import argparse
import json
from collections import Counter
from itertools import product

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from evaluation.belarus import error_summary
from evaluation.belarus_rerank_evidence import REPORT, SEED, evidence_path
from evaluation.benchmark_fresh_belarus import REPORT as FRESH_REPORT, paired_intervals
from evaluation.city_coverage import read_rows, write_rows
from evaluation.train_belarus import distances
from models.belarus_reranker import CandidateSet, WORK, candidate_scores, correction_candidate, file_digest, pick_location
from models.dense_belarus import RELEASE as DENSE_RELEASE, distance_matrix_m
from models.finetuned_retrieval import RELEASE as LEARNED_RELEASE

CANDIDATE = WORK / "ranker_candidate.joblib"
GAIN_CANDIDATE = WORK / "ranker_gain_candidate.joblib"
GAIN_REPORT = REPORT.with_name("belarus_reranker_gain")
MODEL_ROUNDS = (120, 220)


def load_index():
    with np.load(DENSE_RELEASE, allow_pickle=False) as data:
        return {field: data[field] for field in ("cities", "sequence_ids")}


def records(split):
    rows = json.loads((WORK / f"{split}_queries.json").read_text(encoding="utf-8"))
    output = []
    for row in rows:
        with np.load(evidence_path(split, row["image_id"]), allow_pickle=False) as data:
            points = data["points"]
            output.append((row, CandidateSet(
                data["rows"], data["features"], points, distance_matrix_m(points), str(data["city"].item()),
                data["old_point"], data["old_ranked"], bool(data["verified"].item()),
            )))
    return output


def unpack_training(train, radius):
    features, targets, weights = [], [], []
    for row, query in train:
        truth = np.asarray([row["latitude"], row["longitude"]], dtype=float)
        ds = distances(np.broadcast_to(truth, query.points.shape), query.points)
        labels = ds <= radius
        weight = np.where(labels, 2.5, 1.0) / len(ds)
        features.append(query.features)
        targets.append(labels)
        weights.append(weight)
    return np.concatenate(features), np.concatenate(targets), np.concatenate(weights)


def evaluate(index, split, probabilities, config):
    points = []
    for (_, query), scores in zip(split, probabilities, strict=True):
        points.append(pick_location(index, query, scores, config)[0])
    return np.asarray(points)


def choose_score(error, truth_cities):
    scores = []
    for city in sorted(set(truth_cities)):
        block = error[truth_cities == city]
        scores.append((
            0.52 * np.mean(block <= 1000) + 0.23 * np.mean(block <= 500)
            + 0.15 * np.mean(block <= 2000) + 0.06 * np.mean(block <= 5000)
            + 0.04 * max(0, 1 - np.median(block) / 10000)
        ))
    return float(np.mean(scores))


def actual_points(records):
    return np.asarray([[float(row["latitude"]), float(row["longitude"])] for row, _ in records])


def predictions(records, model, config=None):
    offsets = np.cumsum([len(query.features) for _, query in records])[:-1]
    features = np.concatenate([query.features for _, query in records])
    return np.split(candidate_scores(model, config or {}, features), offsets)


def fit():
    index = load_index()
    train, validation = records("train"), records("val")
    train_sequences = {row["sequence_id"] for row, _ in train}
    if train_sequences.intersection(row["sequence_id"] for row, _ in validation):
        raise ValueError("Reranker training sequences overlap validation")
    actual = actual_points(validation)
    cities = np.asarray([row["city"] for row, _ in validation])
    old_points = np.stack([q.old_point for _, q in validation])
    old = distances(actual, old_points)
    verified = np.array([query.geometry_verified for _, query in validation])
    baseline = choose_score(old, cities)
    best = None
    diagnostics = []
    for target in (400, 800, 1300):
        features, labels, weights = unpack_training(train, target)
        for leaves, rounds in ((14, MODEL_ROUNDS[0]), (25, MODEL_ROUNDS[1])):
            model = HistGradientBoostingClassifier(
                learning_rate=0.075, max_iter=rounds, max_leaf_nodes=leaves, min_samples_leaf=45,
                l2_regularization=0.35, early_stopping=False, random_state=SEED,
            ).fit(features, labels, sample_weight=weights * len(weights) / weights.sum())
            predicted = predictions(validation, model)
            city_probabilities = np.asarray([
                scores[index["cities"][query.rows] == query.city].max(initial=0)
                for (_, query), scores in zip(validation, predicted, strict=True)
            ])
            best_this = -1.0
            for radius, power, neighborhood in product((120, 300, 600), (1.6, 3.0), (0.15, 0.50)):
                cfg = dict(radius=radius, power=power, neighbor_weight=neighborhood)
                points = evaluate(index, validation, predicted, dict(cfg, min_probability=0.0, keep_verified=False))
                ranked_error = distances(actual, points)
                for minimum, preserve in product((0.0, 0.25, 0.45), (True, False)):
                    fallback = (city_probabilities < minimum) | (preserve & verified)
                    error = np.where(fallback, old, ranked_error)
                    score = choose_score(error, cities)
                    best_this = max(best_this, score)
                    if best is None or score > best[0]:
                        best = (score, model, dict(cfg, min_probability=minimum, keep_verified=preserve), target, error)
            diagnostics.append(dict(target_m=target, leaves=leaves, round_count=rounds, score=best_this))
            print(f"target={target} m, leaves={leaves}: validation={best_this:.4f}", flush=True)

    score, model, config, target, error = best
    bundle = {
        "asset_digests": [file_digest(path) for path in (DENSE_RELEASE, LEARNED_RELEASE)],
        "estimator": model, "configuration": config,
        "train_sequences": sorted(train_sequences), "target_m": target,
        "validation_score": score, "validation_baseline": baseline,
    }
    temp = CANDIDATE.with_suffix(".tmp")
    joblib.dump(bundle, temp, compress=3)
    temp.replace(CANDIDATE)
    REPORT.mkdir(parents=True, exist_ok=True)
    validation_metrics = {
        "training_queries": len(train), "training_pairs": len(features), "validation_queries": len(validation),
        "configuration": config, "target_m": target, "selection_curve": diagnostics,
        "baseline_score": baseline, "reranked_score": score,
        "before": error_summary(old), "after": error_summary(error),
    }
    (REPORT / "validation.json").write_text(json.dumps(validation_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(validation_metrics, ensure_ascii=False), flush=True)


def utility(error):
    return (0.52 * (error <= 1000) + 0.23 * (error <= 500) + 0.15 * (error <= 2000)
            + 0.06 * (error <= 5000) + 0.04 * np.maximum(0, 1 - error / 10000))


def fit_gain():
    index = load_index()
    train, validation = records("train"), records("val")
    train_sequences = {row["sequence_id"] for row, _ in train}
    if train_sequences.intersection(row["sequence_id"] for row, _ in validation):
        raise ValueError("Reranker training sequences overlap validation")
    features, targets, weights = [], [], []
    for (row, query), truth in zip(train, actual_points(train), strict=True):
        if query.geometry_verified:
            continue
        eligible = index["cities"][query.rows] == query.city
        if not eligible.any():
            continue
        points = query.points[eligible]
        old_utility = utility(distances(truth[None, :], query.old_point[None, :]))[0]
        gain = utility(distances(np.broadcast_to(truth, points.shape), points)) - old_utility
        features.append(query.features[eligible])
        targets.append(gain)
        weights.append((1 + 2 * np.abs(gain)) / len(gain))
    features, targets, weights = map(np.concatenate, (features, targets, weights))

    actual = actual_points(validation)
    old_points = np.stack([query.old_point for _, query in validation])
    old = distances(actual, old_points)
    cities = np.array([row["city"] for row, _ in validation])
    baseline = choose_score(old, cities)
    diagnostics, best = [], None
    for leaves, rounds in ((10, 100), (20, 170)):
        model = HistGradientBoostingRegressor(
            learning_rate=0.075, max_iter=rounds, max_leaf_nodes=leaves, min_samples_leaf=55,
            l2_regularization=0.8, early_stopping=False, random_state=SEED,
        ).fit(features, targets, sample_weight=weights * len(weights) / weights.sum())
        gains = predictions(validation, model, {"method": "gain"})
        best_this = -1.0
        for max_move in (450, 1200, 3000, 7000, 30000):
            selected = [correction_candidate(index, query, scores, max_move)
                        for (_, query), scores in zip(validation, gains, strict=True)]
            candidate_gains = np.array([scores[i] if i is not None else -np.inf
                                         for scores, i in zip(gains, selected, strict=True)])
            destination = np.stack([query.points[i] if i is not None else query.old_point
                                   for (_, query), i in zip(validation, selected, strict=True)])
            for fraction in (0.55, 1.0):
                shifted_error = distances(actual, old_points + fraction * (destination - old_points))
                for min_gain in (0.02, 0.06, 0.10, 0.16, 0.23, 0.32):
                    error = np.where(candidate_gains > min_gain, shifted_error, old)
                    score = choose_score(error, cities)
                    best_this = max(best_this, score)
                    if best is None or score > best[0]:
                        cfg = dict(method="gain", max_move=max_move, fraction=fraction, min_gain=min_gain)
                        best = (score, model, cfg, error)
        diagnostics.append(dict(leaves=leaves, round_count=rounds, score=best_this))
        print(f"gain leaves={leaves}: validation={best_this:.4f}", flush=True)
    score, model, config, error = best
    bundle = dict(asset_digests=[file_digest(path) for path in (DENSE_RELEASE, LEARNED_RELEASE)], estimator=model,
                  configuration=config, train_sequences=sorted(train_sequences), validation_score=score,
                  validation_baseline=baseline)
    temp = GAIN_CANDIDATE.with_suffix(".tmp")
    joblib.dump(bundle, temp, compress=3)
    temp.replace(GAIN_CANDIDATE)
    GAIN_REPORT.mkdir(parents=True, exist_ok=True)
    metrics = dict(training_queries=len(train), training_pairs=len(features), validation_queries=len(validation),
                   configuration=config, selection_curve=diagnostics, baseline_score=baseline, reranked_score=score,
                   before=error_summary(old), after=error_summary(error))
    (GAIN_REPORT / "validation.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False), flush=True)


def test(candidate=CANDIDATE, report=REPORT):
    artifact = joblib.load(candidate)
    if artifact["asset_digests"] != [file_digest(path) for path in (DENSE_RELEASE, LEARNED_RELEASE)]:
        raise ValueError("Dataset model artifacts changed")
    index = load_index()
    queries = records("test")
    if set(artifact["train_sequences"]).intersection(row["sequence_id"] for row, _ in queries):
        raise ValueError("The test contains a reranker training sequence")
    old_rows = {row["image_id"]: row for row in read_rows(FRESH_REPORT / "predictions.csv")}
    if set(old_rows) != {row["image_id"] for row, _ in queries}:
        raise ValueError("The holdout differs from the previous comparison")
    config = artifact["configuration"]
    points = evaluate(index, queries, predictions(queries, artifact["estimator"], config), config)
    old_points = np.stack([q.old_point for _, q in queries])
    published_points = np.asarray([
        [float(old_rows[row["image_id"]][f"final_{field}"]) for field in ("latitude", "longitude")]
        for row, _ in queries
    ])
    baseline_delta = distances(published_points, old_points)
    actual = actual_points(queries)
    errors = distances(actual, points)
    old_errors = distances(actual, old_points)
    rows = []
    for i, (row, query) in enumerate(queries):
        old = old_rows[row["image_id"]]
        if query.city != old["final_city"] or baseline_delta[i] > 2:
            raise ValueError(f"Baseline parity check failed for {row['image_id']}")
        rows.append(dict(
            image_id=row["image_id"], sequence_id=row["sequence_id"], city=row["city"],
            spatial_block=row["spatial_block"], predicted_city=query.city,
            latitude=float(row["latitude"]), longitude=float(row["longitude"]),
            baseline_latitude=float(old_points[i, 0]), baseline_longitude=float(old_points[i, 1]),
            dense_error_m=float(old_errors[i]), final_error_m=float(errors[i]),
            predicted_latitude=float(points[i, 0]), predicted_longitude=float(points[i, 1]),
            old_failure_stage=old["failure_stage"], changed_point=bool(np.any(points[i] != old_points[i])),
        ))

    grouping = {}
    for city in {row["city"] for row in rows}:
        subset = [row for row in rows if row["city"] == city]
        grouping[city] = {"images": len(subset), "before": error_summary([r["dense_error_m"] for r in subset]),
                          "after": error_summary([r["final_error_m"] for r in subset])}
    metrics = {
        "images": len(rows), "before": error_summary(old_errors), "after": error_summary(errors),
        "max_baseline_coordinate_delta_m": float(baseline_delta.max()),
        "city_correct": sum(row["city"] == row["predicted_city"] for row in rows),
        "paired_bootstrap_95": paired_intervals(rows), "by_city": grouping,
        "rescued": sum(row["final_error_m"] <= 1000 < row["dense_error_m"] for row in rows),
        "regressed": sum(row["dense_error_m"] <= 1000 < row["final_error_m"] for row in rows),
        "rescue_by_old_failure": dict(Counter(
            row["old_failure_stage"] for row in rows if row["final_error_m"] <= 1000 < row["dense_error_m"]
        )),
    }
    exported = [{("baseline_error_m" if key == "dense_error_m" else key): value for key, value in row.items()}
                for row in rows]
    write_rows(report / "test_predictions.csv", list(exported[0]), exported)
    (report / "test.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("fit", "test", "gain-fit", "gain-test"))
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        actions = {"fit": fit, "test": test, "gain-fit": fit_gain, "gain-test": lambda: test(GAIN_CANDIDATE, GAIN_REPORT)}
        actions[args.stage]()
