import hashlib
from dataclasses import dataclass

import numpy as np

from models.belarus_geometry import geometric_evidence, reference_features
from models.dense_belarus import distance_matrix_m, nearby_candidates
from models.finetuned_retrieval import estimate_dense, geometry_candidates, learned_city, verified_position
from utils import DATASET, ROOT

WORK = DATASET / "belarus_reranker_v1"
BASELINE_DISTANCE_COLUMN = 10
GEOMETRY_SUPPORT_COLUMN = BASELINE_DISTANCE_COLUMN + 1


@dataclass
class CandidateSet:
    rows: np.ndarray
    features: np.ndarray
    points: np.ndarray
    distances: np.ndarray
    city: str
    old_point: np.ndarray
    old_ranked: np.ndarray
    geometry_verified: bool


def file_digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def candidate_features(index, config, sift, words, raw, projected, city_margin, logits, query_vlad,
                       excluded=None, use_blas=False):
    predicted_city = str(learned_city(city_margin, logits, config["city_weight"]))
    raw = np.asarray(raw, dtype=np.float32)
    mixed = (1 - config["metric_weight"]) * raw + config["metric_weight"] * projected
    local = words.similarities(sift[1])
    if excluded is not None:
        raw = np.where(excluded, -1e6, raw)
        projected = np.where(excluded, -1e6, projected)
        mixed = np.where(excluded, -1e6, mixed)
        local = np.where(excluded, -1e6, local)
    local_rank = np.argsort(-local)[:28]
    rows = geometry_candidates(index, raw, mixed, predicted_city, local_rank[local[local_rank] > 0])
    if excluded is not None:
        rows = rows[~excluded[rows]]

    def evidence(i):
        ref = reference_features(str(index["image_ids"][i]), ROOT / str(index["paths"][i]))
        return geometric_evidence(sift, ref, use_blas=use_blas)

    geometry = np.asarray([evidence(row) for row in rows], dtype=np.float32)
    old_point, old_ranked = estimate_dense(index, mixed, predicted_city, config)
    old_city = predicted_city
    verified = verified_position(index, rows, geometry[:, 0], config["threshold"], config["margin"])
    if verified is not None:
        old_city, old_point, confirmed = verified
        city_ranked = nearby_candidates(index, mixed, index["cities"] == old_city)
        old_ranked = np.asarray(list(dict.fromkeys(np.concatenate((confirmed, city_ranked)))))
    points = np.column_stack((index["latitudes"][rows], index["longitudes"][rows]))
    pairwise = distance_matrix_m(points)
    distance_to_old = distance_matrix_m(np.vstack((old_point, points)))[0, 1:]
    cities = index["cities"][rows]
    sequences = index["sequence_ids"][rows]
    raw, projected, mixed, local = (array[rows] for array in (raw, projected, mixed, local))
    local /= max(float(local.max()), 1)
    local_weight = np.exp((mixed - mixed.max()) / 0.075)
    same_seq = sequences[:, None] == sequences[None, :]
    columns = [
        raw, projected, mixed, local,
        raw - raw.max(), projected - projected.max(), mixed - mixed.max(),
        cities == predicted_city, cities == old_city, np.full(len(rows), abs(city_margin)),
        np.log1p(distance_to_old),
        *geometry.T,
    ]
    for radius in (150, 450, 1000):
        neighborhood = (pairwise <= radius) & ~same_seq
        columns.extend((
            neighborhood.sum(axis=1),
            neighborhood @ local_weight,
            neighborhood @ np.log1p(geometry[:, 0]),
            neighborhood @ local,
        ))
    bins = (index["embeddings"][rows].reshape(len(rows), 32, 384) *
            query_vlad.reshape(1, 32, 384)).sum(axis=2)
    features = np.column_stack((*columns, bins)).astype(np.float32)
    return CandidateSet(rows, features, points, pairwise, old_city, old_point, old_ranked, verified is not None)


def pick_location(index, query, probabilities, config):
    if config.get("method") == "gain":
        selected = correction_candidate(index, query, probabilities, config["max_move"])
        if selected is None or probabilities[selected] <= config["min_gain"]:
            return query.old_point, query.old_ranked
        point = query.old_point + config["fraction"] * (query.points[selected] - query.old_point)
        return point, np.asarray(list(dict.fromkeys([query.rows[selected], *query.old_ranked])))
    eligible = index["cities"][query.rows] == query.city
    scores = np.where(eligible, probabilities, 0.0)
    if scores.max(initial=0) < config["min_probability"] or (config["keep_verified"] and query.geometry_verified):
        return query.old_point, query.old_ranked
    weights = scores ** config["power"]
    order = np.argsort(-weights, kind="stable")
    # Preserve a single vote per capture sequence, including during aggregation.
    seen = set()
    kept = []
    for i in order:
        if weights[i] == 0:
            break
        sequence = index["sequence_ids"][query.rows[i]]
        if sequence not in seen:
            kept.append(i)
            seen.add(sequence)
    if not kept:
        return query.old_point, query.old_ranked
    kept = np.asarray(kept)
    neighborhood = query.distances[np.ix_(kept, kept)] <= config["radius"]
    combined = weights[kept] + config["neighbor_weight"] * ((neighborhood @ weights[kept]) - weights[kept])
    selected = np.argmax(combined)
    peers = kept[neighborhood[selected]]
    point = np.average(query.points[peers], axis=0, weights=weights[peers])
    rank = np.asarray(list(dict.fromkeys(np.concatenate((query.rows[peers], query.rows[kept], query.old_ranked)))))
    return point, rank


def correction_candidate(index, query, gains, max_move):
    if query.geometry_verified:
        return None
    eligible = ((index["cities"][query.rows] == query.city) &
                (query.features[:, BASELINE_DISTANCE_COLUMN] <= np.log1p(max_move)))
    if not eligible.any():
        return None
    return int(np.argmax(np.where(eligible, gains, -np.inf)))


def candidate_scores(estimator, config, features):
    if config.get("method") == "gain":
        return estimator.predict(features)
    return estimator.predict_proba(features)[:, 1]
