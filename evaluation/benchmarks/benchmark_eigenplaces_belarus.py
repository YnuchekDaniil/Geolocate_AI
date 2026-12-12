import argparse
import json
from itertools import product

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from evaluation.belarus import error_summary
from evaluation.benchmark_fresh_belarus import REPORT as FRESH, paired_intervals
from evaluation.benchmark_scene_consensus import sample_data
from evaluation.city_coverage import read_rows, write_rows
from evaluation.finetune_belarus import coordinates_in_meters
from evaluation.mine_geometric_pairs import BASE, DENSE, REPORT, WORK, index_and_teacher
from evaluation.train_belarus import coords, distances
from evaluation.train_belarus_reranker import records
from evaluation.train_spatial_belarus import quality
from evaluation.train_verified_belarus import base_inputs, match_graph
from models.belarus_reranker import file_digest
from models.dense_belarus import distance_matrix_m, nearby_candidates, refine_location
from models.eigenplaces_belarus import WEIGHTS, combine_scores, estimate_unverified, propose_city, score_against_gallery

CANDIDATE = WORK / "eigenplaces_candidate.npz"


def read_features(split, ids):
    with np.load(WORK / f"eigenplaces_{split}.npz", allow_pickle=False) as data:
        if not np.array_equal(ids, data["ids"]) or data["weights"].item() != file_digest(WEIGHTS):
            raise ValueError(f"Stale EigenPlaces vectors for {split}")
        return data["features"]


def gallery_inputs(split):
    index, teacher = index_and_teacher()
    ids, data = sample_data(split)
    _, raw, learned, config = base_inputs(index, data, teacher)
    baseline = (1 - config["metric_weight"]) * raw + config["metric_weight"] * learned
    known = {row["image_id"]: (row, query) for row, query in records(split)}
    if set(ids) != known.keys():
        raise ValueError("Different controls for the two models")
    table = [known[i] for i in ids]
    labels = np.asarray([row["city"] for row, _ in table])
    places = np.asarray([[float(row["latitude"]), float(row["longitude"])] for row, _ in table])
    old = np.stack([query.old_point for _, query in table])
    old_cities = np.asarray([query.city for _, query in table])
    verified = np.asarray([query.geometry_verified for _, query in table])
    query_features = read_features(split, ids)
    return index, table, places, labels, old, old_cities, verified, query_features, baseline


def train_channels(features, index):
    _, pairs = match_graph(index)
    directed = np.concatenate((pairs, pairs[:, ::-1]))
    first, second = directed.T
    same_city = index["cities"][first, None] == index["cities"]
    same_sequence = index["sequence_ids"][first, None] == index["sequence_ids"]
    xy = coordinates_in_meters(index)
    far = np.square(xy[first, None] - xy[None, :]).sum(axis=2) >= 400**2
    sim = np.where(same_city & ~same_sequence & far, features[first] @ features.T, -np.inf)
    negatives = np.argpartition(sim, -16, axis=1)[:, -16:]
    reference = torch.from_numpy(features[np.column_stack((second, negatives))])
    queries = torch.from_numpy(features[first])
    _, cities, counts = np.unique(index["cities"][first], return_inverse=True, return_counts=True)
    balance = torch.from_numpy((1 / np.sqrt(counts[cities])).astype(np.float32))
    logits = torch.nn.Parameter(torch.zeros(features.shape[1]))
    optimizer = torch.optim.AdamW([logits], lr=0.04, weight_decay=0.015)
    for _ in range(155):
        optimizer.zero_grad(set_to_none=True)
        scale = (logits - logits.mean()).exp().clamp(0.3, 3)
        similarity = torch.einsum("nd,nkd->nk", F.normalize(queries * scale, dim=-1),
                                  F.normalize(reference * scale, dim=-1))
        loss = (-F.log_softmax(similarity / 0.06, dim=1)[:, 0] * balance).sum() / balance.sum()
        loss = loss + 0.14 * logits.square().mean()
        loss.backward()
        optimizer.step()
    return (logits - logits.mean()).detach().exp().clamp(0.3, 3).numpy()


def best_config(index, places, labels, old, old_cities, verified, query_features, baseline, gallery, weights):
    active = np.flatnonzero(~verified)
    options = (0.022, 0.060, 0.115, None)
    reference = coords(index)
    original_error = distances(places, old)
    best = None
    for trained, scale in product((False, True), (False, True)):
        adapted = gallery * weights if trained else gallery
        eigen = score_against_gallery(query_features, adapted, weights, {"trained": trained})
        eigen_city = {threshold: np.array([propose_city(index, row, c, threshold)
                                          for row, c in zip(eigen, old_cities, strict=True)]) for threshold in options}
        for blend in (0.22, 0.44, 0.68, 0.86, 1.0):
            recipe = dict(blend=blend, trained=trained, scale=scale)
            scores = combine_scores(baseline, eigen, recipe)
            city_options = []
            for i in active:
                ranked = [nearby_candidates(index, scores[i], mask)
                          for mask in (index["cities"] == old_cities[i], index["cities"] != old_cities[i])]
                city_options.append([(reference[r], scores[i, r], distance_matrix_m(reference[r])) for r in ranked])
            for radius, neighbors, raw_temperature in ((300, 12, 0.032), (650, 20, 0.047), (1100, 32, 0.065)):
                config = dict(recipe, radius_m=radius, neighbors=neighbors,
                              temperature=raw_temperature * (7 if scale else 1), anchor_fraction=0.0)
                locations = np.stack([[refine_location(*loc, (0, 0), config) for loc in row] for row in city_options])
                for threshold, cap in product(options, (3800, 1e6)):
                    cities = old_cities.copy()
                    cities[active] = eigen_city[threshold][active]
                    switched = cities[active] != old_cities[active]
                    points = old.copy()
                    proposed = locations[np.arange(len(active)), switched.astype(int)]
                    retained = ~switched & (distances(old[active], proposed) > cap)
                    points[active] = np.where(retained[:, None], old[active], proposed)
                    error = distances(places, points)
                    value = 0.94 * quality(error, labels) + 0.06 * np.mean(cities == labels)
                    if best is None or value > best[0]:
                        best = value, dict(config, switch_margin=threshold, max_move=cap), error, int((cities == labels).sum())
        print(f"EigenPlaces validation: trained={trained} scale={scale}; best={best[0]:.5f}", flush=True)
    return original_error, best


def fit():
    index, _, places, labels, old, old_cities, verified, query, baseline = gallery_inputs("val")
    gallery = read_features("gallery", index["image_ids"])
    weights = train_channels(gallery, index)
    before, (score, config, after, correct) = best_config(index, places, labels, old, old_cities, verified,
                                                       query, baseline, gallery, weights)
    result = dict(before=error_summary(before), after=error_summary(after), correct_city_before=int((old_cities == labels).sum()),
                  correct_city_after=correct, score=score, baseline_score=0.94 * quality(before, labels) + 0.06 * np.mean(old_cities == labels),
                  validation_queries=len(places), configuration=config)
    address = CANDIDATE.with_suffix(".tmp.npz")
    reference = gallery * weights if config["trained"] else gallery
    np.savez_compressed(address, gallery=reference, weights=weights, configuration=json.dumps(config),
                        dense_sha256=file_digest(DENSE), base_sha256=file_digest(BASE), eigen_sha256=file_digest(WEIGHTS))
    address.replace(CANDIDATE)
    (REPORT / "eigen_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


def test():
    index, table, places, labels, old, old_cities, verified, query, baseline = gallery_inputs("test")
    with np.load(CANDIDATE, allow_pickle=False) as data:
        for key, path in (("dense_sha256", DENSE), ("base_sha256", BASE), ("eigen_sha256", WEIGHTS)):
            if data[key].item() != file_digest(path):
                raise ValueError(f"Unexpected artifact {key}")
        config = json.loads(data["configuration"].item())
        eigen = score_against_gallery(query, data["gallery"], data["weights"], config)
    reference = coords(index)
    points, cities = old.copy(), old_cities.copy()
    rankings = [entry.old_ranked for _, entry in table]
    prior_rankings = rankings.copy()
    for i in np.flatnonzero(~verified):
        actual = estimate_unverified(index, reference, baseline[i], eigen[i], old_cities[i], old[i], config)
        if actual is not None:
            cities[i], points[i], rankings[i] = actual
    published = {r["image_id"]: r for r in read_rows(FRESH / "predictions.csv")}
    before_points = np.asarray([[float(published[row["image_id"]][f"final_{key}"]) for key in ("latitude", "longitude")]
                                for row, _ in table])
    if distances(before_points, old).max() > 2:
        raise ValueError("Old forecasts differ from published baseline")
    first, second = distances(places, before_points), distances(places, points)
    def closest_ranked(order):
        results = []
        for place, ordered in zip(places, order, strict=True):
            seen = {}
            for idx in ordered:
                seen.setdefault(index["sequence_ids"][idx], idx)
                if len(seen) == 20:
                    break
            candidates = reference[list(seen.values())]
            results.append(float(distances(np.broadcast_to(place, candidates.shape), candidates).min()))
        return np.asarray(results)
    prior_recall, next_recall = closest_ranked(prior_rankings), closest_ranked(rankings)
    rows = [dict(image_id=r["image_id"], sequence_id=r["sequence_id"], city=r["city"], spatial_block=r["spatial_block"],
                 latitude=places[i, 0], longitude=places[i, 1], baseline_latitude=before_points[i, 0],
                 baseline_longitude=before_points[i, 1], baseline_city=old_cities[i], predicted_latitude=points[i, 0],
                 predicted_longitude=points[i, 1], predicted_city=cities[i], dense_error_m=first[i], final_error_m=second[i],
                 nearest_before_top20_m=prior_recall[i], nearest_after_top20_m=next_recall[i])
            for i, (r, _) in enumerate(table)]
    report = dict(images=len(rows), before=error_summary(first), after=error_summary(second),
                  city_before=int((old_cities == labels).sum()), city_after=int((cities == labels).sum()),
                  retrieval_top20=dict(within_1km_before=int((prior_recall <= 1000).sum()),
                                       within_1km_after=int((next_recall <= 1000).sum()),
                                       within_500m_before=int((prior_recall <= 500).sum()),
                                       within_500m_after=int((next_recall <= 500).sum())),
                  rescued=int(((first > 1000) & (second <= 1000)).sum()),
                  regressed=int(((first <= 1000) & (second > 1000)).sum()),
                  paired_bootstrap_95=paired_intervals(rows), configuration=config,
                  by_city={city: dict(images=int((labels == city).sum()), before=error_summary(first[labels == city]),
                                     after=error_summary(second[labels == city])) for city in np.unique(labels)})
    exported = [{("baseline_error_m" if key == "dense_error_m" else key): value for key, value in row.items()} for row in rows]
    write_rows(REPORT / "eigen_predictions.csv", list(exported[0]), exported)
    (REPORT / "eigen_test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("fit", "test"))
    args = p.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        (fit if args.stage == "fit" else test)()
