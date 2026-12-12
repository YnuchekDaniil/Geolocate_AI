"""Calibrate the Minsk neighborhood ranker without looking at the new holdout."""

import json
from itertools import product

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from evaluation.benchmark_belarus_extended_words import old_evidence, recovered_baseline
from evaluation.benchmark_belarus_geometry_consensus import comparison
from evaluation.benchmark_belarus_spatial_ranking import baseline_inputs, descriptors, gallery_fields, gallery_scores
from evaluation.train_belarus import distances
from models.belarus_minsk_reranker import RELEASE, SCHEMA, describe, select
from models.belarus_spatial_ranking import coordinates
from utils import ROOT

OUT = ROOT / "output/belarus_minsk_reranker"


def examples(split, gallery, extra, settings, assets):
    plan, base, extra_scores, guesses = baseline_inputs(split, extra, settings)
    ids = list(plan["image_ids"])
    base = recovered_baseline(split, ids, base)
    late = json.loads((ROOT / "output/belarus_dense_geometry_recheck/late_geometry_live.json").read_text())
    for row in late[split]:
        candidate = row["candidate"]
        base[ids.index(row["image_id"])] = candidate["latitude"], candidate["longitude"]
    xy, extra_xy = coordinates(gallery), coordinates(extra)
    geometry = old_evidence(split, plan, gallery)
    result = {}
    for offset, dino, salad in gallery_scores(split, plan, gallery, extra, assets):
        for j in range(len(dino)):
            i = offset + j
            if guesses[i] != "Minsk" or plan["paused"][i]:
                continue
            sources = ((gallery, xy, dino[j]), (gallery, xy, salad[j]), (extra, extra_xy, extra_scores[i]))
            result[i] = describe(base[i], sources, *geometry[i])
        if (offset // 40) % 4 == 0:
            print(f"{split}: {offset + len(dino)}/{len(base)}", flush=True)
    return plan, base, result


def training_pairs(plan, records):
    pairs = {}
    for i, (points, features, _) in records.items():
        errors = distances(np.broadcast_to(plan["truth"][i], points.shape), points)
        first, second = np.nonzero((errors[:, None] <= 1100) & (errors[None, :] > 1100)
                                   & (errors[None, :] - errors[:, None] >= 250))
        if len(first):
            pairs[i] = features[first] - features[second]
    return pairs


def fit(pairs, indices, regularization):
    selected = [pairs[i] for i in indices if i in pairs]
    x = np.concatenate(selected)
    scale = np.maximum(x.std(axis=0), .1)
    weights = np.concatenate([np.full(len(row), 1. / len(row)) for row in selected])
    classifier = LogisticRegression(C=regularization, fit_intercept=False).fit(
        np.vstack((x, -x)) / scale, np.r_[np.ones(len(x)), np.zeros(len(x))],
        sample_weight=np.tile(weights, 2))
    return classifier.coef_[0], scale


def calibrate(plan, base, records):
    pairs = training_pairs(plan, records)
    before = distances(plan["truth"], base)
    target = plan["city"] == "Minsk"
    indices = np.flatnonzero(target)
    series = plan["sequence_ids"]
    blocks = plan["spatial_blocks"][indices]
    n_splits = min(5, len(np.unique(blocks)))
    if n_splits < 2:
        raise ValueError("Two or more validation blocks are required")
    best = None
    best_points = base
    chosen = None
    alternative = None
    for c in (.04, .15, .6):
        folds = []
        for training, validation in GroupKFold(n_splits).split(indices, groups=blocks):
            train, val = indices[training], indices[validation]
            train = train[~np.isin(series[train], series[val])]
            folds.append((val, fit(pairs, train, c)))
        for gate in product((.05, .2, .4, .7, 1.0, 1.5, 2.), (1000, 2200, 4000, 7000), (.25, .45, .65, 1.)):
            points = base.copy()
            for fold, model in folds:
                for i in fold:
                    if i in records:
                        points[i] = select(records[i], *model, *gate)
            error = distances(plan["truth"], points)
            gain = int((error[target] <= 1000).sum() - (before[target] <= 1000).sum())
            changes = int(np.any(points != base, axis=1).sum())
            if changes >= 2:
                key = (gain, -float(np.median(error[target])), -float(np.median(error)), -changes)
                if alternative is None or key > alternative[0]:
                    alternative = key, (c, gate), points
            if gain <= 0 or np.median(error[target]) > np.median(before[target]) or np.median(error) > np.median(before):
                continue
            key = gain, -float(np.median(error[target])), -changes
            if best is None or key > best:
                chosen, best, best_points = (c, gate), key, points
    if chosen is None and alternative is not None:
        _, chosen, best_points = alternative
    model = fit(pairs, indices, chosen[0]) if chosen else None
    return chosen, model, best_points, len(pairs)


def apply(base, observations, model, chosen):
    updated = base.copy()
    if model is not None:
        for i, row in observations.items():
            updated[i] = select(row, *model, *chosen[1])
    return updated


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    gallery, extra, settings = gallery_fields()
    assets = descriptors(gallery)
    plan, base, observations = examples("val", gallery, extra, settings, assets)
    chosen, model, adjusted, anchors = calibrate(plan, base, observations)
    validation = comparison(plan, base, adjusted)
    print(f"Frozen: {chosen}, {anchors} labeled queries; "
          f"validation rescued {validation['rescued']}; lost {validation['lost']}", flush=True)
    if model is not None:
        RELEASE.parent.mkdir(exist_ok=True)
        np.savez_compressed(RELEASE, schema=SCHEMA, weights=model[0], scale=model[1], gate=chosen[1])
    plan, base, observations = examples("test", gallery, extra, settings, assets)
    after = apply(base, observations, model, chosen)
    report = comparison(plan, base, after)
    nearest = np.asarray([min(distances(np.broadcast_to(plan["truth"][i], row[0].shape), row[0]))
                          for i, row in observations.items() if plan["city"][i] == "Minsk"])
    result = dict(settings=chosen, training_queries=anchors, validation=validation, test=report,
                  minsk_with_candidate_within_km=int((nearest <= 1000).sum()), minsk_reranked=len(nearest))
    (OUT / "archived.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Test: rescued {report['rescued']}; lost {report['lost']}; "
          f"median {report['before']['median_m']:.0f} -> {report['after']['median_m']:.0f} m", flush=True)


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
