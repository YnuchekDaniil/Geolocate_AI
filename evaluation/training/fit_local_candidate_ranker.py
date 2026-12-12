"""Fit a small candidate ranker on validation blocks and audit against the shipped model."""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from evaluation.belarus import error_summary
from evaluation.benchmark_belarus_salad import load, locate, REPORT as SALAD
from evaluation.benchmark_coverage_25 import extra_index, split_inputs, candidates, apply
from evaluation.benchmark_salad_scales import key
from evaluation.coverage_25 import OUTPUT as COVERAGE
from evaluation.train_belarus import distances
from utils import ROOT

REPORT = ROOT / "output/local_candidate_ranker"


def examples(split, index, config, coverage_settings):
    plan, evidence = load(split)
    _, city, _ = locate(plan, evidence, config)
    if split == "val":
        _, base, score, _ = split_inputs(split, index)
        base = apply(base, candidates(plan, base, score, city, index, coverage_settings[0]), *coverage_settings[1:])
    else:
        with np.load(COVERAGE / "new_reference_points.npz") as file:
            if not np.array_equal(file["ids"], plan["image_ids"]):
                raise ValueError("Reference test and baseline differ")
            base = file["points"]
    variant, hub, _, blend = config["candidate"]
    same = np.moveaxis(evidence["cities"][variant, hub, :, blend], 1, 0) == city[:, None, None]
    i, j = np.indices(same.shape[:2])
    index = i, j, same.argmax(axis=2)
    point = np.moveaxis(evidence["coordinates"][variant, hub, :, blend], 1, 0)[index]
    gain = np.moveaxis(evidence["gains"][variant, hub, :, blend], 1, 0)[index]
    support = np.moveaxis(evidence["support"][variant, hub, :, blend], 1, 0)[index]
    point = np.concatenate((base[:, None], point), axis=1)
    size = point.shape[:2]
    matrix = []
    for k in range(size[1]):
        anchor = np.broadcast_to(point[:, k:k+1], point.shape)
        matrix.append(distances(anchor.reshape(-1, 2), point.reshape(-1, 2)).reshape(size))
    separation = np.stack(matrix, axis=1)
    context = np.concatenate((np.zeros((size[0], 1, 4)), np.dstack((support, gain))), axis=1)
    features = np.dstack((np.log1p(separation[:, 0]), (separation <= 500).sum(axis=2),
                          (separation <= 1000).sum(axis=2), context,
                          np.broadcast_to(np.arange(size[1]), size),
                          np.broadcast_to((city == "Minsk")[:, None], size)))
    truth = np.broadcast_to(plan["truth"][:, None], point.shape)
    error = distances(truth.reshape(-1, 2), point.reshape(-1, 2)).reshape(size)
    allowed = ~plan["paused"][:, None] & (separation[:, 0] <= 7500)
    allowed[:, 0] = True
    return plan, point, features, error, allowed


def fit(features, errors, allowed):
    x = features[allowed]
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=0.2, max_iter=500).fit(scaler.transform(x), errors[allowed] <= 1000)
    return scaler, model


def likelihood(features, allowed, scaler, model):
    result = np.full(allowed.shape, -np.inf)
    result[allowed] = model.predict_proba(scaler.transform(features[allowed]))[:, 1]
    return result


def select(scores, gate):
    best = scores.argmax(axis=1)
    gain = scores[np.arange(len(scores)), best] - scores[:, 0]
    return np.where(gain > gate, best, 0)


def main():
    index = extra_index()
    config = json.loads((SALAD / "validation.json").read_text(encoding="utf-8"))["chosen"]["configuration"]
    coverage = json.loads((COVERAGE / "new_reference_test.json").read_text(encoding="utf-8"))["settings"]
    plan, _, features, errors, allowed = examples("val", index, config, coverage)
    oof = np.empty_like(errors)
    groups = np.char.add(plan["city"].astype(str), plan["spatial_blocks"].astype(str))
    for train, valid in GroupKFold(5).split(features, groups=groups):
        oof[valid] = likelihood(features[valid], allowed[valid], *fit(features[train], errors[train], allowed[train]))
    val_before = errors[:, 0]
    val_after, gate = val_before, None
    for threshold in (.02, .05, .08, .12, .18, .24):
        result = errors[np.arange(len(errors)), select(oof, threshold)]
        if key(result) > key(val_after):
            val_after, gate = result, threshold
    model = fit(features, errors, allowed)
    _, _, features, errors, allowed = examples("test", index, config, coverage)
    selected = select(likelihood(features, allowed, *model), gate) if gate is not None else np.zeros(len(errors), dtype=int)
    before, after = errors[:, 0], errors[np.arange(len(errors)), selected]
    report = dict(gate=gate,
                  validation=dict(before=error_summary(val_before), after=error_summary(val_after)),
                  test=dict(before=error_summary(before), after=error_summary(after), changed=int((selected != 0).sum()),
                            oracle_within_1km=int((np.where(allowed, errors, np.inf).min(axis=1) <= 1000).sum())))
    REPORT.mkdir(exist_ok=True)
    (REPORT / "test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
