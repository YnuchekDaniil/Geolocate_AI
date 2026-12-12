"""Fit selective DINOv2 patch corrections against the current multiscale SALAD baseline."""
import json
from itertools import product

import numpy as np

from evaluation.belarus import error_summary
from evaluation.benchmark_belarus_salad import load, locate, REPORT as SALAD
from evaluation.benchmark_salad_consensus import gallery
from evaluation.benchmark_salad_scales import inputs, key, select, OUTPUT as SCALES
from evaluation.compare_salad_patch_evidence import REPORT
from evaluation.train_belarus import distances


def load_split(split, index, config, scales):
    plan, evidence = load(split)
    _, city, _ = locate(plan, evidence, config)
    if split == "val":
        _, base, proposals, weights = inputs(split)
        base = select(plan, base, proposals, weights, **scales)
    else:
        with np.load(SCALES / "test_points.npz") as source:
            if not np.array_equal(source["ids"], plan["image_ids"]):
                raise ValueError("Current baseline uses a different set of test photos")
            base = source["points"]
    filename = "test_full_scores.npz" if split == "test" else "val_scores.npz"
    with np.load(REPORT / filename) as source:
        if not np.array_equal(source["ids"], plan["image_ids"]):
            raise ValueError("Local match scores use a different set of photos")
        rows = source["rows"]
        scores = source["patch"]
        eligible = source["available"] & (index["cities"][rows] == city[:, None])
    coords = np.stack((index["latitudes"][rows], index["longitudes"][rows]), axis=-1)
    return plan, base, coords, np.where(eligible, scores, 0)


def estimate(base, coords, scores, minimum, margin, cap, shrink):
    choice = scores.argmax(axis=1)
    i = np.arange(len(choice))
    point = coords[i, choice]
    top = scores[i, choice]
    repeated = np.broadcast_to(point[:, None], coords.shape)
    separation = distances(repeated.reshape(-1, 2), coords.reshape(-1, 2)).reshape(scores.shape)
    rival = np.where(separation >= 250, scores, 0).max(axis=1)
    use = (top >= minimum) & (top >= rival * margin) & (distances(base, point) <= cap)
    return np.where(use[:, None], base + shrink * (point - base), base)


def main():
    index = gallery()
    original = json.loads((SALAD / "validation.json").read_text(encoding="utf-8"))["chosen"]["configuration"]
    scales = json.loads((SCALES / "test.json").read_text(encoding="utf-8"))["settings"]
    plan, base, coords, score = load_split("val", index, original, scales)
    error = distances(plan["truth"], base)
    previous, best, settings = error_summary(error), key(error), None
    for candidate in product((7, 10, 13, 17), (1.25, 1.65), (800, 2000, 4000), (.5, 1.)):
        adjusted = estimate(base, coords, score, *candidate)
        adjusted_error = distances(plan["truth"], adjusted)
        if key(adjusted_error) > best:
            best, settings, error = key(adjusted_error), candidate, adjusted_error
    validation = dict(before=previous, after=error_summary(error), settings=settings)
    print("Validation", validation, flush=True)
    plan, base, coords, score = load_split("test", index, original, scales)
    adjusted = estimate(base, coords, score, *settings) if settings else base
    error, adjusted_error = (distances(plan["truth"], points) for points in (base, adjusted))
    result = dict(validation=validation, test=dict(before=error_summary(error), after=error_summary(adjusted_error),
                  changed=int(np.any(adjusted != base, axis=1).sum())))
    (REPORT / "rank_test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
