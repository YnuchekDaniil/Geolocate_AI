"""Fit multiscale SALAD consensus on validation and evaluate frozen settings."""
import json
from itertools import product

import numpy as np

from evaluation.belarus import error_summary
from evaluation.benchmark_fresh_belarus import paired_intervals
from evaluation.benchmark_belarus_salad import REPORT as SALAD, load, locate
from evaluation.train_belarus import distances
from models.belarus_scale_consensus import refine_scales
from utils import ROOT

OUTPUT = ROOT / "output/belarus_salad_scales"


def inputs(split):
    plan, evidence = load(split)
    config = json.loads((SALAD / "validation.json").read_text(encoding="utf-8"))["chosen"]["configuration"]
    variant, hub, _, blend = config["candidate"]
    base, city, _ = locate(plan, evidence, config)
    coords = np.moveaxis(evidence["coordinates"][variant, hub, :, blend], 1, 0)
    cities = np.moveaxis(evidence["cities"][variant, hub, :, blend], 1, 0)
    masses = np.moveaxis(evidence["support"][variant, hub, :, blend], 1, 0)
    same = cities == city[:, None, None]
    if np.any(~same.any(axis=2) & ~plan["paused"][:, None]):
        raise ValueError("Missing selected city in the SALAD proposals")
    i, j = np.indices(same.shape[:2])
    return plan, base, coords[i, j, same.argmax(axis=2)], masses[i, j, same.argmax(axis=2)]


def select(plan, base, points, support, radius, votes, gain, cap, shrink):
    active = np.flatnonzero(~plan["paused"])
    result = base.copy()
    for i in active:
        result[i] = refine_scales(base[i], points[i], support[i], radius, votes, gain, cap, shrink)
    return result


def key(error):
    return (int((error <= 1000).sum()), -float(np.median(error)), int((error <= 500).sum()))


def main():
    plan, base, *evidence = inputs("val")
    before = distances(plan["truth"], base)
    best_key, config, validation = key(before), None, before
    for options in product((300, 600, 900), (2, 3, 4), (0, 1), (2500, 6000), (0.5, 1.0)):
        points = select(plan, base, *evidence, *options)
        errors = distances(plan["truth"], points)
        if key(errors) > best_key:
            best_key, config, validation = key(errors), options, errors
    plan, base, *evidence = inputs("test")
    points = select(plan, base, *evidence, *config) if config else base
    baseline = distances(plan["truth"], base)
    after = distances(plan["truth"], points)
    paired = paired_intervals([dict(city=str(city), spatial_block=str(block), dense_error_m=old, final_error_m=new)
                               for city, block, old, new in zip(plan["city"], plan["spatial_blocks"], baseline, after,
                                                               strict=True)])
    report = dict(settings=dict(zip(("radius", "votes", "gain", "cap", "shrink"), config)) if config else None,
                  validation=dict(before=error_summary(before), after=error_summary(validation)),
                  test=dict(before=error_summary(baseline), after=error_summary(after),
                            paired_95=paired["paired_improvement"],
                            changed=int(np.any(points != base, axis=1).sum()),
                            rescued=int(((baseline > 1000) & (after <= 1000)).sum()),
                            regressed=int(((baseline <= 1000) & (after > 1000)).sum())))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez(OUTPUT / "test_points.npz", ids=plan["image_ids"], points=points, baseline=base)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
