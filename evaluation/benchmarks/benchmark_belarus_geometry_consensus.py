"""Test whether jointly verified references can recover local retrieval misses."""
import json
from itertools import product

import numpy as np
from threadpoolctl import threadpool_limits

from evaluation.belarus import error_summary
from evaluation.benchmark_belarus_expanded_geometry import OUTPUT as CACHE
from evaluation.benchmark_belarus_spatial_ranking import baseline_inputs, gallery_fields, quality
from evaluation.benchmark_fresh_belarus import paired_intervals
from evaluation.train_belarus import distances
from models.belarus_geometry_consensus import neighborhoods
from utils import ROOT

OUTPUT = ROOT / "output/belarus_geometry_consensus"


def data(split, extra, coverage):
    plan, base, _, _ = baseline_inputs(split, extra, coverage)
    archive = json.loads((CACHE / f"{split}_evidence.json").read_text(encoding="utf-8"))
    if not np.array_equal(archive["ids"], plan["image_ids"]):
        raise ValueError(f"{split} geometry cache belongs to another split")
    evidence = [() if paused else values for paused, values in zip(plan["paused"], archive["observations"], strict=True)]
    return plan, base, evidence


def signals(base, evidence, grouping):
    points = base.copy()
    support = np.zeros((len(base), 3))
    for i, observation in enumerate(evidence):
        guess = neighborhoods(observation, *grouping)
        if guess is not None:
            points[i], *support[i], _ = guess
    return points, support, distances(base, points)


def apply(base, summarized, gate):
    points, support, shift = summarized
    threshold, margin, peak, cap, fraction = gate
    use = (support[:, 0] >= threshold) & (support[:, 1] >= margin) & (support[:, 2] >= peak) & (shift <= cap)
    return np.where(use[:, None], base + (points - base) * fraction, base)


def comparison(plan, base, updated):
    before, after = (distances(plan["truth"], points) for points in (base, updated))
    groups = {c: plan["city"] == c for c in np.unique(plan["city"])}
    paired = [dict(city=str(city), spatial_block=str(block), dense_error_m=old, final_error_m=new)
              for city, block, old, new in zip(plan["city"], plan["spatial_blocks"], before, after, strict=True)]
    return dict(before=error_summary(before), after=error_summary(after),
                changed=int(np.any(base != updated, axis=1).sum()),
                rescued=int(((before > 1000) & (after <= 1000)).sum()),
                lost=int(((before <= 1000) & (after > 1000)).sum()),
                by_city={str(c): dict(before=error_summary(before[m]), after=error_summary(after[m]))
                         for c, m in groups.items()},
                gain_95=paired_intervals(paired)["paired_improvement"])


def calibrate(plan, base, evidence):
    before = distances(plan["truth"], base)
    cities = [plan["city"] == c for c in np.unique(plan["city"])]
    counts = [np.count_nonzero(before[c] <= 1000) for c in cities]
    best, choice = (quality(before), 0), None
    opportunities = 0
    for grouping in product((140., 300., 500.), (5., 8., 11.), (2, 3)):
        aggregated = signals(base, evidence, grouping)
        opportunities = max(opportunities, int((aggregated[1][:, 0] > 0).sum()))
        for gate in product((13., 19., 25., 34.), (3., 6., 10.), (8., 12., 16.), (3500., 8000., 20000.), (.65, 1.)):
            updated = apply(base, aggregated, gate)
            saved = distances(plan["truth"], updated)
            key = quality(saved), -int(np.any(base != updated, axis=1).sum())
            if (key > best and np.median(saved) <= np.median(before)
                    and all(np.count_nonzero(saved[c] <= 1000) >= n for c, n in zip(cities, counts, strict=True))):
                best, choice = key, (grouping, gate)
    return choice, opportunities


def main():
    OUTPUT.mkdir(exist_ok=True)
    gallery, extra, coverage = gallery_fields()
    del gallery
    plan, base, evidence = data("val", extra, coverage)
    choice, opportunities = calibrate(plan, base, evidence)
    updated = apply(base, signals(base, evidence, choice[0]), choice[1]) if choice else base
    validation = comparison(plan, base, updated)
    print(f"Validation: {choice}, {opportunities} queries with multi-reference support", flush=True)
    plan, base, evidence = data("test", extra, coverage)
    updated = apply(base, signals(base, evidence, choice[0]), choice[1]) if choice else base
    test = comparison(plan, base, updated)
    (OUTPUT / "test.json").write_text(json.dumps(dict(settings=choice, validation=validation, test=test), indent=2),
                                     encoding="utf-8")
    print(f"Frozen: {test['rescued']} rescued; {test['lost']} lost; median {test['after']['median_m']:.1f} m", flush=True)


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
