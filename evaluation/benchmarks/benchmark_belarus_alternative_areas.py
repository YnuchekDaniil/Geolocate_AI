"""Evaluate optional alternative map areas on the same frozen local photos."""
import json
from itertools import product

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from evaluation.benchmark_belarus_spatial_ranking import descriptors, fit, gallery_fields, predict, propose, RADII
from evaluation.benchmark_fresh_belarus import paired_intervals
from models.belarus_alternative_areas import area_indices
from utils import ROOT

OUTPUT = ROOT / "output/belarus_alternative_areas"


def choices(examples, scores, minimum, spacing, cap):
    return [area_indices(p, likelihood, minimum, spacing, cap)
            for (p, _, _), likelihood in zip(examples, scores, strict=True)]


def summarize(examples, selections):
    main = np.array([e[2][0] for e in examples])
    alternatives = np.array([min(e[2][selected], default=np.inf)
                             for e, selected in zip(examples, selections, strict=True)])
    best = np.minimum(main, alternatives)
    count = np.array([len(rows) for rows in selections])
    return dict(images=len(main), primary_within_1km=int((main <= 1000).sum()),
                with_alternatives_within_1km=int((best <= 1000).sum()),
                additional_hits=int(((main > 1000) & (best <= 1000)).sum()),
                shown_images=int((count > 0).sum()), alternatives=int(count.sum()),
                best_point_median_m=float(np.median(best)), primary_median_m=float(np.median(main))), main, best


def calibration(plan, proposals):
    groups = np.char.add(plan["city"].astype(str), plan["spatial_blocks"].astype(str))
    best, choice = (-np.inf, 0), None
    for radius, rows in proposals.items():
        oof = [None] * len(rows)
        for train, val in GroupKFold(5).split(rows, groups=groups):
            fitted = fit([rows[i] for i in train])
            for i, score in zip(val, predict([rows[i] for i in val], fitted), strict=True):
                oof[i] = score
        support = [item[1][:, :3].mean(axis=1) for item in rows]
        for method, values, thresholds in (("support", support, (.0, .025, .05, .075, .10)),
                                            ("ranker", oof, (.0, .04, .08, .12, .16))):
            for gate in product(thresholds, (800, 1200, 1700), (5000, 10000, 17500)):
                stats, _, _ = summarize(rows, choices(rows, values, *gate))
                quality = stats["additional_hits"] - .015 * stats["alternatives"], -stats["alternatives"]
                if quality > best:
                    best, choice = quality, (method, radius, *gate)
    return choice, best


def main():
    torch.set_num_threads(4)
    gallery, extra, coverage = gallery_fields()
    assets = descriptors(gallery)
    plan, _, training = propose("val", gallery, extra, coverage, assets)
    settings, quality = calibration(plan, training)
    print(f"Frozen validation settings: {settings}, utility {quality}", flush=True)
    plan, base, probes = propose("test", gallery, extra, coverage, assets)
    method, radius, minimum, spacing, cap = settings
    rows = probes[radius]
    estimator = fit(training[radius])
    naive_scores = [e[1][:, :3].mean(axis=1) for e in rows]
    scores = naive_scores if method == "support" else predict(rows, estimator)
    selections = choices(rows, scores, minimum, spacing, cap)
    result, old, new = summarize(rows, selections)
    naive, _, _ = summarize(rows, choices(rows, naive_scores, 0., spacing, cap))
    paired = [dict(city=str(city), spatial_block=str(block), dense_error_m=primary, final_error_m=best)
              for city, block, primary, best in zip(plan["city"], plan["spatial_blocks"], old, new, strict=True)]
    result.update(settings=settings, naive=naive,
                  by_city={str(city): summarize([row for row, pick in zip(rows, plan["city"], strict=True) if pick == city],
                                               [pick for pick, label in zip(selections, plan["city"], strict=True)
                                                if label == city])[0]
                           for city in np.unique(plan["city"])},
                  gain_95=paired_intervals(paired)["paired_improvement"])
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    points = np.full((len(base), 2, 2), np.nan)
    for i, (row, selected) in enumerate(zip(rows, selections, strict=True)):
        points[i, :len(selected)] = row[0][selected]
    np.savez_compressed(OUTPUT / "points.npz", ids=plan["image_ids"], cities=plan["city"], base=base, areas=points,
                        primary_error=old, best_error=new)
    scaler, ranker = estimator
    np.savez(OUTPUT / "candidate.npz", method=method, settings=settings[1:], center=scaler.mean_, scale=scaler.scale_,
             weight=ranker.coef_[0], intercept=ranker.intercept_[0])
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
