"""Compare SALAD to geometric reranking supported by independent capture sequences."""
import json
from itertools import product

import numpy as np

from evaluation.belarus import error_summary
from evaluation.benchmark_belarus_salad import REPORT as SALAD_REPORT, load, locate
from evaluation.benchmark_fresh_belarus import paired_intervals
from evaluation.train_belarus import distances
from evaluation.verify_belarus_salad import geometry_inputs
from models.belarus_salad import WORK
from models.dense_belarus import RELEASE as DENSE
from models.repeat_drives import GALLERY as REPEAT
from utils import DATASET, ROOT

OUTPUT = ROOT / "output/belarus_salad_consensus"


def gallery():
    fields = ("image_ids", "cities", "latitudes", "longitudes", "sequence_ids")
    street = DATASET / "belarus_street_gaps_v1/gallery.npz"
    with np.load(DENSE) as dense, np.load(REPEAT) as repeat, np.load(street) as extra:
        index = {name: np.concatenate([source[name] for source in (dense, repeat, extra)]) for name in fields}
    with np.load(WORK / "adaptation.npz") as reference:
        if not np.array_equal(index["image_ids"], reference["ids"]):
            raise ValueError("Gallery differs from the original SALAD experiment")
    return index


def proposals(index, rows, support, radius, threshold):
    cities = index["cities"][rows]
    sequences = index["sequence_ids"][rows]
    points = np.column_stack((index["latitudes"][rows], index["longitudes"][rows]))
    valid = np.flatnonzero(support >= threshold)
    if not valid.size:
        return []
    proposals = []
    for row in valid:
        meters = distances(np.broadcast_to(points[row], points.shape), points)
        neighbors = valid[(meters[valid] <= radius) & (cities[valid] == cities[row])]
        representatives = {}
        for i in sorted(neighbors, key=lambda i: -support[i]):
            representatives.setdefault(sequences[i], i)
        selected = np.array(list(representatives.values()))
        weights = support[selected] ** 2
        position = np.average(points[selected], axis=0, weights=weights)
        proposals.append((weight_score(support[selected]), cities[row], position, len(selected), points[row]))
    return sorted(proposals, key=lambda row: -row[0])


def weight_score(support):
    return float(support[0] + 0.6 * support[1:3].sum())


def apply(plan, points, cities, choices, margin, cross_support, same_support, max_move):
    points, cities = points.copy(), cities.copy()
    changed = np.zeros(len(points), dtype=bool)
    for i, candidates in enumerate(choices):
        if plan["paused"][i] or not candidates:
            continue
        score, city, point, series, anchor = candidates[0]
        rivals = [row for row in candidates[1:] if distances(anchor[None], row[4][None])[0] > 300]
        if rivals and score - rivals[0][0] < margin:
            continue
        if city != cities[i]:
            if series < cross_support:
                continue
        elif series < same_support or distances(points[i:i + 1], point[None])[0] > max_move:
            continue
        points[i], cities[i], changed[i] = point, city, True
    return points, cities, changed


def evaluate(plan, points, cities):
    error = distances(plan["truth"], points)
    summary = error_summary(error)
    summary["correct_city"] = int(np.sum(plan["city"] == cities))
    return summary, error


def main():
    index = gallery()
    params = json.loads((SALAD_REPORT / "validation.json").read_text(encoding="utf-8"))["chosen"]["configuration"]
    variant = params["candidate"][0]
    plan, evidence = load("val")
    points, cities, _ = locate(plan, evidence, params)
    baseline, _ = evaluate(plan, points, cities)
    validation_size = len(points)

    def key(summary):
        return (summary["within"]["1000"], summary["correct_city"], -summary["median_m"], summary["within"]["100"])

    best_key, config, validation = key(baseline), None, baseline
    best_changed_key, best_changed = None, None
    rows, support = geometry_inputs("val", variant)
    for radius, threshold in product((100, 220), (10, 13, 16)):
        choices = [proposals(index, r, s, radius, threshold) for r, s in zip(rows, support, strict=True)]
        for gate in product((3, 6), (2, 3), (2,), (1500, 5000)):
            adjusted, predicted, changes = apply(plan, points, cities, choices, *gate)
            summary, _ = evaluate(plan, adjusted, predicted)
            if changes.any() and (best_changed_key is None or key(summary) > best_changed_key):
                best_changed_key = key(summary)
                best_changed = dict(configuration=(radius, threshold, *gate), changed=int(changes.sum()), metrics=summary)
            if key(summary) > best_key:
                best_key, config, validation = key(summary), (radius, threshold, *gate), summary
    plan, evidence = load("test")
    points, cities, _ = locate(plan, evidence, params)
    before, initial_error = evaluate(plan, points, cities)
    changed = np.zeros(len(points), dtype=bool)
    after, error = before, initial_error
    rows, support = geometry_inputs("test", variant)
    if config is not None:
        choices = [proposals(index, r, s, *config[:2]) for r, s in zip(rows, support, strict=True)]
        adjusted, predicted, changed = apply(plan, points, cities, choices, *config[2:])
        after, error = evaluate(plan, adjusted, predicted)
    records = [dict(image_id=str(image_id), city=str(city), spatial_block=str(block), dense_error_m=float(old),
                    final_error_m=float(new), changed=bool(selected))
               for image_id, city, block, old, new, selected in zip(plan["image_ids"], plan["city"], plan["spatial_blocks"],
                                                                  initial_error, error, changed, strict=True)]
    candidate_coords = np.stack((index["latitudes"][rows], index["longitudes"][rows]), axis=-1)
    truths = np.broadcast_to(plan["truth"][:, None, :], candidate_coords.shape)
    meters = distances(truths.reshape(-1, 2), candidate_coords.reshape(-1, 2)).reshape(rows.shape)
    missed = (initial_error > 1000) & ~plan["paused"]
    report = dict(configuration=dict(zip(("radius_m", "threshold", "margin", "cross_sequences",
                                          "same_sequences", "max_move_m"), config)) if config else None,
                  validation=dict(images=validation_size, before=baseline, after=validation,
                                  best_variant_that_changed_a_prediction=best_changed),
                  test=dict(images=len(points), before=before, after=after, changed=int(changed.sum()),
                            missed_unverified=int(missed.sum()),
                            nearby_in_shortlist=int((missed & (meters <= 1000).any(axis=1)).sum()),
                            nearby_in_shortlist_with_sift=int((missed & ((meters <= 1000) & (support > 0)).any(axis=1)).sum()),
                            paired_95=paired_intervals(records)["paired_improvement"]),
                  predictions=records)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "predictions"}, indent=2))


if __name__ == "__main__":
    main()
