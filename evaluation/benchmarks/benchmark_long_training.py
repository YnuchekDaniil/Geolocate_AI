import argparse
import json

import numpy as np
import torch
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from evaluation.belarus import error_summary
from evaluation.benchmark_fresh_belarus import paired_intervals
from evaluation.benchmark_repeat_drives import labels
from evaluation.benchmark_street_gaps import (
    SETTINGS as SHORT_SETTINGS, forecast_from_signals, geometry, geometry_signature, load_inputs, representation, retrieval_signals,
)
from evaluation.city_coverage import read_rows, write_rows
from evaluation.street_gaps import REPORT as PREVIOUS_REPORT
from evaluation.train_belarus import distances
from evaluation.train_street_gaps import LONG_REPORT as REPORT, LONG_STEPS, LONG_WORK
from models.dense_belarus import nearby_candidates

CHECKED = REPORT / "validation.json"


def candidate_distances(index, scores, cities, truth, limit=20):
    coords = np.column_stack((index["latitudes"], index["longitudes"]))
    meters = []
    for values, city, point in zip(scores, cities, truth, strict=True):
        ranked = nearby_candidates(index, values, index["cities"] == city)[:limit]
        local = coords[ranked]
        meters.append(float(distances(np.broadcast_to(point, local.shape), local).min()))
    return np.asarray(meters)


def evaluate(data, initial, model, weight, confirmed, diagnosis=False):
    vectors = initial[0] + weight * (model[0] - initial[0])
    logits = initial[1] + weight * (model[1] - initial[1])
    scores, predicted = retrieval_signals(data, vectors, logits)
    summary = forecast_from_signals(data, scores, predicted, confirmed)
    if not diagnosis:
        return summary, None, None
    truth, _ = labels(data["rows"])
    if predicted is None:
        predicted = [past.city for _, past in data["rows"]]
    candidate_error = candidate_distances(data["index"], scores, predicted, truth)
    missing = summary[1] > 1000
    details = dict(top20_within_1km=int((candidate_error <= 1000).sum()),
                   top20_within_500m=int((candidate_error <= 500).sum()),
                   misses_with_near_candidate=int((missing & (candidate_error <= 1000)).sum()),
                   misses_without_near_candidate=int((missing & (candidate_error > 1000)).sum()))
    return summary, details, candidate_error


def correlation(x, y):
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return float(spearmanr(x, y).statistic)


def fit():
    data = load_inputs("val")
    confirmed = geometry(data, "val", True)
    initial = representation(data, 0)
    history = json.loads((REPORT / "training.json").read_text(encoding="utf-8"))
    losses = {row["offset"]: row["loss"] for row in history["history"]}
    start = history["start_epoch"]
    if any(not (LONG_WORK / f"additional_{step:02}.pt").is_file() for step in LONG_STEPS):
        raise ValueError("Expected checkpoints from the full training run")
    selected, trajectory = None, []
    for step in (0, *LONG_STEPS):
        model = representation(data, step, LONG_WORK) if step else initial
        options, fixed_stats, search = [], None, None
        for weight in ((0.4, 0.7, 1.0) if step else (0.0,)):
            diagnostic = weight in (0.0, 1.0)
            (score, errors, _, _), details, _ = evaluate(data, initial, model, weight, confirmed, diagnostic)
            option = dict(step=step, epoch=start + step, weight=weight, score=score, errors=error_summary(errors))
            options.append(option)
            if diagnostic:
                fixed_stats, search = option["errors"], details
            if selected is None or option["score"] > selected["score"]:
                selected = option
        best = max(options, key=lambda row: row["score"])
        trajectory.append(dict(step=step, epoch=start + step, loss=losses.get(step), fixed=fixed_stats,
                               diagnosis=search, best=best))
        print(f"Validation epoch {start + step}: {fixed_stats['within']['1000']} within 1km, "
              f"{search['top20_within_1km']} near references at top 20, best score={best['score']:.5f}", flush=True)
    trained = trajectory[1:]
    epochs = [r["epoch"] for r in trained]
    loss = [r["loss"] for r in trained]
    hits = [r["fixed"]["within"]["1000"] for r in trained]
    closest = [r["diagnosis"]["top20_within_1km"] for r in trained]
    summary = dict(images=len(data["rows"]), selection=selected, trajectory=trajectory,
                   spearman=dict(epoch_vs_loss=correlation(epochs, loss), epoch_vs_hits_1km=correlation(epochs, hits),
                                 loss_vs_hits_1km=correlation(loss, hits), epoch_vs_near_top20=correlation(epochs, closest)),
                   signature=geometry_signature(data))
    CHECKED.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    exported = [dict(epoch=row["epoch"], training_loss=row["loss"], within_500m=row["fixed"]["within"]["500"],
                     within_1km=row["fixed"]["within"]["1000"], median_error_m=row["fixed"]["median_m"],
                     **row["diagnosis"], best_weight=row["best"]["weight"]) for row in trajectory]
    write_rows(REPORT / "epoch_metrics.csv", list(exported[0]), exported)
    print(f"Selected: {json.dumps(selected)}", flush=True)


def test():
    config = json.loads(CHECKED.read_text(encoding="utf-8"))
    data = load_inputs("test")
    if tuple(config["signature"]) != geometry_signature(data):
        raise ValueError("Gallery or epoch 40 weights changed after validation")
    confirmed = geometry(data, "test", True)
    initial = representation(data, 0)
    short = json.loads(SHORT_SETTINGS.read_text(encoding="utf-8"))["trained_selection"]
    selected = config["selection"]
    picks = {
        "epoch40": (initial, 0.0),
        "previous_short": (representation(data, short["step"]), short["weight"]),
        "selected": (representation(data, selected["step"], LONG_WORK) if selected["step"] else initial, selected["weight"]),
        "epoch120": (representation(data, LONG_STEPS[-1], LONG_WORK), 1.0),
    }
    truth, cities = labels(data["rows"])
    rows = [
        dict(image_id=row["image_id"], sequence_id=row["sequence_id"], city=row["city"],
             spatial_block=row["spatial_block"], latitude=truth[i, 0], longitude=truth[i, 1])
        for i, (row, _) in enumerate(data["rows"])
    ]
    previous = {row["image_id"]: row for row in read_rows(PREVIOUS_REPORT / "predictions.csv")}
    base = None
    report = {}
    for name, (model, weight) in picks.items():
        (_, errors, points, predicted), search, nearest = evaluate(data, initial, model, weight, confirmed, diagnosis=True)
        if base is None:
            expected = np.asarray([[float(previous[r["image_id"]][f"new_catalog_{axis}"]) for axis in ("latitude", "longitude")]
                                   for r in rows])
            if distances(expected, points).max() > 5 or any(
                    previous[row["image_id"]]["new_catalog_city"] != city for row, city in zip(rows, predicted, strict=True)):
                raise ValueError("Epoch 40 predictions differ from the prior report on the same gallery")
            base = errors
        for i, row in enumerate(rows):
            row.update({f"{name}_latitude": points[i, 0], f"{name}_longitude": points[i, 1],
                        f"{name}_city": predicted[i], f"{name}_error_m": errors[i],
                        f"{name}_nearest_top20_m": nearest[i]})
        report[name] = dict(errors=error_summary(errors), city_correct=int((cities == predicted).sum()), diagnosis=search,
                            paired_95=paired_intervals([dict(row, dense_error_m=old, final_error_m=new)
                                                       for row, old, new in zip(rows, base, errors, strict=True)])["paired_improvement"],
                            by_city={city: error_summary(errors[cities == city]) for city in np.unique(cities)})
    outcome = dict(images=len(rows), selection=selected, short=short, results=report)
    write_rows(REPORT / "predictions.csv", list(rows[0]), rows)
    (REPORT / "test.json").write_text(json.dumps(outcome, indent=2), encoding="utf-8")
    print(json.dumps(outcome), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("fit", "test"))
    args = cli.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        (fit if args.stage == "fit" else test)()
