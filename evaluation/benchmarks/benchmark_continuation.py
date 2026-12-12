import argparse
import json
from itertools import product

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from evaluation.belarus import error_summary
from evaluation.benchmark_fresh_belarus import REPORT as FRESH, paired_intervals
from evaluation.benchmark_repeat_drives import extra, geometric_proposals, labels, score_for
from evaluation.benchmark_scene_consensus import sample_data
from evaluation.city_coverage import read_rows, write_rows
from evaluation.continue_belarus import REPORT, STAGES, checkpoint, source_digests
from evaluation.mine_geometric_pairs import BASE, index_and_teacher
from evaluation.train_belarus import distances
from evaluation.train_belarus_reranker import records
from evaluation.train_repeat_drives import combined_gallery
from models.dense_belarus import distance_matrix_m, nearby_candidates, refine_location
from models.finetuned_retrieval import base_city_margin, learned_city, load_state, read_classifier
from models.learned_belarus import GeoDescriptor, encode_index

SELECTED = REPORT / "selected.json"


def inputs(arm, split):
    if arm == "same":
        index, teacher = index_and_teacher()
        first = len(teacher)
    else:
        index, teacher, first = combined_gallery()
    ids, queries = sample_data(split)
    with np.load(BASE, allow_pickle=False) as data:
        model = load_state(GeoDescriptor(), data)
        config = json.loads(data["configuration"].item())
    vector, logits = encode_index(model, queries)
    learned = vector @ teacher.T
    raw = 0.65 * (queries["embeddings"] @ index["embeddings"].T) + 0.35 * (queries["means"] @ index["means"].T)
    margin = base_city_margin(queries["embeddings"], queries["means"], read_classifier())
    available = {r["image_id"]: (r, q) for r, q in records(split)}
    if set(ids) != available.keys():
        raise ValueError("Control IDs differ from the original evidence")
    rows = [available[key] for key in ids]
    geo = [None] * len(rows) if arm == "same" else geometric_proposals(
        index, first, rows, extra(split, rows), 16.0, 4.0)
    return (index, rows, config, queries, learned,
            (1 - config["metric_weight"]) * raw + config["metric_weight"] * learned, geo, logits, margin)


def learned_scores(arm, epoch, index, queries):
    archive = torch.load(checkpoint(arm, epoch), map_location="cpu", weights_only=True)
    if archive["source"] != source_digests(arm):
        raise ValueError("Continuation checkpoint and data differ")
    model = GeoDescriptor()
    model.load_state_dict(archive["model"])
    query, logits = encode_index(model, queries)
    gallery, _ = encode_index(model, index)
    return query @ gallery.T, logits


def suggested(index, rows, scores, geo, config, city_choices=None):
    gallery = np.column_stack((index["latitudes"], index["longitudes"]))
    output = []
    if city_choices is None:
        city_choices = [q.city for _, q in rows]
    for (_, q), score, confirmation, city in zip(rows, scores, geo, city_choices, strict=True):
        if confirmation is not None:
            output.append(confirmation[:2])
        elif q.geometry_verified:
            output.append((q.city, q.old_point))
        else:
            ranked = nearby_candidates(index, score, index["cities"] == city)
            point = gallery[ranked]
            where = refine_location(point, score[ranked], distance_matrix_m(point), (0, 0), config)
            output.append((city, where))
    return np.asarray([row[0] for row in output]), np.stack([row[1] for row in output])


def case(truth, city, old, predicted, points, cap):
    old_cities, old_points = old
    retain = (old_cities == predicted) & (distances(old_points, points) > cap)
    points = np.where(retain[:, None], old_points, points)
    errors = distances(truth, points)
    return score_for(errors, city, predicted), errors, points


def candidate_cities(logits, baseline_logits, margin, weight, config):
    portion = weight / config["metric_weight"]
    return learned_city(margin, (1 - portion) * baseline_logits + portion * logits, config["city_weight"])


def fit(max_epoch):
    results, best = [], None
    for arm in ("same", "expanded"):
        index, rows, config, queries, old_learned, mixed, geo, logits, margin = inputs(arm, "val")
        truth, city = labels(rows)
        old = np.asarray([q.city for _, q in rows]), np.stack([q.old_point for _, q in rows])
        baseline = distances(truth, old[1])
        cutoff = (0, 36, 40, 48, 56, 64)
        for epoch in cutoff:
            if epoch > max_epoch or epoch and not checkpoint(arm, epoch).is_file():
                continue
            adapted, adapted_logits = learned_scores(arm, epoch, index, queries) if epoch else (None, None)
            per_checkpoint = None
            for weight, switch_city in (product((0.16, 0.32, 0.48), (False, True)) if epoch else ((0.0, False),)):
                scores = mixed + weight * (adapted - old_learned) if epoch else mixed
                proposed_cities = candidate_cities(adapted_logits, logits, margin, weight, config) if switch_city else None
                predicted, points = suggested(index, rows, scores, geo, config, proposed_cities)
                for cap in (1800, 4000, 1e6):
                    value, errors, _ = case(truth, city, old, predicted, points, cap)
                    option = dict(arm=arm, epoch=epoch or 32, trained=bool(epoch), weight=weight, cap=cap, score=value,
                                  switch_city=switch_city,
                                  metrics=error_summary(errors))
                    if per_checkpoint is None or value > per_checkpoint["score"]:
                        per_checkpoint = option
                    if epoch and (best is None or value > best["score"]):
                        best = option
            results.append(per_checkpoint)
            print(f"{arm} e{per_checkpoint['epoch']}: {per_checkpoint['score']:.5f}, 1km={per_checkpoint['metrics']['within']['1000']}", flush=True)
    baseline_score = score_for(baseline, city, old[0])
    if best is None:
        raise ValueError("No continuation checkpoints were available")
    report = dict(queries=len(rows), baseline=error_summary(baseline), baseline_score=baseline_score,
                  selection=best, checkpoints=results)
    SELECTED.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Selected on validation: {json.dumps(best)}", flush=True)


def test():
    settings = json.loads(SELECTED.read_text(encoding="utf-8"))["selection"]
    arm, epoch = settings["arm"], settings["epoch"]
    index, rows, config, queries, old_learned, mixed, geo, logits, margin = inputs(arm, "test")
    truth, city = labels(rows)
    old = np.asarray([q.city for _, q in rows]), np.stack([q.old_point for _, q in rows])
    old_output = {r["image_id"]: r for r in read_rows(FRESH / "predictions.csv")}
    published = np.asarray([[float(old_output[r["image_id"]][f"final_{axis}"]) for axis in ("latitude", "longitude")]
                            for r, _ in rows])
    if distances(published, old[1]).max() > 2 or any(old_output[r["image_id"]]["final_city"] != q.city for r, q in rows):
        raise ValueError("Published baseline differs from cached geometry")
    controls = {}
    for name, continuation in (("same_gallery_epoch32", False), ("selected", settings["trained"])):
        scores = mixed
        cities = None
        if continuation:
            adapted, choices = learned_scores(arm, epoch, index, queries)
            scores = mixed + settings["weight"] * (adapted - old_learned)
            if settings["switch_city"]:
                cities = candidate_cities(choices, logits, margin, settings["weight"], config)
        predicted, points = suggested(index, rows, scores, geo, config, cities)
        _, errors, points = case(truth, city, old, predicted, points, settings["cap"])
        controls[name] = (predicted, points, errors)
    before = distances(truth, published)
    results = []
    for i, (r, q) in enumerate(rows):
        row = dict(image_id=r["image_id"], city=r["city"], sequence_id=r["sequence_id"], spatial_block=r["spatial_block"],
                   latitude=truth[i, 0], longitude=truth[i, 1], baseline_latitude=published[i, 0],
                   baseline_longitude=published[i, 1], baseline_city=q.city, dense_error_m=float(before[i]))
        for name, (predicted, points, errors) in controls.items():
            row.update({f"{name}_city": predicted[i], f"{name}_latitude": points[i, 0],
                        f"{name}_longitude": points[i, 1], f"{name}_error_m": errors[i]})
        results.append(row)
    stats = {}
    for name, (predicted, _, err) in controls.items():
        stats[name] = dict(errors=error_summary(err), city_correct=int((city == predicted).sum()),
                           rescued=int(((before > 1000) & (err <= 1000)).sum()),
                           regressed=int(((before <= 1000) & (err > 1000)).sum()),
                           paired_bootstrap_95=paired_intervals([dict(row, final_error_m=value)
                                                                 for row, value in zip(results, err, strict=True)]),
                           by_city={key: error_summary(err[city == key]) for key in np.unique(city)})
    continued = controls["selected"][2]
    reference = controls["same_gallery_epoch32"][2]
    paired = [dict(row, dense_error_m=old_error, final_error_m=new_error)
              for row, old_error, new_error in zip(results, reference, continued, strict=True)]
    report = dict(images=len(rows), selection=settings, baseline=error_summary(before), alternatives=stats,
                  continuation_vs_same_gallery_95=paired_intervals(paired)["paired_improvement"])
    exported = [{("baseline_error_m" if key == "dense_error_m" else key): value for key, value in row.items()} for row in results]
    write_rows(REPORT / "predictions.csv", list(exported[0]), exported)
    (REPORT / "test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("fit", "test"))
    parser.add_argument("--max-epoch", type=int, choices=STAGES, default=64)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        fit(args.max_epoch) if args.stage == "fit" else test()
