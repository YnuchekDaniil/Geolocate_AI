import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from evaluation.belarus import error_summary
from evaluation.benchmark_fresh_belarus import REPORT as FRESH, paired_intervals
from evaluation.benchmark_scene_consensus import sample_data
from evaluation.city_coverage import read_rows, write_rows
from evaluation.repeat_drives import REPORT, WORK
from evaluation.train_belarus import distances
from evaluation.train_belarus_reranker import records
from evaluation.train_repeat_drives import EPOCHS, combined_gallery
from evaluation.train_spatial_belarus import quality
from evaluation.train_verified_belarus import base_inputs
from models.belarus_geometry import geometric_evidence, local_features, reference_features
from models.belarus_reranker import file_digest
from models.repeat_drives import CANDIDATE, GALLERY, geometry_update, retrieval_update, shortlist
from models.verified_belarus import PairDescriptor, descriptors
from utils import ROOT


def inputs(split):
    index, teacher, first_new = combined_gallery()
    ids, features = sample_data(split)
    vector, raw, learned, config = base_inputs(index, features, teacher)
    mapping = {row["image_id"]: (row, query) for row, query in records(split)}
    if set(ids) != mapping.keys():
        raise ValueError("Evaluation IDs do not match the baseline evidence")
    rows = [mapping[image_id] for image_id in ids]
    mixed = (1 - config["metric_weight"]) * raw + config["metric_weight"] * learned
    return index, first_new, rows, config, teacher, vector, raw, mixed, learned


def extra_file(split, image_id):
    return WORK / f"query_geometry_{split}" / f"{image_id}.npz"


def cache(split):
    index, first, rows, _, _, _, raw, mixed, _ = inputs(split)
    extra_file(split, rows[0][0]["image_id"]).parent.mkdir(exist_ok=True)
    digest = file_digest(GALLERY)

    def one(i):
        row, past = rows[i]
        path = extra_file(split, row["image_id"])
        if path.is_file():
            with np.load(path, allow_pickle=False) as previous:
                if previous["gallery"].item() == digest:
                    return
        additional = np.empty(0, dtype=np.int32)
        fresh = np.empty(0, dtype=np.float32)
        if not past.geometry_verified:
            additional = shortlist(index, first, raw[i], mixed[i])
            with Image.open(ROOT / row["path"]) as image:
                query = local_features(ImageOps.exif_transpose(image).convert("RGB"))
            fresh = np.asarray([
                geometric_evidence(query, reference_features(str(index["image_ids"][j]), ROOT / index["paths"][j]),
                                   include_weak=False, use_blas=True)[0] for j in additional
            ], dtype=np.float32)
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, rows=additional, support=fresh, gallery=digest)
        temp.replace(path)

    with ThreadPoolExecutor(max_workers=7) as pool:
        for n, _ in enumerate(pool.map(one, range(len(rows))), 1):
            if n % 50 == 0 or n == len(rows):
                print(f"{split} repeat-drive geometry: {n}/{len(rows)}", flush=True)


def extra(split, rows):
    digest = file_digest(GALLERY)
    output = []
    for row, past in rows:
        with np.load(extra_file(split, row["image_id"]), allow_pickle=False) as archive:
            if archive["gallery"].item() != digest:
                raise ValueError("Geometric cache belongs to a different gallery")
            combined = np.concatenate((past.rows, archive["rows"]))
            support = np.concatenate((past.features[:, 11], archive["support"]))
        output.append((combined, support))
    return output


def adapted_matrix(epoch, teacher, vector):
    if not epoch:
        return None, None
    data = torch.load(WORK / f"epoch_{epoch:02}.pt", map_location="cpu", weights_only=True)
    if data["gallery_sha256"] != file_digest(GALLERY):
        raise ValueError("Learned adapter belongs to a different gallery")
    model = PairDescriptor()
    model.load_state_dict(data["state"])
    return model, descriptors(model, vector) @ descriptors(model, teacher).T


def labels(rows):
    actual = np.asarray([[float(r["latitude"]), float(r["longitude"])] for r, _ in rows])
    return actual, np.asarray([r["city"] for r, _ in rows])


def geometric_proposals(index, first, rows, geometry, threshold, margin):
    return [
        None if past.geometry_verified else geometry_update(index, first, ids, support, threshold, margin)
        for (_, past), (ids, support) in zip(rows, geometry, strict=True)
    ]


def predict(index, first, rows, scores, proposals, config):
    forecasts = []
    for (_, past), score, geometric in zip(rows, scores, proposals, strict=True):
        if geometric is not None:
            city, point, confirmed = geometric
            forecasts.append((city, point, confirmed, "new_geometry"))
            continue
        updated = None if past.geometry_verified or not config["max_move"] else retrieval_update(
            index, score, past.city, past.old_point, first, config)
        if updated is None:
            forecasts.append((past.city, past.old_point, past.old_ranked, "baseline"))
        else:
            point, ranked = updated
            forecasts.append((past.city, point, ranked, "new_gallery"))
    return forecasts


def score_for(errors, truth, predicted_cities):
    return float(0.95 * quality(errors, truth) + 0.05 * np.mean(truth == predicted_cities))


def fit():
    cv2.setNumThreads(1)
    index, first, rows, original, teacher, vector, _, mixed, old = inputs("val")
    truth, city = labels(rows)
    base_cities = [q.city for _, q in rows]
    baseline = distances(truth, [q.old_point for _, q in rows])
    extensions = extra("val", rows)
    geometry = {(threshold, margin): geometric_proposals(index, first, rows, extensions, threshold, margin)
                for threshold, margin in ((16.0, 4.0), (21.0, 4.0), (27.0, 5.0))}
    best = None
    variants = {}
    history = []
    for epoch in (0, *EPOCHS):
        model, adapted = adapted_matrix(epoch, teacher, vector)
        latest = -1
        for weight in ((0.16, 0.32, 0.48) if epoch else (0.0,)):
            scores = mixed if not epoch else mixed + weight * (adapted - old)
            for cap, (threshold, margin) in product((0, 1800, 4000, 1e6), geometry):
                if epoch and cap == 0:
                    continue
                config = dict(original, max_move=cap, new_threshold=threshold, new_margin=margin, adapter_weight=weight,
                              adapter_epoch=epoch)
                found = predict(index, first, rows, scores, geometry[threshold, margin], config)
                predicted = np.asarray([r[0] for r in found])
                errors = distances(truth, [r[1] for r in found])
                value = score_for(errors, city, predicted)
                latest = max(latest, value)
                key = "trained" if epoch else "gallery_only"
                if key not in variants or value > variants[key]["score"]:
                    variants[key] = dict(score=value, config=config, weights=model.state_dict() if model else {},
                                         errors=error_summary(errors))
                if best is None or value > best[0]:
                    best = value, config, errors, (model.state_dict() if model is not None else {}), predicted
        history.append(dict(epoch=epoch, validation_score=latest))
        print(f"repeat-drive validation epoch={epoch}: {latest:.5f}", flush=True)
    score, config, errors, weights, cities = best
    tmp = CANDIDATE.with_suffix(".tmp")
    torch.save(dict(weights=weights, config=config, gallery_sha256=file_digest(GALLERY), variants=variants), tmp)
    tmp.replace(CANDIDATE)
    result = dict(images=len(rows), before=error_summary(baseline), after=error_summary(errors), selection=history,
                  configuration=config, city_before=int((city == base_cities).sum()), city_after=int((city == cities).sum()),
                  score_before=score_for(baseline, city, base_cities), score_after=score,
                  variants={key: {k: v for k, v in value.items() if k != "weights"}
                            for key, value in variants.items()})
    (REPORT / "validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


def test():
    index, first, rows, _, teacher, vector, _, mixed, old = inputs("test")
    state = torch.load(CANDIDATE, map_location="cpu", weights_only=True)
    if state["gallery_sha256"] != file_digest(GALLERY):
        raise ValueError("Gallery changed after model selection")
    extensions = extra("test", rows)

    def forecast_for(settings, weights):
        scores = mixed
        if settings["adapter_epoch"]:
            model = PairDescriptor()
            model.load_state_dict(weights)
            adapted = descriptors(model, vector) @ descriptors(model, teacher).T
            scores = mixed + settings["adapter_weight"] * (adapted - old)
        proposals = geometric_proposals(index, first, rows, extensions, settings["new_threshold"], settings["new_margin"])
        return predict(index, first, rows, scores, proposals, settings)

    config = state["config"]
    choices = {name: forecast_for(entry["config"], entry["weights"]) for name, entry in state["variants"].items()}
    forecast = choices["trained" if config["adapter_epoch"] else "gallery_only"]
    truth, cities = labels(rows)
    previous = {r["image_id"]: r for r in read_rows(FRESH / "predictions.csv")}
    frozen_points = np.asarray([[float(previous[r["image_id"]][f"final_{field}"]) for field in ("latitude", "longitude")]
                                for r, _ in rows])
    if distances(frozen_points, [r.old_point for _, r in rows]).max() > 2 or any(
            previous[r["image_id"]]["final_city"] != query.city for r, query in rows):
        raise ValueError("Baseline coordinates changed")
    baseline = distances(truth, frozen_points)
    new_error = distances(truth, [r[1] for r in forecast])
    predictions = []
    for i, ((row, old_prediction), (city, point, ranked, stage)) in enumerate(zip(rows, forecast, strict=True)):
        predictions.append(dict(image_id=row["image_id"], sequence_id=row["sequence_id"], city=row["city"],
                                spatial_block=row["spatial_block"], latitude=truth[i, 0], longitude=truth[i, 1],
                                baseline_latitude=frozen_points[i, 0], baseline_longitude=frozen_points[i, 1],
                                baseline_city=old_prediction.city, predicted_city=city, predicted_latitude=point[0],
                                predicted_longitude=point[1], dense_error_m=baseline[i], final_error_m=new_error[i],
                                sources=stage, first_reference=str(index["image_ids"][ranked[0]])))
    summaries = {}
    for name, choice in choices.items():
        choice_errors = distances(truth, [r[1] for r in choice])
        paired_rows = [dict(row, final_error_m=error) for row, error in zip(predictions, choice_errors, strict=True)]
        summaries[name] = dict(
            errors=error_summary(choice_errors), correct_city=sum(r[0] == city for r, city in zip(choice, cities, strict=True)),
            configuration=state["variants"][name]["config"], paired_bootstrap_95=paired_intervals(paired_rows),
            rescued=int(((baseline > 1000) & (choice_errors <= 1000)).sum()),
            regressed=int(((baseline <= 1000) & (choice_errors > 1000)).sum()),
            by_city={city: error_summary(choice_errors[cities == city]) for city in np.unique(cities)},
        )
        for row, (predicted_city, point, _, stage), error in zip(predictions, choice, choice_errors, strict=True):
            row.update({f"{name}_latitude": point[0], f"{name}_longitude": point[1], f"{name}_city": predicted_city,
                        f"{name}_error_m": error, f"{name}_source": stage})
    result = dict(images=len(rows), references_before=first, references_after=len(index["image_ids"]),
                  before=error_summary(baseline), after=error_summary(new_error), configuration=config,
                  rescued=int(((baseline > 1000) & (new_error <= 1000)).sum()),
                  regressed=int(((baseline <= 1000) & (new_error > 1000)).sum()),
                  city_before=sum(r["baseline_city"] == r["city"] for r in predictions),
                  city_after=sum(r["predicted_city"] == r["city"] for r in predictions),
                  geometry_new=sum(r["sources"] == "new_geometry" for r in predictions),
                  variants=summaries,
                  paired_bootstrap_95=paired_intervals(predictions),
                  by_city={city: dict(images=int((cities == city).sum()), before=error_summary(baseline[cities == city]),
                                      after=error_summary(new_error[cities == city])) for city in np.unique(cities)})
    exported = [{("baseline_error_m" if key == "dense_error_m" else key): value for key, value in r.items()} for r in predictions]
    write_rows(REPORT / "predictions.csv", list(exported[0]), exported)
    (REPORT / "test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("cache-val", "cache-test", "fit", "test"))
    args = cli.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    with threadpool_limits(limits=1 if args.stage.startswith("cache-") else 4):
        if args.stage.startswith("cache-"):
            cache(args.stage[6:])
        else:
            (fit if args.stage == "fit" else test)()
