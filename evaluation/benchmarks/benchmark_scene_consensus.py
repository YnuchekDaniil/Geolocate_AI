import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from evaluation.belarus import error_summary
from evaluation.belarus_features import load_split_features
from evaluation.benchmark_fresh_belarus import REPORT as FRESH, asset_digests, load_sample, paired_intervals
from evaluation.city_coverage import read_rows, write_rows
from evaluation.finetune_belarus import coordinates_in_meters
from evaluation.mine_geometric_pairs import DENSE, REPORT, WORK, index_and_teacher
from evaluation.train_belarus import coords, distances
from evaluation.train_belarus_reranker import records
from evaluation.train_spatial_belarus import quality
from evaluation.train_verified_belarus import base_inputs
from models.belarus_geometry import geometric_evidence, local_features, reference_features
from models.belarus_reranker import file_digest
from models.scene_consensus import choose_scene, extra_candidates, scene_proposals
from utils import ROOT

SETTINGS = WORK / "scene_consensus.json"


def sample_data(split):
    if split == "val":
        data = load_split_features("val")
        return data["image_ids"], data
    ids = np.asarray([r["image_id"] for r in load_sample()])
    with np.load(FRESH / "query_features.npz", allow_pickle=False) as archive:
        if not np.array_equal(ids, archive["image_ids"]) or json.loads(archive["digests"].item()) != asset_digests():
            raise ValueError("Cached descriptors differ from the frozen sample")
        return ids, {key: archive[key] for key in ("embeddings", "means")}


def cache_path(split, image_id):
    return WORK / f"consensus_{split}" / f"{image_id}.npz"


def cache(split):
    index, gallery = index_and_teacher()
    ids, queries = sample_data(split)
    _, raw, trained, config = base_inputs(index, queries, gallery)
    scores = (1 - config["metric_weight"]) * raw + config["metric_weight"] * trained
    del raw, trained
    meters = coordinates_in_meters(index)
    tree = cKDTree(meters)
    ordered = {record["image_id"]: (record, query) for record, query in records(split)}
    digest = file_digest(DENSE)
    if set(ids) != ordered.keys():
        raise ValueError("Held-out sample differs from earlier evidence")
    cache_path(split, ids[0]).parent.mkdir(parents=True, exist_ok=True)

    def one(i):
        path = cache_path(split, ids[i])
        if path.is_file():
            return
        record, query = ordered[ids[i]]
        additional = np.asarray([], dtype=int)
        evidence = np.empty((0, 6), dtype=np.float32)
        if not query.geometry_verified:
            additional = extra_candidates(index, tree, meters, query.rows, query.features[:, 11:17], scores[i])
            with Image.open(ROOT / record["path"]) as image:
                sift = local_features(ImageOps.exif_transpose(image).convert("RGB"))
            evidence = np.asarray([
                geometric_evidence(sift, reference_features(str(index["image_ids"][row]), ROOT / index["paths"][row]),
                                   use_blas=True) for row in additional
            ], dtype=np.float32).reshape(-1, 6)
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, rows=additional, evidence=evidence, digest=digest)
        temp.replace(path)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for n, _ in enumerate(pool.map(one, range(len(ids))), 1):
            if n % 50 == 0 or n == len(ids):
                print(f"{split} expanded geometry: {n}/{len(ids)}", flush=True)


def proposals(split, index, radius, minimum):
    position = coords(index)
    digest = file_digest(DENSE)
    output = []
    for record, query in records(split):
        with np.load(cache_path(split, record["image_id"]), allow_pickle=False) as evidence:
            if evidence["digest"].item() != digest:
                raise ValueError("Cache belongs to another reference index")
            rows = np.concatenate((query.rows, evidence["rows"]))
            signals = np.concatenate((query.features[:, 11:17], evidence["evidence"]))
        regions = [] if query.geometry_verified else scene_proposals(
            rows, signals, position, index["sequence_ids"], index["cities"], radius, minimum)
        output.append((record, query, regions))
    return output


def predictions(work, settings):
    cities, points, used = [], [], []
    for _, query, candidates in work:
        match = choose_scene(candidates, query.city, settings)
        city, point = (query.city, query.old_point) if match is None else match[:2]
        cities.append(city)
        points.append(point)
        used.append(match is not None)
    return np.asarray(cities), np.asarray(points), np.asarray(used)


def actual(work):
    cities = np.asarray([row["city"] for row, _, _ in work])
    coords_ = np.asarray([[row["latitude"], row["longitude"]] for row, _, _ in work], dtype=float)
    return cities, coords_


def calibrate():
    index, _ = index_and_teacher()
    best = None
    for radius, minimum in product((115, 205), (7.0, 10.0)):
        work = proposals("val", index, radius, minimum)
        truth, places = actual(work)
        baseline = distances(places, [query.old_point for _, query, _ in work])
        for single, pair, rival in product((14.0, 17.0, 20.0, 25.0), (8.0, 11.0, 14.0), (1.12, 1.45, 1.9)):
            settings = dict(radius=radius, minimum=minimum, single=single, pair=pair, rival=rival)
            cities, points, used = predictions(work, settings)
            error = distances(places, points)
            score = quality(error, truth)
            if best is None or score > best[0]:
                best = (score, settings, error, int(used.sum()), int((cities == truth).sum()))
    score, settings, error, uses, count = best
    result = dict(config=settings, score=score, baseline_score=quality(baseline, truth), before=error_summary(baseline),
                  after=error_summary(error), changed=uses, validation_queries=len(error), city_correct=count)
    SETTINGS.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    (REPORT / "consensus_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


def test():
    index, _ = index_and_teacher()
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    work = proposals("test", index, settings["radius"], settings["minimum"])
    truth, places = actual(work)
    cities, points, used = predictions(work, settings)
    baseline_points = np.asarray([query.old_point for _, query, _ in work])
    prior = {row["image_id"]: row for row in read_rows(FRESH / "predictions.csv")}
    previous = np.asarray([[float(prior[row["image_id"]][f"final_{key}"]) for key in ("latitude", "longitude")]
                           for row, _, _ in work])
    if distances(previous, baseline_points).max() >= 2 or any(
            prior[row["image_id"]]["final_city"] != query.city for row, query, _ in work):
        raise ValueError("Baseline changed since the previous benchmark")
    old_cities = np.asarray([query.city for _, query, _ in work])
    old, new = distances(places, previous), distances(places, points)
    rows = [dict(image_id=row["image_id"], city=row["city"], sequence_id=row["sequence_id"], spatial_block=row["spatial_block"],
                 latitude=places[i, 0], longitude=places[i, 1],
                 baseline_latitude=previous[i, 0], baseline_longitude=previous[i, 1], baseline_city=old_cities[i],
                 predicted_latitude=points[i, 0], predicted_longitude=points[i, 1], predicted_city=cities[i], consensus=bool(used[i]),
                 dense_error_m=old[i], final_error_m=new[i]) for i, (row, _, _) in enumerate(work)]
    report = dict(images=len(rows), before=error_summary(old), after=error_summary(new), accepted=int(used.sum()),
                  rescued=int(((old > 1000) & (new <= 1000)).sum()), regressed=int(((old <= 1000) & (new > 1000)).sum()),
                  city_correct_before=int((old_cities == truth).sum()), city_correct_after=int((cities == truth).sum()),
                  paired_bootstrap_95=paired_intervals(rows), configuration=settings,
                  by_city={city: dict(images=int((truth == city).sum()), before=error_summary(old[truth == city]),
                                     after=error_summary(new[truth == city])) for city in np.unique(truth)})
    exported = [{("baseline_error_m" if key == "dense_error_m" else key): value for key, value in row.items()} for row in rows]
    write_rows(REPORT / "consensus_predictions.csv", list(exported[0]), exported)
    (REPORT / "consensus_test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("cache-val", "cache-test", "fit", "test"))
    args = p.parse_args()
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        if args.stage.startswith("cache-"):
            cache(args.stage[6:])
        else:
            (calibrate if args.stage == "fit" else test)()
