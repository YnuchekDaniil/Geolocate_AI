import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path

import cv2
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from evaluation.belarus import error_summary
from evaluation.benchmark_fresh_belarus import paired_intervals
from evaluation.benchmark_long_training import REPORT as LONG_REPORT
from evaluation.benchmark_repeat_drives import labels, score_for
from evaluation.benchmark_street_gaps import (
    forecast_from_signals, geometry, geometry_signature, load_inputs, representation, retrieval_signals,
)
from evaluation.build_repeat_drives import read
from evaluation.city_coverage import read_rows, reserved_sequences, write_rows
from evaluation.train_belarus import distances
from evaluation.train_street_gaps import LONG_STEPS, LONG_WORK, publish
from models.belarus_reranker import file_digest
from models.dense_belarus import nearby_candidates
from models.geolocator import LocalGeolocator
from models.patch_consensus import choose_patch_location, geometrical_support, prepare_tokens
from models.spatial_belarus import WORK as SPATIAL_WORK
from utils import DATASET, EXPERIMENTS, ROOT

WORK = DATASET / "belarus_patch_consensus_v1"
REPORT = ROOT / "output" / "belarus_patch_consensus"
CHECKPOINT = LONG_WORK / f"additional_{LONG_STEPS[-1]:02}.pt"
TOKENS = WORK / "tokens"


def prepare(split):
    dataset = load_inputs(split)
    index, rows = dataset["index"], dataset["rows"]
    held = reserved_sequences()
    if set(index["sequence_ids"]) & held:
        raise ValueError("Reserved capture series entered reference selection")
    proposals = geometry(dataset, split, True)
    model = representation(dataset, LONG_STEPS[-1], LONG_WORK)
    scores, inferred = retrieval_signals(dataset, *model)
    _, _, estimate, city = forecast_from_signals(dataset, scores, inferred, proposals)
    if inferred is None:
        inferred = [q.city for _, q in rows]
    paused = np.asarray([q.geometry_verified or proposal is not None for (_, q), proposal in zip(rows, proposals, strict=True)])
    shortlist = np.stack([
        nearby_candidates(index, row, index["cities"] == predicted)[:20]
        for row, predicted in zip(scores, inferred, strict=True)
    ])
    truth, true_cities = labels(rows)
    query_ids = [row["image_id"] for row, _ in rows]
    if split == "test":
        control = {row["image_id"]: row for row in read_rows(LONG_REPORT / "predictions.csv")}
        baseline = np.asarray([[float(control[id_][f"epoch120_{k}"]) for k in ("latitude", "longitude")] for id_ in query_ids])
        if distances(baseline, estimate).max() > 5 or list(city) != [control[id_]["epoch120_city"] for id_ in query_ids]:
            raise ValueError("Reproduced baseline differs from the epoch 120 benchmark")
    locations = np.column_stack((index["latitudes"], index["longitudes"]))
    WORK.mkdir(parents=True, exist_ok=True)
    target = WORK / f"{split}.npz"
    tmp = target.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp, image_ids=query_ids, query_paths=[r["path"] for r, _ in rows], truth=truth, city=true_cities,
        sequence_ids=[r["sequence_id"] for r, _ in rows], spatial_blocks=[r["spatial_block"] for r, _ in rows],
        baseline=estimate, baseline_city=city, paused=paused, rows=shortlist, coordinates=locations[shortlist],
        reference_ids=index["image_ids"][shortlist], reference_paths=index["paths"][shortlist],
        reference_sequences=index["sequence_ids"][shortlist], signatures=(*geometry_signature(dataset), file_digest(CHECKPOINT)),
    )
    tmp.replace(target)
    print(f"{split}: {len(rows)} queries, {int(paused.sum())} preserved matches, "
          f"{len(np.unique(shortlist[~paused]))} reference photos to check", flush=True)


def saved(split):
    with np.load(WORK / f"{split}.npz", allow_pickle=False) as data:
        return dict(data)


def preexisting():
    base = EXPERIMENTS / "dinov2_local_features"
    return {path.stem: path for directory in (base / "train", base / "val", SPATIAL_WORK / "fresh_patch_tokens")
            for path in directory.iterdir() if path.suffix in (".npy", ".npz")}


def required():
    photos = {}
    for split in ("val", "test"):
        data = saved(split)
        active = ~data["paused"]
        photos.update(zip(data["image_ids"][active], data["query_paths"][active], strict=True))
        photos.update(zip(data["reference_ids"][active].ravel(), data["reference_paths"][active].ravel(), strict=True))
    return photos


def tokens_path(key):
    return TOKENS / f"{key}.npy"


def encode():
    photos = required()
    found = preexisting()
    TOKENS.mkdir(exist_ok=True)
    pending = [(id_, path) for id_, path in photos.items() if id_ not in found and not tokens_path(id_).is_file()]
    print(f"Patch tokens: {len(photos)} required, {len(pending)} to encode locally", flush=True)
    if not pending:
        return
    model = LocalGeolocator()
    from evaluation.openvino_coverage import OpenVinoPatches, verify
    try:
        accelerated = OpenVinoPatches(model, "GPU")
        verify(model, accelerated, [{"path": path} for _, path in pending[:8]], benchmark=False)
        model = accelerated
    except (RuntimeError, ImportError, ValueError, OSError) as error:
        print(f"OpenVINO fallback: {type(error).__name__}", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for start in range(0, len(pending), 8):
            batch = pending[start:start + 8]
            images = list(pool.map(read, (ROOT / path for _, path in batch)))
            for (key, _), tokens in zip(batch, model.patch_features(images), strict=True):
                path = tokens_path(key)
                temp = path.with_suffix(".tmp.npy")
                np.save(temp, np.asarray(tokens, dtype=np.float16))
                temp.replace(path)
            n = start + len(batch)
            if n % 160 == 0 or n == len(pending):
                print(f"Patch tokens: {n}/{len(pending)}", flush=True)


def evidence_signature(split):
    recipe = Path(geometrical_support.__code__.co_filename)
    return file_digest(WORK / f"{split}.npz") + ":" + file_digest(recipe)


def collect(split, follow=False):
    data = saved(split)
    known = preexisting()
    folder = WORK / f"evidence_{split}"
    folder.mkdir(exist_ok=True)
    signature = evidence_signature(split)
    aggregated = WORK / f"{split}_evidence.npz"
    if aggregated.is_file():
        with np.load(aggregated, allow_pickle=False) as archive:
            if archive["signature"].item() == signature:
                return
    deadline = time.monotonic() + 25 * 60

    @lru_cache(maxsize=360)
    def read_tokens(key):
        path = known.get(key, tokens_path(key))
        while follow and not path.is_file() and time.monotonic() < deadline:
            time.sleep(0.5)
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                result = archive["features"]
        else:
            result = np.load(path, allow_pickle=False)
        if result.shape != (256, 384) or not np.isfinite(result).all():
            raise ValueError(f"Unexpected patch tokens for {key}")
        return prepare_tokens(result)

    def one(i):
        query_id = data["image_ids"][i]
        output = folder / f"{query_id}.npz"
        if output.is_file():
            with np.load(output, allow_pickle=False) as archive:
                if archive["signature"].item() == signature:
                    return archive["evidence"]
        if data["paused"][i]:
            result = np.zeros((20, 5), dtype=np.float32)
        else:
            query = read_tokens(query_id)
            result = np.stack([geometrical_support(query, read_tokens(ref)) for ref in data["reference_ids"][i]])
        temp = output.with_suffix(f".tmp-{os.getpid()}.npz")
        np.savez_compressed(temp, evidence=result, signature=signature)
        publish(temp, output)
        return result

    with ThreadPoolExecutor(max_workers=6) as pool:
        array = []
        for i, row in enumerate(pool.map(one, range(len(data["image_ids"]))), 1):
            array.append(row)
            if i % 50 == 0 or i == len(data["image_ids"]):
                print(f"{split}: local matches {i}/{len(data['image_ids'])}", flush=True)
    temporary = aggregated.with_suffix(f".tmp-{os.getpid()}.npz")
    np.savez_compressed(temporary, evidence=np.stack(array), signature=signature)
    publish(temporary, aggregated)


def signals(split):
    with np.load(WORK / f"{split}_evidence.npz", allow_pickle=False) as data:
        if data["signature"].item() != evidence_signature(split):
            raise ValueError("Local matches belong to a different shortlist")
        return data["evidence"]


def estimate(data, signal, config):
    points = data["baseline"].copy()
    selected = np.full(len(points), -1)
    votes = np.zeros(len(points), dtype=int)
    for i in np.flatnonzero(~data["paused"]):
        if data["baseline_city"][i] == "" or not np.any(signal[i][:, 0] >= config["minimum_score"]):
            continue
        result = choose_patch_location(data["coordinates"][i], signal[i], data["rows"][i],
                                       data["reference_sequences"][i], config)
        if result is None:
            continue
        movement = distances(points[i:i + 1], result.coordinates[None, :])[0]
        if movement <= config["max_move"]:
            points[i] = result.coordinates
            selected[i] = result.rows[0]
            votes[i] = len(result.rows)
    return points, selected, votes


def fit():
    data, signal = saved("val"), signals("val")
    baseline = distances(data["truth"], data["baseline"])
    city, predicted = data["city"], data["baseline_city"]
    prior = score_for(baseline, city, predicted)
    best = None
    for score, inliers, radius, margin, cap in product((3.5, 6.0, 9.0), (9, 14), (120, 270), (1.12, 1.55), (1200, 4200, 1e6)):
        config = dict(minimum_score=score, minimum_inliers=inliers, radius=radius, margin=margin, max_move=cap)
        points, reviewed, _ = estimate(data, signal, config)
        error = distances(data["truth"], points)
        utility = score_for(error, city, predicted)
        size = int(np.count_nonzero(reviewed >= 0))
        if size and (best is None or (utility, -size) > (best["score"], -best["changed"])):
            best = dict(config=config, score=utility, changed=size, errors=error_summary(error))
    result = dict(queries=len(baseline), baseline=error_summary(baseline), baseline_score=prior, chosen=best,
                  signature=file_digest(CHECKPOINT), validation_plan=file_digest(WORK / "val.npz"))
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


def test():
    validation = json.loads((REPORT / "validation.json").read_text(encoding="utf-8"))
    if (validation["signature"] != file_digest(CHECKPOINT) or
            validation["validation_plan"] != file_digest(WORK / "val.npz")):
        raise ValueError("The initial checkpoint changed")
    data, signal = saved("test"), signals("test")
    chosen = validation["chosen"]
    if chosen:
        result, selected, votes = estimate(data, signal, chosen["config"])
    else:
        result, selected = data["baseline"], np.full(len(data["truth"]), -1)
        votes = np.zeros(len(result), dtype=int)
    before, after = (distances(data["truth"], points) for points in (data["baseline"], result))
    rows = [
        dict(image_id=key, city=data["city"][i], sequence_id=data["sequence_ids"][i],
             spatial_block=data["spatial_blocks"][i], latitude=data["truth"][i, 0], longitude=data["truth"][i, 1],
             baseline_latitude=data["baseline"][i, 0], baseline_longitude=data["baseline"][i, 1],
             predicted_latitude=result[i, 0], predicted_longitude=result[i, 1], predicted_city=data["baseline_city"][i],
             dense_error_m=before[i], final_error_m=after[i], corrected=bool(selected[i] >= 0),
             matching_sequences=votes[i],
             strongest_reference_id=next(iter(data["reference_ids"][i][data["rows"][i] == selected[i]]), ""))
        for i, key in enumerate(data["image_ids"])
    ]
    metrics = dict(images=len(rows), before=error_summary(before), after=error_summary(after),
                   chosen=chosen, changed=int(np.count_nonzero(selected >= 0)),
                   rescued=int(np.count_nonzero((before > 1000) & (after <= 1000))),
                   regressed=int(np.count_nonzero((before <= 1000) & (after > 1000))),
                   paired_95=paired_intervals(rows)["paired_improvement"],
                   by_city={city: dict(before=error_summary(before[data["city"] == city]),
                                       after=error_summary(after[data["city"] == city]))
                            for city in np.unique(data["city"])})
    exported = [{("baseline_error_m" if name == "dense_error_m" else name): v for name, v in row.items()} for row in rows]
    write_rows(REPORT / "predictions.csv", list(exported[0]), exported)
    (REPORT / "test.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "encode", "match", "match-test-follow", "fit", "test"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    with threadpool_limits(limits=1 if args.stage.startswith("match") else 4):
        if args.stage == "match-test-follow":
            collect("test", follow=True)
        elif args.stage in ("prepare", "match"):
            for split in ("val", "test"):
                (prepare if args.stage == "prepare" else collect)(split)
        else:
            {"encode": encode, "fit": fit, "test": test}[args.stage]()
