import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np
import torch
from PIL import Image
from threadpoolctl import threadpool_limits

from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
from evaluation.belarus import error_summary
from evaluation.benchmark_belarus_spatial_fusion import (
    REPORT as FUSION_REPORT, eigen_vectors, fusion_assets, inputs as fusion_inputs, predict as fusion_predict,
)
from evaluation.benchmark_fresh_belarus import paired_intervals
from evaluation.benchmark_scene_consensus import sample_data
from evaluation.city_coverage import read_rows, write_rows
from evaluation.patch_consensus_belarus import saved
from evaluation.train_belarus import distances
from evaluation.train_belarus_pair_ranker import objective
from evaluation.train_street_gaps import publish
from models.belarus_multiview import query_views
from models.belarus_spatial_fusion import accepts, candidate_streams, propose
from models.belarus_reranker import file_digest
from models.belarus_v2 import normalized_mean
from models.eigenplaces_belarus import EigenPlaces
from models.geolocator import LocalGeolocator
from models.learned_belarus import encode_index
from utils import DATASET, ROOT

WORK = DATASET / "belarus_multiview_v1"
REPORT = ROOT / "output" / "belarus_multiview"
STYLES = ((0.45, 0.2), (0.85, 0.2), (0.65, 0.72))
RADII = (400, 750, 1150)


def views(path):
    with Image.open(ROOT / path) as image:
        return query_views(image)


def encode():
    original = LocalGeolocator()
    eigen = EigenPlaces()
    engine = original
    from evaluation.openvino_coverage import OpenVinoPatches, verify
    try:
        engine = OpenVinoPatches(original, "GPU")
        verify(original, engine, [{"path": path} for path in saved("val")["query_paths"][:4]], benchmark=False)
    except (RuntimeError, ImportError, OSError, ValueError):
        engine = original
    with ThreadPoolExecutor(max_workers=6) as pool:
        for split in ("val", "test"):
            plan = saved(split)
            active = np.flatnonzero(~plan["paused"])
            directory = WORK / split
            directory.mkdir(parents=True, exist_ok=True)
            for start in range(0, len(active), 16):
                batch = active[start:start + 16]
                ids = plan["image_ids"][batch]
                target = directory / f"views_{start:04}.npz"
                if target.is_file():
                    with np.load(target, allow_pickle=False) as data:
                        if np.array_equal(data["ids"], ids) and "eigen" in data:
                            continue
                images = [view for group in pool.map(views, plan["query_paths"][batch]) for view in group]
                features = np.concatenate([engine.patch_features(images[i:i + 8]) for i in range(0, len(images), 8)])
                vlad = np.stack([aggregate_vlad(patch, original.centers) for patch in features])
                mean = normalized_mean(features)
                rgb = np.concatenate([eigen.encode(images[i:i + 12]) for i in range(0, len(images), 12)])
                temporary = target.with_suffix(".tmp.npz")
                np.savez_compressed(temporary, ids=ids, embeddings=vlad, means=mean, eigen=rgb)
                publish(temporary, target)
                if start % 80 == 0 or start + len(batch) == len(active):
                    print(f"{split}: views encoded for {start + len(batch)}/{len(active)} photos", flush=True)


def incumbent(split):
    plan, signals = fusion_inputs(split)
    parameters = json.loads((FUSION_REPORT / "validation.json").read_text(encoding="utf-8"))
    points, cities, _ = fusion_predict(plan, signals, parameters["chosen"]["config"])
    if split == "test":
        prior = {row["image_id"]: row for row in read_rows(FUSION_REPORT / "predictions.csv")}
        published = np.array([[float(prior[id_][f"predicted_{axis}"]) for axis in ("latitude", "longitude")]
                              for id_ in plan["image_ids"]])
        if distances(points, published).max() > 1 or list(cities) != [prior[key]["predicted_city"] for key in plan["image_ids"]]:
            raise ValueError("The automatic baseline does not match the published report")
    return dict(plan, baseline=points, baseline_city=cities)


def normalize(scores):
    median, top = np.quantile(scores, [0.50, 0.985], axis=-1, keepdims=True)
    return ((scores - median) / (top - median).clip(0.045)).astype(np.float32)


def combine_views(table, weight, peak):
    full, crops = table[:, 0], table[:, 1:]
    return (1 - weight) * full + weight * ((1 - peak) * crops.mean(axis=1) + peak * crops.max(axis=1))


def collect():
    index, _, original, adapted, digest, rgb, rgb_mask, dino_hubs, eigen_hubs, gallery_scores = fusion_assets()
    coordinates = np.column_stack((index["latitudes"], index["longitudes"]))
    for split in ("val", "test"):
        ids, inputs = sample_data(split)
        plan = incumbent(split)
        if not np.array_equal(ids, plan["image_ids"]):
            raise ValueError("View descriptors and control photos differ")
        active = np.flatnonzero(~plan["paused"])
        shape = (len(STYLES), len(RADII), len(ids), 2)
        positions, gains, mass = np.zeros((*shape, 2)), np.zeros((*shape, 3)), np.zeros(shape)
        cities = np.full(shape, "", dtype=plan["city"].dtype)
        original_full, _ = encode_index(original, inputs)
        adapted_full, _ = encode_index(adapted, inputs)
        dino_full = gallery_scores(inputs["embeddings"], inputs["means"], original_full, adapted_full)
        eigen_full = eigen_vectors(split, ids, digest) @ rgb.T
        for start in range(0, len(active), 16):
            batch = active[start:start + 16]
            with np.load(WORK / split / f"views_{start:04}.npz", allow_pickle=False) as source:
                if not np.array_equal(source["ids"], ids[batch]):
                    raise ValueError("Wrong queries in view cache")
                local = {field: source[field] for field in ("embeddings", "means", "eigen")}
            original_crop, _ = encode_index(original, local)
            adapted_crop, _ = encode_index(adapted, local)
            dino_crop = gallery_scores(local["embeddings"], local["means"], original_crop, adapted_crop)
            eigen_crop = local["eigen"] @ rgb.T
            streams = []
            for full, crop, hubs in ((dino_full[batch], dino_crop, dino_hubs), (eigen_full[batch], eigen_crop, eigen_hubs)):
                all_views = np.concatenate((full[:, None], crop.reshape(len(batch), 3, -1)), axis=1)
                streams.append(normalize(all_views - 0.4 * hubs))
            for j, (weight, peak) in enumerate(STYLES):
                dino, eigen = (combine_views(stream, weight, peak) for stream in streams)
                for i, row in enumerate(batch):
                    group = candidate_streams(index, coordinates, plan["baseline"][row], plan["baseline_city"][row],
                                              dino[i], eigen[i], rgb_mask)
                    for k, radius in enumerate(RADII):
                        for m, (point, city, amount, *delta) in enumerate(propose(*group, radius, 0.5)):
                            positions[j, k, row, m], gains[j, k, row, m] = point, delta
                            cities[j, k, row, m], mass[j, k, row, m] = city, amount
            if start % 96 == 0:
                print(f"{split}: multimodal crops {start + len(batch)}/{len(active)}", flush=True)
        path = WORK / f"{split}.npz"
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, ids=ids, positions=positions, gains=gains, mass=mass, cities=cities)
        publish(temporary, path)


def load(split):
    plan = incumbent(split)
    with np.load(WORK / f"{split}.npz", allow_pickle=False) as data:
        if not np.array_equal(data["ids"], plan["image_ids"]):
            raise ValueError("Cached evidence uses other photos")
        return plan, dict(data)


def inference(plan, evidence, settings):
    key = tuple(settings["proposal"])
    locations, cities = (evidence[field][key][:, 0] for field in ("positions", "cities"))
    delta, eigen, dino = evidence["gains"][key][:, 0].T
    mass = evidence["mass"][key]
    moves = distances(plan["baseline"], locations)
    chosen = ~plan["paused"] & accepts(delta, eigen, dino, cities != plan["baseline_city"], mass[:, 0] - mass[:, 1], moves, settings)
    return np.where(chosen[:, None], locations, plan["baseline"]), np.where(chosen, cities, plan["baseline_city"]), chosen


def write_json(name, data):
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / f"{name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(json.dumps(data), flush=True)


def fit():
    plan, evidence = load("val")
    before = distances(plan["truth"], plan["baseline"])
    best = None
    for proposal in product(range(len(STYLES)), range(len(RADII))):
        for gate, both, cross, cap in product((0.025, 0.065, 0.10), (-0.025, 0.02), (0.075, 1.0), (1600, 5500, 20000)):
            settings = dict(proposal=proposal, gain=gate, agreement=both, cross=cross, cap=cap)
            points, _, changed = inference(plan, evidence, settings)
            if not changed.any():
                continue
            error = distances(plan["truth"], points)
            key = objective(error), -int(changed.sum())
            if best is None or key > best[0]:
                best = key, dict(settings=settings, changed=int(changed.sum()), after=error_summary(error))
    if best is None:
        raise ValueError("No query view meets the validation thresholds")
    write_json("validation", dict(images=len(before), before=error_summary(before), chosen=best[1],
                                  source=file_digest(WORK / "val.npz")))


def test():
    validation = json.loads((REPORT / "validation.json").read_text(encoding="utf-8"))
    if validation["source"] != file_digest(WORK / "val.npz"):
        raise ValueError("Validation evidence changed after calibration")
    plan, evidence = load("test")
    spots, cities, selected = inference(plan, evidence, validation["chosen"]["settings"])
    before, after = (distances(plan["truth"], points) for points in (plan["baseline"], spots))
    rows = [dict(image_id=key, city=plan["city"][i], sequence_id=plan["sequence_ids"][i], spatial_block=plan["spatial_blocks"][i],
                 latitude=plan["truth"][i, 0], longitude=plan["truth"][i, 1], baseline_city=plan["baseline_city"][i], predicted_city=cities[i],
                 baseline_latitude=plan["baseline"][i, 0], baseline_longitude=plan["baseline"][i, 1],
                 predicted_latitude=spots[i, 0], predicted_longitude=spots[i, 1],
                 changed=bool(selected[i]), dense_error_m=before[i], final_error_m=after[i]) for i, key in enumerate(plan["image_ids"])]
    exported = [{("baseline_error_m" if k == "dense_error_m" else k): value for k, value in row.items()} for row in rows]
    write_rows(REPORT / "predictions.csv", list(exported[0]), exported)
    write_json("test", dict(images=len(rows), before=error_summary(before), after=error_summary(after), changed=int(selected.sum()),
                            rescued=int(((before > 1000) & (after <= 1000)).sum()), regressed=int(((before <= 1000) & (after > 1000)).sum()),
                            paired_95=paired_intervals(rows)["paired_improvement"], settings=validation["chosen"]["settings"],
                            by_city={city: dict(before=error_summary(before[plan["city"] == city]), after=error_summary(after[plan["city"] == city]))
                                     for city in np.unique(plan["city"])}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("encode", "collect", "fit", "test"), nargs="+")
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        for stage in cli.parse_args().stage:
            {"encode": encode, "collect": collect, "fit": fit, "test": test}[stage]()
