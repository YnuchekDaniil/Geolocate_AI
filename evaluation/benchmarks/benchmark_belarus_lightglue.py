"""Evaluate a stronger geometric verifier against the existing local search."""
import argparse
import json
import os
import time
from itertools import product

import cv2
import numpy as np
import torch
from PIL import Image, ImageFile, ImageOps
from threadpoolctl import threadpool_limits

from evaluation.benchmark_belarus_geometry_consensus import comparison, data
from evaluation.benchmark_belarus_spatial_ranking import gallery_fields, quality
from evaluation.train_belarus import distances
from models.belarus_lightglue import SIZE, StreetMatcher
from models.belarus_reranker import file_digest
from models.dense_belarus import distance_matrix_m
from utils import ROOT

OUT = ROOT / "output/belarus_lightglue"
CHECKPOINT = OUT / "checkpoint"


def top_references(values):
    priors = [item for item in values if item[4] == 0][:5]
    expansion = [item for item in values if item[4] == 1][:2]
    return tuple(priors + expansion)


def collect(split, plan, observations, gallery, extra, model):
    suffix = "_gpu" if model.backend == "gpu" else ""
    cache = OUT / f"{split}{suffix}_evidence.json"
    ids = list(plan["image_ids"])
    signature = [file_digest(CHECKPOINT / "model.safetensors"), list(SIZE), model.keypoints, model.model.num_layers,
                 "five_plus_two_fixed_depth"]
    result = {}
    if cache.is_file():
        archived = json.loads(cache.read_text(encoding="utf-8"))
        if archived["ids"] == ids and archived["signature"] == signature:
            result = archived["signals"]
    start = time.perf_counter()
    pending = 0
    for i, id_ in enumerate(ids):
        if id_ in result:
            continue
        candidates = top_references(observations[i])
        rows = []
        if candidates:
            paths = [str((gallery, extra)[source]["paths"][row]) for _, _, _, _, source, row in candidates]
            with Image.open(ROOT / plan["query_paths"][i]) as query:
                scores = model.score(query, paths)
            rows = [[*item, float(score)] for item, score in zip(candidates, scores, strict=True)]
            pending += 1
        result[id_] = rows
        if pending and pending % 16 == 0 and rows:
            save(cache, dict(ids=ids, signature=signature, signals=result))
            print(f"{split}: {i + 1}/{len(ids)} rows, {pending} matched in {time.perf_counter() - start:.1f} s", flush=True)
    save(cache, dict(ids=ids, signature=signature, signals=result))
    return [result[id_] for id_ in ids]


def save(path, result):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2 if path.name == "test.json" else None), encoding="utf-8")
    pending.replace(path)


def candidates(base, records, sift_weight):
    points = base.copy()
    strengths = np.zeros((len(base), 3))
    for i, rows in enumerate(records):
        if not rows:
            continue
        points_i = np.array([[r[0], r[1]] for r in rows])
        sift = np.array([r[3] for r in rows])
        glue = np.array([r[6] for r in rows])
        values = glue + sift_weight * sift * (glue > 0)
        j = int(values.argmax())
        if values[j] <= 0:
            continue
        spread = distance_matrix_m(points_i)[j]
        rival = values[spread > 350].max(initial=0.)
        near = (spread <= 160) & (values >= .6 * values[j])
        points[i] = np.average(points_i[near], axis=0, weights=values[near])
        strengths[i] = glue[j], values[j] - rival, sift[j]
    return points, strengths, distances(base, points)


def apply(base, summarized, gate):
    point, strength, move = summarized
    level, margin, sift, cap, fraction = gate
    used = (strength[:, 0] >= level) & (strength[:, 1] >= margin) & (strength[:, 2] >= sift) & (move <= cap)
    return np.where(used[:, None], base + (point - base) * fraction, base)


def calibrate(plan, base, records):
    truth = plan["truth"]
    before = distances(truth, base)
    masks = [plan["city"] == city for city in np.unique(plan["city"])]
    best, choice = (quality(before), 0), None
    for weight in (0., .45, .85):
        evidence = candidates(base, records, weight)
        for gate in product((7., 13., 19., 27., 36.), (3., 7., 12.), (0., 4., 9.),
                            (2200., 6000., 16000.), (.55, 1.)):
            updated = apply(base, evidence, gate)
            error = distances(truth, updated)
            score = quality(error), -int(np.any(base != updated, axis=1).sum())
            if (score > best and np.median(error) <= np.median(before)
                    and all((error[m] <= 1000).sum() >= (before[m] <= 1000).sum() for m in masks)):
                best, choice = score, (weight, gate)
    return choice


def diagnostic(truth, base, records):
    missed = distances(truth, base) > 1000
    counts = dict(missed=int(missed.sum()), near_reference=0, near_lightglue=0, near_sift=0,
                  near_lightglue_only=0, distant_lightglue=0)
    for i, rows in enumerate(records):
        if not missed[i] or not rows:
            continue
        points = np.asarray([r[:2] for r in rows])
        errors = distances(np.broadcast_to(truth[i], points.shape), points)
        near = errors <= 1000
        lightglue = np.asarray([r[6] >= 13 for r in rows])
        sift = np.asarray([r[3] >= 16 for r in rows])
        has_lightglue, has_sift = bool((near & lightglue).any()), bool((near & sift).any())
        counts["near_reference"] += int(near.any())
        counts["near_lightglue"] += has_lightglue
        counts["near_sift"] += has_sift
        counts["near_lightglue_only"] += has_lightglue and not has_sift
        counts["distant_lightglue"] += bool((~near & lightglue).any())
    return counts


@torch.inference_mode()
def fresh(matcher, settings, pilot):
    from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
    from evaluation.city_coverage import read_rows
    from evaluation.collect_belarus_final_holdout import MANIFEST
    from models.belarus_expanded_geometry import measure, shortlist
    from models.belarus_geometry import local_features
    from models.belarus_spatial_ranking import coordinates
    from models.belarus_v2 import normalized_mean
    from models.coverage_25 import describe_scores
    from models.fused_belarus_geolocator import FusedBelarusGeolocator

    baseline = ROOT / "output/belarus_expanded_salad/fresh_holdout.json"
    previous = json.loads(baseline.read_text(encoding="utf-8"))["predictions"]
    manifest = {row["image_id"]: row for row in read_rows(MANIFEST)}
    if len(previous) != 60 or set(manifest) != {row["image_id"] for row in previous}:
        raise ValueError("The live holdout differs from the archived baseline")
    engine = FusedBelarusGeolocator()
    gallery, extra = engine.gallery, engine.coverage_25.index
    for key in ("image_id", "sequence_id"):
        known = {r[key] for r in manifest.values()}
        if known.intersection(gallery[key + "s"]) or known.intersection(extra[key + "s"]):
            raise ValueError(f"{key} overlap in the live holdout")
    paired = [manifest[r["image_id"]] for r in previous]
    plan = dict(image_ids=np.asarray([r["image_id"] for r in paired]), query_paths=[r["path"] for r in paired],
                city=np.asarray([r["city"] for r in paired]), spatial_blocks=[r["spatial_block"] for r in paired],
                truth=np.asarray([(float(r["latitude"]), float(r["longitude"])) for r in paired]))
    base = np.asarray([(r["predicted_latitude"], r["predicted_longitude"]) for r in previous])
    observations = [[] for _ in previous]
    alternatives = [[] for _ in previous]
    active = [i for i, row in enumerate(previous) if not row["geometrically_verified"]]
    xcoords = coordinates(extra)
    fusion = engine.fusion
    weight, blend = engine.metric_config["metric_weight"], engine.settings["continuation"]["weight"]
    for start in range(0, len(active), 6):
        batch, images = active[start:start + 6], []
        for i in batch:
            with Image.open(ROOT / plan["query_paths"][i]) as opened:
                images.append(ImageOps.exif_transpose(opened).convert("RGB"))
        for i, image, patches in zip(batch, images, engine.patch_features(images), strict=True):
            vlad = aggregate_vlad(patches, engine.centers)
            mean = normalized_mean(patches)
            inputs = torch.from_numpy(vlad), torch.from_numpy(mean)
            original, _, _ = engine.metric(*inputs)
            final, _, _ = engine.epoch120(*inputs)
            dino = (1 - weight) * describe_scores(vlad, mean, gallery)
            dino += (weight - blend) * (fusion["original_ref"] @ original.numpy())
            dino += blend * (fusion["final_ref"] @ final.numpy())
            sub = describe_scores(vlad, mean, extra)
            salad_score = engine.salad.similarity(image)
            city = previous[i]["automatic_city"]
            if engine.alternative_areas is not None:
                alternatives[i] = engine.alternative_areas.propose(
                    base[i], city, gallery, engine.coordinates, dino, salad_score, extra, xcoords, sub)
            if matcher is None:
                continue
            rows = shortlist(base[i], city, gallery, engine.coordinates, dino, salad_score, extra, xcoords, sub)
            # The frozen and live shortlists use the same order. SIFT is measured only for the selected rows.
            raw = [(0., 0., "", 0., source, int(row)) for source, row in rows]
            selected = [(r[4], r[5]) for r in top_references(raw)]
            full = measure(local_features(image, bottom_margin=.06), selected, gallery, extra)
            observations[i] = full
    truth = plan["truth"]
    prior = distances(truth, base)
    nearest = prior.copy()
    for i, areas in enumerate(alternatives):
        if areas:
            points = np.asarray(areas)
            nearest[i] = min(prior[i], distances(np.broadcast_to(truth[i], points.shape), points).min())
    counts = dict(photos=len(prior), shown=sum(bool(a) for a in alternatives),
                  primary_within_1km=int((prior <= 1000).sum()), any_within_1km=int((nearest <= 1000).sum()),
                  by_city={str(city): dict(photos=int((plan["city"] == city).sum()),
                                           primary_within_1km=int(((prior <= 1000) & (plan["city"] == city)).sum()),
                                           any_within_1km=int(((nearest <= 1000) & (plan["city"] == city)).sum()))
                           for city in np.unique(plan["city"])})
    save(OUT / "areas_fresh.json", counts)
    print(f"Fresh alternative areas: {counts}", flush=True)
    if matcher is None:
        return
    records = collect("fresh_pilot" if pilot else "fresh", plan, observations, gallery, extra, matcher)
    updated = apply(base, candidates(base, records, settings[0]), settings[1]) if settings else base
    result = comparison(plan, base, updated)
    result["verified_candidates"] = sum(any(row[6] >= 13 for row in rows) for rows in records)
    result["diagnosis"] = diagnostic(plan["truth"], base, records)
    save(OUT / ("fresh_pilot.json" if pilot else "fresh.json"), result)
    print(f"Fresh: {result['rescued']} rescued; {result['lost']} lost; median {result['after']['median_m']:.1f} m", flush=True)


def subset(plan, base, observations, per_city, seed):
    rng = np.random.default_rng(seed)
    selected = np.sort(np.concatenate([rng.permutation(np.flatnonzero(plan["city"] == city))[:per_city]
                                       for city in np.unique(plan["city"])]))
    fields = ("image_ids", "query_paths", "truth", "city", "spatial_blocks")
    return {f: np.asarray(plan[f])[selected] for f in fields}, base[selected], [observations[i] for i in selected]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Use fixed balanced subsets and a faster matcher")
    parser.add_argument("--areas-only", action="store_true", help="Compare the released map areas on the fresh holdout")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    if args.areas_only:
        fresh(None, None, False)
        return
    gallery, extra, coverage = gallery_fields()
    gal_info = {key: gallery[key] for key in ("paths",)}
    del gallery
    pilot = args.pilot
    model = StreetMatcher(CHECKPOINT, keypoints=128 if pilot else 256, layers=5 if pilot else None)
    if not pilot and os.getenv("GEOLOCATOR_LIGHTGLUE_OPENVINO") == "1":
        from evaluation.lightglue_openvino import accelerator

        model.match = accelerator(model.model, OUT)
        model.backend = "gpu"
    plan, base, observations = data("val", extra, coverage)
    if pilot:
        plan, base, observations = subset(plan, base, observations, 48, 2047)
    records = collect("val_pilot" if pilot else "val", plan, observations, gal_info, extra, model)
    settings = calibrate(plan, base, records)
    print(f"Frozen validation policy: {settings}", flush=True)
    validation_photos = len(base)
    val = comparison(plan, base, apply(base, candidates(base, records, settings[0]), settings[1]) if settings else base)
    plan, base, observations = data("test", extra, coverage)
    if pilot:
        plan, base, observations = subset(plan, base, observations, 60, 4819)
    if settings:
        records = collect("test_pilot" if pilot else "test", plan, observations, gal_info, extra, model)
        result = apply(base, candidates(base, records, settings[0]), settings[1])
    else:
        result = base
    test = comparison(plan, base, result)
    save(OUT / ("pilot.json" if pilot else "test.json"),
         dict(settings=settings, validation_photos=validation_photos,
              test_photos=len(base), validation=val, test=test))
    print(f"Frozen: {test['rescued']} rescued; {test['lost']} lost; median {test['after']['median_m']:.1f} m", flush=True)
    if settings or pilot:
        fresh(model, settings, pilot)


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
