"""Fit a pairwise district ranker and check it on independent capture series."""
import argparse
import json
from collections import Counter
from itertools import product

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFile, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from evaluation.benchmark_belarus_districts import MANIFEST as DISTRICTS, build_indices
from evaluation.benchmark_belarus_geometry_consensus import comparison
from evaluation.benchmark_belarus_spatial_ranking import (
    baseline_inputs, descriptors, gallery_fields, gallery_scores, quality,
)
from evaluation.city_coverage import read_rows
from evaluation.collect_belarus_final_holdout import MANIFEST as PRIOR
from evaluation.train_belarus import distances
from models.belarus_district_pairwise import describe, select
from models.belarus_geometry import geometric_evidence, local_features, reference_features
from models.belarus_spatial_ranking import coordinates
from utils import DATASET, ROOT

OUT = ROOT / "output/belarus_district_pairwise"
NEW = DATASET / "belarus_pairwise_holdout_v1" / "manifest.csv"
POLICY = (550., .65)


def save(name, value):
    target = OUT / name
    pending = target.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2), encoding="utf-8")
    pending.replace(target)


def dataset(split, gallery, extra, coverage, assets, indices):
    plan, base, _, places = baseline_inputs(split, extra, coverage)
    xy = coordinates(gallery)
    records = [(p[None], np.empty((1, 0)), []) for p in base]
    for offset, raw, salad in gallery_scores(split, plan, gallery, extra, assets):
        for j in range(len(raw)):
            i = offset + j
            if plan["paused"][i] or places[i] != "Minsk":
                continue
            index = indices[places[i], POLICY[0]]
            ranks = index.rank(base[i], raw[j], salad[j], POLICY[1])
            records[i] = describe(gallery, index, xy, places[i], base[i], raw[j], salad[j], ranks)
    return plan, base, records


def choices(plan, records, gallery):
    xy = coordinates(gallery)
    examples = []
    for i, (points, features, references) in enumerate(records):
        if len(points) < 2 or plan["city"][i] != "Minsk":
            continue
        target = plan["truth"][i]
        error = distances(np.broadcast_to(target, points.shape), points)
        possible = [j for j, r in enumerate(references) if len(r) and error[j] <= 850]
        false = [j for j, r in enumerate(references) if len(r) and error[j] >= 1300]
        if not possible or not false:
            continue
        with Image.open(ROOT / plan["query_paths"][i]) as query_image:
            query = local_features(ImageOps.exif_transpose(query_image), bottom_margin=.06)
        for j in sorted(possible, key=error.__getitem__):
            refs = references[j]
            close = distances(np.broadcast_to(target, xy[refs].shape), xy[refs])
            credible = np.flatnonzero(close <= 240)
            if not len(credible):
                continue
            selected = credible[np.argsort(close[credible])[:3]]
            verified = []
            for position in selected:
                row = int(refs[position])
                match = reference_features(str(gallery["image_ids"][row]), ROOT / gallery["paths"][row])
                value = geometric_evidence(query, match, include_weak=False, use_blas=True)[0]
                verified.append((value, -float(close[position]), row))
            support, negative_distance, best = max(verified)
            for k in false:
                examples.append(dict(anchor=i, positive=j, negative=k, support=float(support),
                                     reference_m=-negative_distance, q=str(plan["query_paths"][i]),
                                     positive_path=str(gallery["paths"][best]),
                                     negative_path=str(gallery["paths"][references[k][0]])))
    return examples


def render_review(examples):
    unique = {}
    for case in sorted(examples, key=lambda x: (x["support"] >= 12, x["reference_m"])):
        if case["anchor"] not in unique:
            unique[case["anchor"]] = case
        if len(unique) == 12:
            break
    if not unique:
        return
    selected = list(unique.values())
    save("review_index.json", selected)
    image = Image.new("RGB", (1320, 60 + len(selected) // 2 * 166 + (166 if len(selected) % 2 else 0)), "#ffffff")
    pen = ImageDraw.Draw(image)
    pen.rectangle((0, 0, 1320, 46), fill="#153249")
    pen.text((20, 15), "Validation audit | Query, nearby reference, wrong district", fill="white")
    for i, row in enumerate(selected):
        x, y = 16 + (i % 2) * 655, 59 + (i // 2) * 166
        for step, field in enumerate(("q", "positive_path", "negative_path")):
            with Image.open(ROOT / row[field]) as source:
                photo = ImageOps.contain(ImageOps.exif_transpose(source).convert("RGB"), (204, 127))
            image.paste(photo, (x + 211 * step, y + 23))
        pen.text((x, y), f"{i + 1:02d}   {row['reference_m']:.0f} m   SIFT {row['support']:.1f}", fill="#153249")
    image.save(OUT / "review.jpg", quality=90)


def fit(records, examples, anchors, c, rejected):
    values, observation_weight = [], []
    usable = [e for e in examples if e["anchor"] in anchors and e["anchor"] not in rejected]
    if not usable:
        return None
    repetitions = Counter(e["anchor"] for e in usable)
    for row in usable:
        features = records[row["anchor"]][1]
        values.append(features[row["positive"]] - features[row["negative"]])
        confidence = 1. if row["support"] >= 12 else .35 if row["reference_m"] <= 100 else .18
        observation_weight.append(confidence / repetitions[row["anchor"]])
    x = np.asarray(values)
    scale = np.maximum(x.std(axis=0), .1)
    model = LogisticRegression(C=c, fit_intercept=False).fit(
        np.vstack((x, -x)) / scale, np.r_[np.ones(len(x)), np.zeros(len(x))],
        sample_weight=2 * np.tile(observation_weight, 2))
    return model.coef_[0], scale


def run(records, indices, model, gate):
    if model is None or gate is None:
        return np.asarray([records[i][0][0] for i in indices])
    return np.asarray([records[i][0][select(records[i][1], *model, *gate)] if len(records[i][0]) > 1
                       else records[i][0][0] for i in indices])


def calibrate(plan, base, records, examples, rejected):
    before = distances(plan["truth"], base)
    mask = plan["city"] == "Minsk"
    indices = np.flatnonzero(mask)
    groups = plan["spatial_blocks"][indices]
    n_splits = min(5, len(np.unique(groups)))
    if n_splits < 2:
        raise ValueError("Two or more validation blocks are required for district training")
    series = plan["sequence_ids"]
    best, choice = (quality(before[mask]), 0), None
    for c in (.05, .2, .8):
        folds = []
        for train, valid in GroupKFold(n_splits).split(indices, groups=groups):
            held = indices[valid]
            training = indices[train]
            training = training[~np.isin(series[training], series[held])]
            folds.append((held, fit(records, examples, set(training), c, rejected)))
        for gate in product((.15, .45, .8, 1.3, 2.), (2200., 5000., 9000.)):
            points = base.copy()
            for selection, model in folds:
                points[selection] = run(records, selection, model, gate)
            error = distances(plan["truth"], points)
            key = quality(error[mask]), -int(np.any(points != base, axis=1).sum())
            if key > best and np.median(error[mask]) <= np.median(before[mask]):
                best, choice = key, (c, gate)
    if choice is None:
        return None, None
    return choice, fit(records, examples, set(indices), choice[0], rejected)


@torch.inference_mode()
def live(reserved, model, gate):
    from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
    from models.belarus_v2 import normalized_mean
    from models.coverage_25 import describe_scores
    from models.fused_belarus_geolocator import FusedBelarusGeolocator

    rows = read_rows(NEW)
    if len(rows) != 60 or len({r["sequence_id"] for r in rows}) != 60:
        raise ValueError("Expected 60 images from independent series")
    engine = FusedBelarusGeolocator()
    gallery = engine.gallery
    seen = reserved | set(gallery["sequence_ids"]) | set(engine.coverage_25.index["sequence_ids"])
    if seen.intersection(r["sequence_id"] for r in rows):
        raise ValueError("The new holdout overlaps an earlier split or gallery")
    indices, xy = build_indices(gallery, (POLICY,)), coordinates(gallery)
    base, after = [], []
    blend = engine.settings["continuation"]["weight"]
    weight = engine.metric_config["metric_weight"]
    for start in range(0, len(rows), 6):
        photos = []
        for row in rows[start:start + 6]:
            with Image.open(ROOT / row["path"]) as photo:
                photos.append(ImageOps.exif_transpose(photo).convert("RGB"))
        for photo, patches in zip(photos, engine.patch_features(photos), strict=True):
            vlad = aggregate_vlad(patches, engine.centers)
            mean = normalized_mean(patches)
            place = engine.locate_encoded(photo, vlad, mean)
            point = np.array([place.latitude, place.longitude])
            chosen = point
            if model is not None and not place.geometrically_verified and place.city == "Minsk":
                inputs = torch.from_numpy(vlad), torch.from_numpy(mean)
                early, _, _ = engine.metric(*inputs)
                later, _, _ = engine.epoch120(*inputs)
                raw = (1 - weight) * describe_scores(vlad, mean, gallery)
                raw += (weight - blend) * (engine.fusion["original_ref"] @ early.numpy())
                raw += blend * (engine.fusion["final_ref"] @ later.numpy())
                sal = engine.salad.similarity(photo)
                index = indices[place.city, POLICY[0]]
                ranks = index.rank(point, raw, sal, POLICY[1])
                points, features, _ = describe(gallery, index, xy, place.city, point, raw, sal, ranks)
                chosen = points[select(features, *model, *gate)]
            base.append(point)
            after.append(chosen)
        print(f"New holdout: {len(base)}/60", flush=True)
    plan = dict(city=np.asarray([r["city"] for r in rows]), spatial_blocks=[r["spatial_block"] for r in rows],
                truth=np.asarray([(float(r["latitude"]), float(r["longitude"])) for r in rows]))
    save("new_holdout.json", comparison(plan, np.asarray(base), np.asarray(after)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="Produce a validation contact sheet before calibration")
    parser.add_argument("--fit-only", action="store_true", help="Save the experimental weights without running tests")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    OUT.mkdir(exist_ok=True)
    gallery, extra, coverage = gallery_fields()
    assets = descriptors(gallery)
    indices = build_indices(gallery, (POLICY,))
    plan, base, records = dataset("val", gallery, extra, coverage, assets, indices)
    ids = list(plan["image_ids"])
    archive = OUT / "validation_pairs.json"
    cached = json.loads(archive.read_text(encoding="utf-8")) if archive.exists() else {}
    pairs = cached.get("pairs") if cached.get("ids") == ids else None
    if pairs is None:
        pairs = choices(plan, records, gallery)
        save("validation_pairs.json", dict(ids=ids, pairs=pairs))
    print(f"Validation pairs: {len(pairs)}, independent queries: {len({x['anchor'] for x in pairs})}, "
          f"strong visual geometry: {sum(p['support'] >= 12 for p in pairs)}", flush=True)
    if args.audit:
        render_review(pairs)
        return
    audit = OUT / "review_decisions.json"
    decisions = json.loads(audit.read_text(encoding="utf-8")) if audit.is_file() else {}
    rejected = set(decisions.get("rejected_anchors", ()))
    settings, model = calibrate(plan, base, records, pairs, rejected)
    remaining = [row for row in pairs if row["anchor"] not in rejected]
    save("training.json", dict(settings=settings, pairs=len(remaining),
                               queries=len({row["anchor"] for row in remaining}),
                               geometry_pairs=sum(row["support"] >= 12 for row in remaining),
                               reviewed_queries=len(decisions.get("reviewed", ())),
                               rejected_queries=len(rejected),
                               spatial_blocks=int(np.unique(plan["spatial_blocks"][plan["city"] == "Minsk"]).size)))
    if model is not None:
        weights, scale = model
        np.savez_compressed(OUT / "candidate.npz", weights=weights, scale=scale,
                            c=settings[0], gate=settings[1], policy=POLICY, validation_ids=ids)
    gate = settings[1] if settings else None
    print(f"Frozen validation policy: {settings}", flush=True)
    if args.fit_only:
        return
    reserved = set(plan["sequence_ids"])
    plan, base, records = dataset("test", gallery, extra, coverage, assets, indices)
    reserved.update(plan["sequence_ids"])
    reserved.update(r["sequence_id"] for path in (PRIOR, DISTRICTS) for r in read_rows(path))
    updated = run(records, range(len(records)), model, gate)
    report = comparison(plan, base, updated)
    save("test.json", dict(settings=settings, pairs=len(pairs), rejected_queries=len(rejected), test=report))
    print(f"Frozen: {report['before']['within']['1000']} to {report['after']['within']['1000']}, "
          f"median {report['before']['median_m']:.0f} to {report['after']['median_m']:.0f} m", flush=True)
    del gallery, extra, assets, records, indices
    live(reserved, model, gate)


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
