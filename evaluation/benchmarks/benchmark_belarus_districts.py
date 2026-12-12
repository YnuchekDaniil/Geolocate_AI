"""Fit the district gate on validation and compare against two held-out sets."""
import json
from itertools import product

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from evaluation.benchmark_belarus_geometry_consensus import comparison
from evaluation.benchmark_belarus_spatial_ranking import (
    baseline_inputs, descriptors, gallery_fields, gallery_scores, quality,
)
from evaluation.city_coverage import read_rows
from evaluation.collect_belarus_final_holdout import MANIFEST as PRIOR_HOLDOUT
from evaluation.train_belarus import distances
from models.belarus_district_ranking import DistrictIndex, propose
from utils import DATASET, ROOT

OUT = ROOT / "output/belarus_districts"
MANIFEST = DATASET / "belarus_district_holdout_v1" / "manifest.csv"
POLICIES = tuple(product((550., 850., 1250.), (.30, .65)))


def build_indices(gallery, policies):
    sizes = {size for size, _ in policies}
    return {(city, size): DistrictIndex(gallery, city, size)
            for city in np.unique(gallery["cities"]) for size in sizes}


def evidence(split, gallery, extra, coverage, assets, indices, policies):
    plan, base, _, places = baseline_inputs(split, extra, coverage)
    alternatives = {policy: [[] for _ in base] for policy in policies}
    for offset, dino, salad in gallery_scores(split, plan, gallery, extra, assets):
        for j in range(len(dino)):
            i = offset + j
            if plan["paused"][i]:
                continue
            for policy in policies:
                size, blend = policy
                alternatives[policy][i] = indices[places[i], size].rank(base[i], dino[j], salad[j], blend)
    return plan, base, alternatives


def summaries(base, ranked):
    points = base.copy()
    features = np.full((len(base), 4), -np.inf)
    for i, votes in enumerate(ranked):
        if votes:
            best = votes[0]
            points[i] = best.point
            features[i] = best.advantage, best.margin, best.support, best.move_m
    return points, features


def apply(base, summarized, gate):
    point, features = summarized
    advantage, margin, support, cap, fraction = gate
    use = ((features[:, 0] >= advantage) & (features[:, 1] >= margin)
           & (features[:, 2] >= support) & (features[:, 3] <= cap))
    return np.where(use[:, None], base + (point - base) * fraction, base)


def fit(plan, base, alternatives):
    before = distances(plan["truth"], base)
    best, choice = (quality(before), 0), None
    city_masks = [plan["city"] == city for city in np.unique(plan["city"])]
    for policy, ranked in alternatives.items():
        summarized = summaries(base, ranked)
        for gate in product((.07, .19, .40, .65), (.0, .13, .30), (2, 3, 5), (2600., 6500., 12000.), (.65, 1.)):
            points = apply(base, summarized, gate)
            error = distances(plan["truth"], points)
            key = quality(error), -int(np.any(base != points, axis=1).sum())
            if (key > best and np.median(error) <= np.median(before)
                    and all((error[m] <= 1000).sum() >= (before[m] <= 1000).sum() for m in city_masks)):
                best, choice = key, (policy, gate)
    return choice


def evaluate(plan, base, ranked, gate):
    updated = (np.asarray([propose(point, votes, gate)[0] for point, votes in zip(base, ranked, strict=True)])
               if gate else base)
    report = comparison(plan, base, updated)
    top1, top3, point3 = [], [], []
    for target, votes, initial in zip(plan["truth"], ranked, base, strict=True):
        centers = np.asarray([initial, *(vote.center for vote in votes)])
        points = np.asarray([initial, *(vote.point for vote in votes)])
        center_error, point_error = (distances(np.broadcast_to(target, v.shape), v) for v in (centers, points))
        top1.append(center_error[1] if votes else center_error[0])
        top3.append(center_error.min())
        point3.append(point_error.min())
    report["candidate_coverage"] = dict(photos=len(base), ranked_photos=sum(bool(v) for v in ranked),
                                        first_district_within_1km=int((np.array(top1) <= 1000).sum()),
                                        main_or_district_within_1km=int((np.array(top3) <= 1000).sum()),
                                        main_or_local_point_within_1km=int((np.array(point3) <= 1000).sum()))
    return report


def save(name, value):
    path = OUT / name
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


@torch.inference_mode()
def live(settings, reserved):
    import cv2
    from PIL import Image, ImageOps

    from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
    from models.belarus_v2 import normalized_mean
    from models.coverage_25 import describe_scores
    from models.fused_belarus_geolocator import FusedBelarusGeolocator

    cv2.setNumThreads(1)
    rows = read_rows(MANIFEST)
    if len(rows) != 60 or len({r["sequence_id"] for r in rows}) != 60:
        raise ValueError("Expected 60 photos from new capture series")
    if reserved.intersection(r["sequence_id"] for r in rows):
        raise ValueError("New test overlaps an earlier validation or test sequence")
    engine = FusedBelarusGeolocator()
    for source in (engine.gallery, engine.coverage_25.index):
        if set(source["sequence_ids"]).intersection(r["sequence_id"] for r in rows):
            raise ValueError("New test overlaps gallery sequences")
    gallery = engine.gallery
    policy, gate = settings if settings else ((850., .65), None)
    indices = build_indices(gallery, (policy,))
    policy_name = f"distinct_series_{policy[0]}_{policy[1]}"
    cache_path = OUT / "new_predictions.json"
    saved = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
    if saved.get("policy") != policy_name or saved.get("gate") != (list(gate) if gate else None):
        saved = {}
    records = saved.get("predictions", {})
    pending = [row for row in rows if row["image_id"] not in records]
    fraction = engine.settings["continuation"]["weight"]
    metric = engine.metric_config["metric_weight"]
    for start in range(0, len(pending), 6):
        batch, images = pending[start:start + 6], []
        for row in batch:
            with Image.open(ROOT / row["path"]) as photo:
                images.append(ImageOps.exif_transpose(photo).convert("RGB"))
        for row, image, patches in zip(batch, images, engine.patch_features(images), strict=True):
            vlad = aggregate_vlad(patches, engine.centers)
            mean = normalized_mean(patches)
            original = engine.locate_encoded(image, vlad, mean)
            base = np.asarray((original.latitude, original.longitude))
            votes = []
            if not original.geometrically_verified:
                model_input = torch.from_numpy(vlad), torch.from_numpy(mean)
                early, _, _ = engine.metric(*model_input)
                late, _, _ = engine.epoch120(*model_input)
                dino = (1 - metric) * describe_scores(vlad, mean, gallery)
                dino += (metric - fraction) * (engine.fusion["original_ref"] @ early.numpy())
                dino += fraction * (engine.fusion["final_ref"] @ late.numpy())
                votes = indices[original.city, policy[0]].rank(base, dino, engine.salad.similarity(image), policy[1])
            final = propose(base, votes, gate)[0] if gate else base
            records[row["image_id"]] = dict(base=base.tolist(), point=final.tolist(), city=original.city,
                                            centers=[v.center.tolist() for v in votes],
                                            local_points=[v.point.tolist() for v in votes],
                                            prior_areas=original.alternative_areas)
        save("new_predictions.json", dict(policy=policy_name, gate=gate, predictions=records))
        print(f"New holdout: {len(records)}/{len(rows)}", flush=True)
    by_id = [records[row["image_id"]] for row in rows]
    plan = dict(city=np.asarray([r["city"] for r in rows]), spatial_blocks=[r["spatial_block"] for r in rows],
                truth=np.asarray([(float(r["latitude"]), float(r["longitude"])) for r in rows]))
    base = np.asarray([r["base"] for r in by_id])
    final = np.asarray([r["point"] for r in by_id])
    report = comparison(plan, base, final)
    report["coverage"] = {}
    for field in ("centers", "local_points", "prior_areas"):
        hits = 0
        for gold, original, item in zip(plan["truth"], base, by_id, strict=True):
            points = np.asarray([original, *item[field]])
            hits += int(distances(np.broadcast_to(gold, points.shape), points).min() <= 1000)
        report["coverage"][field] = hits
    report["photos"] = len(rows)
    save("new_holdout.json", report)
    print(f"New holdout: {report['before']['within']['1000']} to {report['after']['within']['1000']}, "
          f"median {report['before']['median_m']:.0f} to {report['after']['median_m']:.0f} m", flush=True)


def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    gallery, extra, coverage = gallery_fields()
    assets = descriptors(gallery)
    indices = build_indices(gallery, POLICIES)
    plan, base, rows = evidence("val", gallery, extra, coverage, assets, indices, POLICIES)
    settings = fit(plan, base, rows)
    policy, gate = settings if settings else ((850., .65), None)
    validation = evaluate(plan, base, rows[policy], gate)
    print(f"Frozen validation policy: {settings}", flush=True)
    reserved = set(plan["sequence_ids"])
    plan, base, rows = evidence("test", gallery, extra, coverage, assets, indices, (policy,))
    reserved.update(plan["sequence_ids"])
    reserved.update(r["sequence_id"] for r in read_rows(PRIOR_HOLDOUT))
    test = evaluate(plan, base, rows[policy], gate)
    save("test.json", dict(settings=settings, validation=validation, test=test))
    print(f"Frozen: {test['before']['within']['1000']} to {test['after']['within']['1000']}, "
          f"median {test['before']['median_m']:.0f} to {test['after']['median_m']:.0f} m", flush=True)
    del gallery, extra, assets, rows, indices
    live(settings, reserved)


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
