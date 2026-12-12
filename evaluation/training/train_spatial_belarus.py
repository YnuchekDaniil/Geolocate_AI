import argparse
import json
from shutil import copyfile
from itertools import product

import numpy as np
import torch
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from evaluation.belarus import error_summary
from evaluation.belarus_features import load_split_features
from evaluation.benchmark_fresh_belarus import REPORT as FRESH, load_sample, paired_intervals
from evaluation.city_coverage import read_rows, reserved_sequences, write_rows
from evaluation.finetune_belarus import coordinates_in_meters
from evaluation.train_belarus import coords, distances
from evaluation.train_belarus_reranker import records
from models.belarus_reranker import file_digest
from models.belarus_v2 import CITIES, INDEX_FIELDS
from models.dense_belarus import RELEASE as DENSE, distance_matrix_m, nearby_candidates, refine_location
from models.finetuned_retrieval import RELEASE as PREVIOUS, base_city_margin, learned_city, load_state, read_classifier
from models.learned_belarus import GeoDescriptor, encode_index
from models.spatial_belarus import SpatialDescriptor, WORK, encode, location, posterior, rank_scores
from utils import ROOT

REPORT = ROOT / "output" / "belarus_spatial_training"
CANDIDATE = WORK / "spatial_candidate.npz"
SEED = 51773
EPOCHS = (2, 5, 9, 13)


def training_targets(index):
    xy = coordinates_in_meters(index)
    cities = (index["cities"] == CITIES[1]).astype(np.int64)
    cells = np.column_stack((cities, np.floor(xy / 1250).astype(int)))
    keys, assigned = np.unique(cells, axis=0, return_inverse=True)
    centers = np.stack([xy[assigned == i].mean(axis=0) for i in range(len(keys))])
    squared = np.square(xy[:, None, :] - centers[None, :, :]).sum(axis=2)
    target = (0.75 * np.exp(-squared / (2 * 550**2)) + 0.25 * np.exp(-squared / (2 * 1250**2)))
    target *= cities[:, None] == keys[None, :, 0]
    target /= target.sum(axis=1, keepdims=True)
    return xy, cities, assigned, target.astype(np.float32)


def mine_pairs(index, xy, sequences, teacher):
    near = cKDTree(xy).query_ball_point(xy, 280)
    anchors, positives, negatives = [], [], []
    vlad, mean = index["embeddings"], index["means"]
    for offset in range(0, len(xy), 160):
        batch = slice(offset, offset + 160)
        scores = 0.45 * (teacher[batch] @ teacher.T) + 0.4 * (vlad[batch] @ vlad.T) + 0.15 * (mean[batch] @ mean.T)
        for i, score in enumerate(scores, offset):
            cross = sequences != sequences[i]
            good = np.asarray(near[i], dtype=int)
            good = good[cross[good]]
            if not len(good):
                continue
            squared = np.square(xy - xy[i]).sum(axis=1)
            bad_scores = np.where(cross & (squared >= 900**2) & (squared <= 24000**2), score, -np.inf)
            bad = np.argpartition(bad_scores, -20)[-20:]
            bad = bad[np.isfinite(bad_scores[bad])]
            if len(bad):
                anchors.append(i)
                positives.append(good[np.argsort(-score[good])[:10]])
                negatives.append(bad)
    return np.asarray(anchors), positives, negatives


def spatial_loss(model, vlad, mean, meters, sequences, cities, regions, teacher, ids, count, weights):
    vectors, logits, spatial = model(vlad[ids], mean[ids])
    distance = torch.cdist(meters[ids[:count]], meters[ids], compute_mode="donot_use_mm_for_euclid_dist")
    separate = sequences[ids[:count], None] != sequences[ids][None, :]
    positive = separate & (distance <= 520)
    compared = separate & (positive | (distance >= 900))
    target = torch.exp(-0.5 * (distance / 245).square()) * positive
    target /= target.sum(dim=1, keepdim=True).clamp_min(1e-12)
    scores = (vectors[:count] @ vectors.T) / 0.082
    log_prob = F.log_softmax(scores.masked_fill(~compared, -1e4), dim=1)
    contrast = -(target * log_prob).sum(dim=1).mean()
    geocell = -(regions[ids] * F.log_softmax(spatial, dim=1)).sum(dim=1)
    geocell = (weights[ids] * geocell).sum() / weights[ids].sum()
    retention = (1 - (vectors * teacher[ids]).sum(dim=1)).mean()
    city = F.cross_entropy(logits, cities[ids])
    return contrast + 0.64 * geocell + 0.12 * city + 0.23 * retention


def old_predictions(split, ids):
    by_id = {row["image_id"]: entry for row, entry in records(split)}
    if set(by_id) != set(ids):
        raise ValueError("Previous benchmark queries differ")
    entries = [by_id[image_id] for image_id in ids]
    return (np.stack([entry.old_point for entry in entries]), np.asarray([entry.city for entry in entries]),
            np.asarray([entry.geometry_verified for entry in entries]))


def evaluate(index, old, scores, new_cities, config):
    old_points, old_cities, verified = old
    gallery = coords(index)
    points, cities = old_points.copy(), old_cities.copy()
    for i in np.flatnonzero(~verified):
        city = new_cities[i]
        if config["use_old_city"]:
            city = old_cities[i]
        limit = config["max_shift_m"]
        point, _ = location(index, gallery, scores[i], city, config)
        if city == old_cities[i] and distances(old_points[i:i+1], point[None, :])[0] > limit:
            continue
        cities[i], points[i] = city, point
    return points, cities


def quality(errors, cities):
    city_scores = []
    for city in CITIES:
        e = errors[cities == city]
        city_scores.append(0.55 * np.mean(e <= 1000) + 0.22 * np.mean(e <= 500)
                           + 0.15 * np.mean(e <= 2000) + 0.08 * (1 - min(np.median(e), 10000) / 10000))
    return float(np.mean(city_scores))


def features(index, queries):
    raw = 0.65 * (queries["embeddings"] @ index["embeddings"].T) + 0.35 * (queries["means"] @ index["means"].T)
    margin = base_city_margin(queries["embeddings"], queries["means"], read_classifier())
    return raw, margin


def choices(index, validation, actual, model, cells, raw, margin, old, previous_config, legacy=None):
    vectors, _, _ = encode(model, index)
    query, logits, regions = encode(model, validation)
    metric = query @ vectors.T
    likelihood = np.log(posterior(regions)[:, cells].clip(1e-8))
    new_cities = learned_city(margin, logits, previous_config["city_weight"])
    best = None
    gallery = coords(index)
    combinations = (product((0.2, 0.4, 0.6), (0.0, 0.015, 0.035, 0.065), (0.0,)) if legacy is None else
                    product((previous_config["metric_weight"], 0.45), (0.0, 0.022, 0.052), (0.4, 0.75, 1.0)))
    for mix, spatial, prior in combinations:
        base = dict(metric_weight=mix, spatial_weight=spatial, legacy_fraction=prior)
        scores = rank_scores(raw, metric, likelihood, base, legacy)
        for keep_city in (True, False):
            chosen = old[1] if keep_city else new_cities
            temporary = ~old[2]
            gallery_choices = [(i, nearby_candidates(index, scores[i], index["cities"] == chosen[i]))
                               for i in np.flatnonzero(temporary)]
            for radius, neighbors, temperature in ((350, 12, 0.045), (650, 20, 0.06), (1000, 32, 0.07)):
                cfg = dict(base, use_old_city=keep_city, radius_m=radius, neighbors=neighbors,
                           temperature=temperature, anchor_fraction=0.0)
                loc = old[0].copy()
                for i, ranked in gallery_choices:
                    point = gallery[ranked]
                    loc[i] = refine_location(point, scores[i, ranked], distance_matrix_m(point), (0, 0), cfg)
                new_error = distances(actual, loc)
                old_error = distances(actual, old[0])
                movement = distances(old[0], loc)
                for limit in (1200, 4500, 1e6):
                    accepted = (movement <= limit) | (chosen != old[1])
                    err = np.where(accepted, new_error, old_error)
                    score = quality(err, validation["cities"])
                    if best is None or score > best[0]:
                        best = score, dict(cfg, max_shift_m=limit), err, vectors
    return best


def train(index):
    WORK.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    validation = load_split_features("val")
    if set(index["sequence_ids"]) & reserved_sequences():
        raise ValueError("A held-out capture sequence appears in training")
    raw, margin = features(index, validation)
    actual = coords(validation)
    old = old_predictions("val", validation["image_ids"])
    baseline = distances(actual, old[0])
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    xy, cities, cells, targets = training_targets(index)
    groups = np.unique(index["sequence_ids"], return_inverse=True)[1]
    model = SpatialDescriptor(targets.shape[1])
    with np.load(PREVIOUS, allow_pickle=False) as archive:
        load_state(model.metric, archive)
        teacher = archive["learned_reference"]
        config = json.loads(str(archive["configuration"].item()))
    anchors, positives, negatives = mine_pairs(index, xy, groups, teacher)
    print(f"{len(anchors)} anchors from {len(index['image_ids'])} photographs, {targets.shape[1]} spatial classes", flush=True)
    weights = (1 / np.sqrt(np.bincount(cells)[cells] * np.bincount(groups)[groups])).astype(np.float32)
    tensors = tuple(torch.from_numpy(v) for v in (
        index["embeddings"], index["means"], xy.astype(np.float32), groups, cities, targets, teacher))
    optimizer = torch.optim.AdamW([
        {"params": model.metric.parameters(), "lr": 0.00018},
        {"params": [*model.refine.parameters(), *model.region.parameters()], "lr": 0.00085},
    ], weight_decay=0.015)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS[-1], eta_min=0.000035)
    best, history = -1, []
    baseline_score = quality(baseline, validation["cities"])
    print(f"Baseline validation={baseline_score:.5f}", flush=True)
    for epoch in range(1, EPOCHS[-1] + 1):
        model.train()
        order = rng.permutation(len(anchors))
        losses = []
        for start in range(0, len(order), 88):
            selected = order[start:start + 88]
            ids = np.concatenate((anchors[selected], [rng.choice(positives[i]) for i in selected],
                                  [rng.choice(negatives[i]) for i in selected]))
            optimizer.zero_grad(set_to_none=True)
            loss = spatial_loss(model, *tensors, ids, len(selected), torch.from_numpy(weights))
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        print(f"Epoch {epoch:02}: loss={np.mean(losses):.4f}", flush=True)
        if epoch in EPOCHS:
            score, selection, error, gallery = choices(index, validation, actual, model, cells, raw, margin, old, config)
            history.append(dict(epoch=epoch, score=score, metrics=error_summary(error)))
            print(f"Validation epoch {epoch}: {score:.5f}; <=1km: {np.count_nonzero(error <= 1000)}", flush=True)
            if score > best:
                best = score
                selection["epoch"] = epoch
                selection["city_weight"] = config["city_weight"]
                arrays = {f"model.{key}": value.detach().numpy() for key, value in model.state_dict().items()}
                temporary = CANDIDATE.with_suffix(".tmp.npz")
                np.savez_compressed(temporary, **arrays, gallery=gallery, cells=cells, regions=targets.shape[1],
                                    configuration=json.dumps(selection), dense_sha256=file_digest(DENSE),
                                    previous_sha256=file_digest(PREVIOUS))
                temporary.replace(CANDIDATE)
                document = dict(baseline=error_summary(baseline), candidate=error_summary(error),
                                baseline_score=baseline_score, score=score, config=selection)
            document.update(history=history, training_images=len(xy), training_anchors=len(anchors),
                            spatial_classes=targets.shape[1], validation_images=len(baseline))
            (REPORT / "validation.json").write_text(json.dumps(document, indent=2), encoding="utf-8")


def legacy_scores(queries):
    with np.load(PREVIOUS, allow_pickle=False) as archive:
        model = load_state(GeoDescriptor(), archive)
        vectors, _ = encode_index(model, queries)
        config = json.loads(str(archive["configuration"].item()))
        return vectors @ archive["learned_reference"].T, config


def calibrate(index):
    validation = load_split_features("val")
    raw, margin = features(index, validation)
    old = old_predictions("val", validation["image_ids"])
    legacy, previous_config = legacy_scores(validation)
    with np.load(CANDIDATE, allow_pickle=False) as archive:
        packed = dict(archive)
    if packed["dense_sha256"].item() != file_digest(DENSE) or packed["previous_sha256"].item() != file_digest(PREVIOUS):
        raise ValueError("Candidate assets do not match")
    model = load_state(SpatialDescriptor(int(packed["regions"])), packed)
    score, cfg, error, _ = choices(index, validation, coords(validation), model, packed["cells"],
                                     raw, margin, old, previous_config, legacy)
    path = REPORT / "validation.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["legacy_mix_score"] = score
    if score > document["score"]:
        cfg.update(epoch=document["config"]["epoch"], city_weight=previous_config["city_weight"])
        copyfile(CANDIDATE, WORK / "spatial_candidate_unmixed.npz")
        packed["configuration"] = json.dumps(cfg)
        temporary = CANDIDATE.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **packed)
        temporary.replace(CANDIDATE)
        document.update(score=score, config=cfg, candidate=error_summary(error))
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")
    print(f"Legacy blend validation={score:.5f}; selected={document['score']:.5f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(5)
    with threadpool_limits(limits=4):
        with np.load(DENSE, allow_pickle=False) as archive:
            index = {field: archive[field] for field in INDEX_FIELDS}
        (calibrate if args.calibrate else train)(index)
