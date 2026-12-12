"""Fit on gallery drives, calibrate on held-out blocks, and replay frozen photos."""
import argparse
import json
from itertools import product

import numpy as np
import torch
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from evaluation.belarus import error_summary
from evaluation.benchmark_belarus_spatial_ranking import baseline_inputs, gallery_fields, quality
from evaluation.benchmark_scene_consensus import sample_data
from evaluation.city_coverage import read_rows
from evaluation.collect_belarus_final_holdout import MANIFEST
from evaluation.train_belarus import distances
from models.belarus_cross_drive import proposal, weighted_vlad
from utils import ROOT

OUT = ROOT / "output/belarus_cross_drive"


def mine(index, city):
    rows = np.flatnonzero(index["cities"] == city)
    features = index["embeddings"][rows]
    sequences = index["sequence_ids"][rows]
    latitude = index["latitudes"][rows]
    xy = np.column_stack((latitude, index["longitudes"][rows])) * [111195, 111195 * np.cos(np.radians(latitude.mean()))]
    _, seeds = np.unique(sequences, return_index=True)
    rng = np.random.default_rng(413)
    anchors = np.unique(np.r_[seeds, rng.permutation(len(rows))[:1600]])
    neighbors = cKDTree(xy).query_ball_point(xy[anchors], 110)
    pairs = []
    for start in range(0, len(anchors), 64):
        chosen = anchors[start:start + 64]
        raw = features[chosen] @ features.T
        for offset, anchor in enumerate(chosen):
            ids = np.asarray(neighbors[start + offset])
            # Use two nearby but visually different shots from different drives.
            dist = np.linalg.norm(xy[ids] - xy[anchor], axis=1)
            valid = (dist >= 20) & (sequences[ids] != sequences[anchor]) & (raw[offset, ids] >= .32)
            near = ids[valid]
            if not len(near):
                continue
            best = near[raw[offset, near].argmax()]
            challenging = near[np.argsort(raw[offset, near])[-min(4, len(near))]]
            away = np.linalg.norm(xy - xy[anchor], axis=1)
            false = np.where((away > 1100) & (away < 7000) & (sequences != sequences[anchor]),
                             raw[offset], -np.inf)
            order = np.argsort(-false, kind="stable")
            top = order[:80]
            _, distinct = np.unique(sequences[top], return_index=True)
            negatives = top[np.sort(distinct)[:8]]
            if len(negatives) == 8 and np.isfinite(false[negatives]).all():
                pairs.extend((anchor, positive, negatives) for positive in dict.fromkeys((best, challenging)))
    query = np.asarray([a for a, _, _ in pairs])
    target = np.stack([np.r_[p, n] for _, p, n in pairs])
    summaries = []
    for start in range(0, len(query), 96):
        batch = slice(start, start + 96)
        q = features[query[batch]].reshape(-1, 1, 32, 384)
        r = features[target[batch]].reshape(-1, 9, 32, 384)
        summaries.append(tuple(term.sum(axis=-1) for term in (q * r, q ** 2, r ** 2)))
    return [np.concatenate(part) for part in zip(*summaries, strict=True)], len(np.unique(query))


def fit(index, city):
    (dot, q_norm, r_norm), anchors = mine(index, city)
    dot, q_norm, r_norm = map(torch.from_numpy, (dot, q_norm, r_norm))
    theta = torch.nn.Parameter(torch.zeros(32))
    optimizer = torch.optim.AdamW([theta], lr=.035)
    rng = np.random.default_rng(382)
    for epoch in range(30):
        for ids in np.array_split(rng.permutation(len(dot)), 1 + len(dot) // 200):
            weight = theta.clamp(-.9, .9).exp()
            norm = ((q_norm[ids] @ weight) * (r_norm[ids] @ weight)).clamp_min(1e-9).sqrt()
            similarity = (dot[ids] @ weight) / norm
            loss = -F.log_softmax(similarity / .065, dim=1)[:, 0].mean() + .055 * theta.square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch in (0, 9, 19, 29):
            print(f"{city} epoch {epoch + 1}/30: {loss.item():.4f}", flush=True)
    return theta.detach().clamp(-.9, .9).exp().numpy(), dict(anchors=anchors, pairs=len(dot))


def signals(index, refs, weights, queries, places, base, allowed):
    raw = .65 * (queries["embeddings"] @ index["embeddings"].T) + .35 * (queries["means"] @ index["means"].T)
    for city, ref in refs.items():
        ids = np.flatnonzero((places == city) & allowed)
        if not len(ids):
            continue
        new = .65 * (weighted_vlad(queries["embeddings"][ids], weights[city]) @ ref.T)
        new += .35 * (queries["means"][ids] @ index["means"].T)
        for i, learned in zip(ids, new, strict=True):
            yield i, raw[i], learned, places[i], base[i]


def build(index, refs, weights, queries, places, base, allowed, policies):
    result = {key: (base.copy(), np.full(len(base), -np.inf), np.zeros(len(base), dtype=int)) for key in policies}
    for i, raw, learned, city, point in signals(index, refs, weights, queries, places, base, allowed):
        for blend, radius in policies:
            pts, strength, support = result[blend, radius]
            pts[i], strength[i], matches = proposal(index, raw, learned, city, point, blend, radius)
            support[i] = len(matches)
    return result


def adjust(base, proposal_data, gate):
    pts, strength, support = proposal_data
    match, votes, cap, fraction = gate
    move = distances(base, pts)
    use = (strength >= match) & (support >= votes) & (move <= cap)
    return np.where(use[:, None], base + (pts - base) * fraction, base)


def read_split(split, extra, coverage):
    plan, base, _, places = baseline_inputs(split, extra, coverage)
    ids, queries = sample_data(split)
    if not np.array_equal(ids, plan["image_ids"]):
        raise ValueError("Held-out queries do not match the baseline")
    return plan, base, places, queries


def compare_fresh(index, rows):
    from PIL import Image, ImageOps

    from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
    from models.belarus_v2 import normalized_mean
    from models.geolocator import LocalGeolocator

    baseline = ROOT / "output/belarus_expanded_salad/fresh_holdout.json"
    original = json.loads(baseline.read_text(encoding="utf-8"))["predictions"]
    paths = {r["image_id"]: ROOT / r["path"] for r in rows}
    if len(original) != len(paths) or set(paths) != {r["image_id"] for r in original}:
        raise ValueError("Fresh replay uses a different set of photos")
    with np.load(OUT / "candidate.npz", allow_pickle=False) as archive:
        if not np.array_equal(archive["ids"], index["image_ids"]):
            raise ValueError("Candidate was trained with a different gallery")
        weights = {"Minsk": archive["weights"]}
        policy, gate = tuple(archive["policy"]), archive["gate"]
    refs = {c: weighted_vlad(index["embeddings"], w) for c, w in weights.items()}
    base = np.array([(r["predicted_latitude"], r["predicted_longitude"]) for r in original])
    truth = np.array([(r["latitude"], r["longitude"]) for r in original])
    cities = np.array([r["city"] for r in original])
    eligible = [i for i, row in enumerate(original)
                if row["automatic_city"] == "Minsk" and not row["geometrically_verified"]]
    model = LocalGeolocator()
    vlad, mean = [], []
    for start in range(0, len(eligible), 6):
        photos = []
        for i in eligible[start:start + 6]:
            with Image.open(paths[original[i]["image_id"]]) as photo:
                photos.append(ImageOps.exif_transpose(photo).convert("RGB"))
        for patches in model.patch_features(photos):
            vlad.append(aggregate_vlad(patches, model.centers))
            mean.append(normalized_mean(patches))
    updated = base.copy()
    untrained = base.copy()
    if eligible:
        query = {"embeddings": np.asarray(vlad), "means": np.asarray(mean)}
        places = np.full(len(eligible), "Minsk")
        active = np.ones(len(eligible), dtype=bool)
        settings = (policy, (0., policy[1]))
        evidence = build(index, refs, weights, query, places, base[eligible], active, settings)
        updated[eligible] = adjust(base[eligible], evidence[policy], gate)
        untrained[eligible] = adjust(base[eligible], evidence[settings[1]], gate)
    before, after, control = (distances(truth, points) for points in (base, updated, untrained))
    report = dict(eligible=len(eligible), changed=int(np.any(updated != base, axis=1).sum()),
                  rescued=int(((before > 1000) & (after <= 1000)).sum()),
                  lost=int(((before <= 1000) & (after > 1000)).sum()),
                  before=error_summary(before), after=error_summary(after), uniform_control=error_summary(control),
                  by_city={str(city): dict(before=error_summary(before[cities == city]),
                                           after=error_summary(after[cities == city]),
                                           uniform_control=error_summary(control[cities == city]))
                           for city in np.unique(cities)},
                  predictions=[dict(image_id=r["image_id"], city=r["city"], before_m=a, after_m=b, uniform_m=c)
                               for r, a, b, c in zip(original, before, after, control, strict=True)])
    (OUT / "fresh.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print({k: v for k, v in report.items() if k != "predictions"}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Replay the saved candidate without training")
    args = parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    primary, extra, coverage = gallery_fields()
    fields = ("image_ids", "cities", "sequence_ids", "latitudes", "longitudes", "embeddings", "means")
    index = {k: np.concatenate((primary[k], extra[k])) for k in fields}
    fresh = read_rows(MANIFEST)
    for k in ("image_id", "sequence_id"):
        if set(index[k + "s"]) & {r[k] for r in fresh}:
            raise ValueError(f"{k} overlap with fresh holdout")
    del primary
    if args.fresh:
        compare_fresh(index, fresh)
        return
    weights, training = fit(index, "Minsk")
    weights = {"Minsk": weights}
    refs = {c: weighted_vlad(index["embeddings"], w) for c, w in weights.items()}
    plan, base, places, queries = read_split("val", extra, coverage)
    policies = tuple(product((.35, .7, 1.), (300, 600, 900)))
    evidence = build(index, refs, weights, queries, places, base, ~plan["paused"], policies)
    mask = plan["city"] == "Minsk"
    initial = distances(plan["truth"], base)
    best, settings = (quality(initial[mask]), quality(initial)), None
    for policy, gate in product(policies, product((.35, .45, .55, .65), (2, 3), (2000, 5000, 9000), (.5, 1.))):
        error = distances(plan["truth"], adjust(base, evidence[policy], gate))
        value = quality(error[mask]), quality(error)
        if value > best and value[1] >= quality(initial):
            best, settings = value, (policy, gate)
    print(f"Calibration: {settings}; {best}", flush=True)
    plan, base, places, queries = read_split("test", extra, coverage)
    updated = base
    if settings:
        policy, gate = settings
        evidence = build(index, refs, weights, queries, places, base, ~plan["paused"], (policy,))
        updated = adjust(base, evidence[policy], gate)
        np.savez(OUT / "candidate.npz", weights=weights["Minsk"], policy=policy, gate=gate, ids=index["image_ids"])
    before, after = (distances(plan["truth"], pts) for pts in (base, updated))
    report = dict(settings=settings, training=training, changed=int((before != after).sum()),
                  before=error_summary(before), after=error_summary(after),
                  by_city={str(city): dict(before=error_summary(before[plan["city"] == city]),
                                           after=error_summary(after[plan["city"] == city]))
                           for city in np.unique(plan["city"])})
    (OUT / "test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
