"""Compare street-specific and raw SALAD retrieval on fixed local splits."""
import json
from itertools import product

import numpy as np
import torch
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from evaluation import encode_belarus_salad as salad
from evaluation.belarus import error_summary
from evaluation.benchmark_belarus_spatial_ranking import baseline_inputs, gallery_fields, quality
from evaluation.benchmark_expanded_salad import features
from evaluation.city_coverage import read_rows
from evaluation.collect_belarus_final_holdout import MANIFEST
from evaluation.train_belarus import distances
from models.belarus_salad import SaladDescriptor, image_tensor
from models.belarus_salad_refinement import cache_directory
from models.belarus_spatial_ranking import coordinates
from models.belarus_street_specificity import estimate
from utils import ROOT

OUTPUT = ROOT / "output/belarus_street_specificity"


def unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-8)


def reference_similarity(index, vectors):
    """Learn which references commonly match visually unrelated streets."""
    random = np.random.default_rng(954)
    points = coordinates(index)
    sequences = index["sequence_ids"]
    penalty = np.zeros(len(points), dtype=np.float32)
    for city in np.unique(index["cities"]):
        refs = np.flatnonzero(index["cities"] == city)
        shuffled = random.permutation(refs)
        _, first = np.unique(sequences[shuffled], return_index=True)
        probes = shuffled[np.sort(first)[:720]]
        if len(probes) < 32:
            raise ValueError(f"{city} has too few independent drives")
        for start in range(0, len(refs), 128):
            batch = refs[start:start + 128]
            true = np.repeat(points[batch], len(probes), axis=0)
            compare = np.tile(points[probes], (len(batch), 1))
            meters = distances(true, compare).reshape(len(batch), len(probes))
            similarity = vectors[batch] @ vectors[probes].T
            usable = (meters >= 1200) & (sequences[batch, None] != sequences[probes])
            nearest = np.partition(np.where(usable, similarity, -np.inf), -12, axis=1)[:, -12:]
            if not np.isfinite(nearest).all():
                raise ValueError("Not enough different streets to estimate reference specificity")
            penalty[batch] = nearest.mean(axis=1)
    return penalty


def hypotheses(index, reference, penalty, queries, base, cities, enabled, policies):
    result = {k: (base.copy(), np.zeros(len(base)), np.zeros(len(base), dtype=int), np.zeros(len(base)))
              for k in policies}
    points = coordinates(index)
    active = np.flatnonzero(enabled)
    for start in range(0, len(active), 32):
        ids = active[start:start + 32]
        scores = queries[ids] @ reference.T
        for i, original in zip(ids, scores, strict=True):
            for weight, radius in policies:
                # The raw control uses identical spatial voting with no reference penalty.
                corrected = original - weight * penalty
                dst, gain, votes, shift = result[weight, radius]
                dst[i], gain[i], votes[i], shift[i] = estimate(
                    base[i], index, points, cities[i], original, corrected, radius, .7)
    return result


def choose(base, evidence, gate):
    target, gain, support, shift = evidence
    minimum, votes, cap, fraction = gate
    change = (gain >= minimum) & (support >= votes) & (shift <= cap)
    return np.where(change[:, None], base + (target - base) * fraction, base)


def metrics(base, target, truth, cities):
    before, after = (distances(truth, points) for points in (base, target))
    return dict(changed=int(np.any(base != target, axis=1).sum()),
                rescued=int(((before > 1000) & (after <= 1000)).sum()),
                lost=int(((before <= 1000) & (after > 1000)).sum()),
                before=error_summary(before), after=error_summary(after),
                by_city={str(city): dict(before=error_summary(before[cities == city]),
                                         after=error_summary(after[cities == city])) for city in np.unique(cities)})


@torch.inference_mode()
def fresh(index, reference, penalty, settings):
    report = ROOT / "output/belarus_expanded_salad/fresh_holdout.json"
    records = json.loads(report.read_text(encoding="utf-8"))["predictions"]
    rows = {r["image_id"]: r for r in read_rows(MANIFEST)}
    if len(records) != 60 or set(rows) != {r["image_id"] for r in records}:
        raise ValueError("Independent holdout must match the archived baseline")
    for key in ("image_id", "sequence_id"):
        if {r[key] for r in rows.values()} & set(index[key + "s"]):
            raise ValueError(f"{key} overlap in the independent holdout")
    active = np.array([not r["geometrically_verified"] and r["automatic_city"] == "Minsk" for r in records])
    model = SaladDescriptor(cache_directory() / "dino_salad.ckpt")
    queries = np.zeros((len(records), reference.shape[1]), dtype=np.float32)
    ids = np.flatnonzero(active)
    for start in range(0, len(ids), 6):
        batch, images = ids[start:start + 6], []
        for i in batch:
            with Image.open(ROOT / rows[records[i]["image_id"]]["path"]) as photo:
                images.append(image_tensor(ImageOps.exif_transpose(photo)))
        queries[batch] = unit(model(torch.from_numpy(np.stack(images))).numpy())
    base = np.array([(r["predicted_latitude"], r["predicted_longitude"]) for r in records])
    truth = np.array([(r["latitude"], r["longitude"]) for r in records])
    cities = np.array([r["city"] for r in records])
    places = np.array([r["automatic_city"] for r in records])
    return evaluate(index, reference, penalty, queries, base, truth, places, cities, active, settings)


def evaluate(index, reference, penalty, queries, base, truth, places, cities, active, settings):
    if settings is None:
        return metrics(base, base, truth, cities)
    policy, gate = settings
    raw = (0., policy[1])
    evidence = hypotheses(index, reference, penalty, queries, base, places, active, (policy, raw))
    result = metrics(base, choose(base, evidence[policy], gate), truth, cities)
    result["raw_ablation"] = metrics(base, choose(base, evidence[raw], gate), truth, cities)
    return result


def main():
    torch.set_num_threads(4)
    OUTPUT.mkdir(exist_ok=True)
    main_index, extra, coverage = gallery_fields()
    extra_vectors, signature = features(extra)
    gallery = salad.encoded("gallery", main_index["image_ids"], signature)
    reference = unit(np.concatenate((gallery, extra_vectors)))
    del gallery, extra_vectors
    keys = ("image_ids", "sequence_ids", "cities", "latitudes", "longitudes")
    index = {k: np.concatenate((main_index[k], extra[k])) for k in keys}
    del main_index
    penalty = reference_similarity(index, reference)
    plan, base, _, places = baseline_inputs("val", extra, coverage)
    vectors = unit(salad.encoded("val", plan["image_ids"], signature))
    active = ~plan["paused"] & (places == "Minsk")
    policies = tuple(product((.25, .6, 1.), (325, 650, 1150)))
    candidates = hypotheses(index, reference, penalty, vectors, base, places, active, policies)
    mins = plan["city"] == "Minsk"
    before = distances(plan["truth"], base)
    key, settings = (quality(before[mins]), quality(before)), None
    for policy, gate in product(policies, product((.036, .07, .13, .22), (2, 3, 5), (1400, 3500, 6500), (.5, 1.))):
        error = distances(plan["truth"], choose(base, candidates[policy], gate))
        value = quality(error[mins]), quality(error)
        if value > key and np.median(error[mins]) <= np.median(before[mins]) and value[1] >= quality(before):
            key, settings = value, (policy, gate)
    print(f"Frozen validation policy: {settings}; {key}", flush=True)
    validation = evaluate(index, reference, penalty, vectors, base, plan["truth"], places, plan["city"], active, settings)
    plan, base, _, places = baseline_inputs("test", extra, coverage)
    vectors = unit(salad.encoded("test", plan["image_ids"], signature))
    test = evaluate(index, reference, penalty, vectors, base, plan["truth"], places, plan["city"],
                    ~plan["paused"] & (places == "Minsk"), settings)
    report = dict(settings=settings, validation=validation, test=test)
    (OUTPUT / "test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Frozen test: {test['before']['median_m']:.0f} to {test['after']['median_m']:.0f} m", flush=True)
    if settings:
        holdout = fresh(index, reference, penalty, settings)
        (OUTPUT / "fresh.json").write_text(json.dumps(holdout, indent=2), encoding="utf-8")
        print(f"New holdout: {holdout['before']['median_m']:.0f} to {holdout['after']['median_m']:.0f} m", flush=True)
        np.savez_compressed(OUTPUT / "candidate.npz", ids=index["image_ids"], penalty=penalty,
                            signature=signature, policy=settings[0], gate=settings[1])


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
