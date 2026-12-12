"""Fit the extra reference stage on validation, then replay the 600-photo test."""
import json
from itertools import product

import numpy as np
from threadpoolctl import threadpool_limits

from evaluation import encode_belarus_salad as salad
from evaluation.belarus import error_summary
from evaluation.benchmark_belarus_spatial_ranking import baseline_inputs, gallery_fields, quality
from evaluation.benchmark_fresh_belarus import paired_intervals
from evaluation.encode_expanded_salad import OUTPUT
from evaluation.train_belarus import distances
from models.belarus_expanded_salad import propose
from models.belarus_salad_refinement import cache_directory


def features(index):
    salad.WORK = cache_directory()
    salad.CHECKPOINT = salad.WORK / "dino_salad.ckpt"
    signature = salad.model_signature()
    parts = []
    for start in range(0, len(index["image_ids"]), salad.CHUNK):
        with np.load(OUTPUT / "features" / f"batch_{start:05}.npz", allow_pickle=False) as data:
            if (data["signature"].item() != signature
                    or not np.array_equal(data["ids"], index["image_ids"][start:start + salad.CHUNK])):
                raise ValueError("Expanded SALAD reference mismatch")
            parts.append(data["features"])
    return np.concatenate(parts), signature


def candidates(plan, base, dino, similarity, guesses, index, radius, weight):
    results = [propose(index, d, s, p, c, radius, weight) if not paused else None
               for d, s, p, c, paused in zip(dino, similarity, base, guesses, plan["paused"], strict=True)]
    return (
        np.array([r.point if r else b for r, b in zip(results, base, strict=True)]),
        np.array([r.strongest if r else -np.inf for r in results]),
        np.array([r.gain if r else -np.inf for r in results]),
        np.array([len(r.rows) if r else 0 for r in results]),
        np.array([r.shift if r else 0 for r in results]),
    )


def choose(base, values, minimum, gain, votes, cap, fraction):
    points, strength, improvement, counts, shift = values
    accepted = (strength >= minimum) & (improvement >= gain) & (counts >= votes) & (shift <= cap)
    return np.where(accepted[:, None], base + (points - base) * fraction, base)


def inputs(split, index, coverage, embedding, signature):
    plan, base, dino, guesses = baseline_inputs(split, index, coverage)
    vectors = salad.encoded(split, plan["image_ids"], signature)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return plan, base, dino, vectors @ embedding.T, guesses


def main():
    _, index, coverage = gallery_fields()
    archive, signature = features(index)
    reference = archive.astype(np.float32)
    reference /= np.linalg.norm(reference, axis=1, keepdims=True)
    plan, base, dino, sal, city = inputs("val", index, coverage, reference, signature)
    error = distances(plan["truth"], base)
    best, settings = quality(error), None
    for radius, weight in product((300, 600, 900), (.30, .65, 1.0)):
        values = candidates(plan, base, dino, sal, city, index, radius, weight)
        for gate in product((.50, .60, .70, .80), (0., .02, .055), (2, 3), (1500, 3500, 7000), (.5, 1.)):
            new_error = distances(plan["truth"], choose(base, values, *gate))
            score = quality(new_error)
            if score > best and np.median(new_error) <= np.median(error):
                best, settings = score, (radius, weight, *gate)
    print(f"Frozen validation policy: {settings}, {best}", flush=True)
    plan, base, dino, sal, city = inputs("test", index, coverage, reference, signature)
    points = choose(base, candidates(plan, base, dino, sal, city, index, *settings[:2]), *settings[2:]) if settings else base
    before, after = (distances(plan["truth"], p) for p in (base, points))
    paired = [dict(city=str(label), spatial_block=str(block), dense_error_m=old, final_error_m=new)
              for label, block, old, new in zip(plan["city"], plan["spatial_blocks"], before, after, strict=True)]
    passed = (quality(after) > quality(before) and np.median(after) < np.median(before)
              and all((after[plan["city"] == c] <= 1000).sum() >= (before[plan["city"] == c] <= 1000).sum()
                      for c in np.unique(plan["city"])))
    result = dict(settings=settings, passes_comparison=passed, images=len(before),
                  before=error_summary(before), after=error_summary(after),
                  rescued=int(((before > 1000) & (after <= 1000)).sum()),
                  regressed=int(((before <= 1000) & (after > 1000)).sum()),
                  by_city={str(c): dict(before=error_summary(before[plan["city"] == c]),
                                        after=error_summary(after[plan["city"] == c])) for c in np.unique(plan["city"])},
                  gain_95=paired_intervals(paired)["paired_improvement"])
    (OUTPUT / "test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if settings:
        np.savez(OUTPUT / "candidate.npz", ids=index["image_ids"], features=archive, settings=settings)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
