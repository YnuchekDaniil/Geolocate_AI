"""Compare SIFT and cached DINOv2 patch geometry on the same SALAD candidate pairs."""
import json
import sys
from functools import lru_cache

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from evaluation.benchmark_belarus_salad import load
from evaluation.benchmark_salad_consensus import gallery
from evaluation.patch_consensus_belarus import preexisting, tokens_path
from evaluation.train_belarus import distances
from evaluation.verify_belarus_salad import geometry_inputs
from models.patch_consensus import geometrical_support, prepare_tokens
from utils import ROOT

REPORT = ROOT / "output/belarus_salad_patch_evidence"


def main(full_test=False):
    known = preexisting()
    index = gallery()
    REPORT.mkdir(exist_ok=True)
    test_points = ROOT / "output/belarus_salad_scales/test_points.npz"
    with np.load(test_points) as baseline:
        expected = dict(zip(baseline["ids"], baseline["points"], strict=True))

    @lru_cache(maxsize=256)
    def descriptor(key):
        source = known.get(key, tokens_path(key))
        if not source.is_file():
            return None
        if source.suffix == ".npz":
            with np.load(source) as archive:
                token = archive["features"]
        else:
            token = np.load(source)
        if token.shape != (256, 384):
            raise ValueError(f"Unexpected DINOv2 shape for {key}")
        return prepare_tokens(token)

    for split in ("val", "test"):
        if full_test and split == "val" and (REPORT / "val_scores.npz").is_file():
            continue
        plan, _ = load(split)
        rows, sift = geometry_inputs(split, 0)
        coords = np.stack((index["latitudes"][rows], index["longitudes"][rows]), axis=-1)
        truth = np.broadcast_to(plan["truth"][:, None, :], coords.shape)
        near = distances(truth.reshape(-1, 2), coords.reshape(-1, 2)).reshape(rows.shape) <= 1000
        active = ~plan["paused"]
        if split == "test" and not full_test:
            baseline = distances(plan["truth"], np.array([expected[key] for key in plan["image_ids"]]))
            active &= baseline > 1000
        coverage = np.zeros(rows.shape, dtype=bool)
        score = np.zeros(rows.shape, dtype=np.float32)
        for n, i in enumerate(np.flatnonzero(active), 1):
            query = descriptor(str(plan["image_ids"][i]))
            if query is None:
                continue
            for j, row in enumerate(rows[i]):
                reference = descriptor(str(index["image_ids"][row]))
                if reference is not None:
                    coverage[i, j] = True
                    score[i, j] = geometrical_support(query, reference)[0]
            if n % 50 == 0:
                print(f"{split}: {n} queries", flush=True)
        matched = near & coverage
        far = ~near & coverage
        summary = dict(active_queries=int(active.sum()), common_pairs=int(coverage.sum()),
                       nearby_pairs=int(matched.sum()), distant_pairs=int(far.sum()),
                       nearby_sift=int((matched & (sift > 0)).sum()),
                       distant_sift=int((far & (sift > 0)).sum()),
                       nearby_patch=int((matched & (score > 0)).sum()),
                       distant_patch=int((far & (score > 0)).sum()),
                       nearby_patch_only_queries=int(((matched & (score > 0)).any(axis=1) &
                                                      ~(matched & (sift > 0)).any(axis=1)).sum()),
                       nearby_sift_only_queries=int(((matched & (sift > 0)).any(axis=1) &
                                                     ~(matched & (score > 0)).any(axis=1)).sum()))
        label = "test_full" if split == "test" and full_test else split
        np.savez_compressed(REPORT / f"{label}_scores.npz", ids=plan["image_ids"], rows=rows,
                            available=coverage, patch=score, sift=sift)
        (REPORT / f"{label}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(split, summary, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        main("--all-test" in sys.argv[1:])
