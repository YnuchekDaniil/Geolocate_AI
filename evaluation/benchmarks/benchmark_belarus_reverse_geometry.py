"""Replay reverse-direction SIFT checks on the archived first-point tests."""
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import cv2
import numpy as np
import torch
from PIL import Image, ImageFile, ImageOps
from threadpoolctl import threadpool_limits

from evaluation.benchmark_belarus_dense_geometry_recheck import read
from evaluation.benchmark_belarus_geometry_consensus import comparison
from evaluation.benchmark_belarus_spatial_ranking import gallery_fields, quality
from evaluation.train_belarus import distances
from models.belarus_geometry import local_features
from models.belarus_reverse_geometry import choose, reverse_support, shortlist
from models.dense_belarus import RELEASE as DENSE
from utils import ROOT

OUT = ROOT / "output/belarus_reverse_geometry"


def collect(split, gallery, plan, inputs):
    cache = OUT / f"{split}_scores.json"
    ids = list(plan["image_ids"])
    archived = json.loads(cache.read_text(encoding="utf-8")) if cache.is_file() else {}
    if archived.get("ids") == ids:
        return [(np.asarray(r, dtype=int), np.asarray(v)) for r, v in archived["evidence"]]

    def one(i):
        if inputs[i] is None:
            return [], []
        candidates = shortlist(*inputs[i])
        if not len(candidates):
            return [], []
        with Image.open(ROOT / plan["query_paths"][i]) as opened:
            query = local_features(ImageOps.exif_transpose(opened))
        scores = reverse_support(gallery, query, candidates, use_blas=True)
        return candidates.tolist(), scores.tolist()

    found = []
    with threadpool_limits(1), ThreadPoolExecutor(max_workers=5) as pool:
        for i, item in enumerate(pool.map(one, range(len(ids))), 1):
            found.append(item)
            if i % 80 == 0:
                print(f"{split}: {i}/{len(ids)} reverse checks", flush=True)
    cache.write_text(json.dumps(dict(ids=ids, evidence=found)), encoding="utf-8")
    return [(np.asarray(r, dtype=int), np.asarray(v)) for r, v in found]


def run(gallery, sample, backward, settings):
    _, base, cities, inputs, _ = sample
    values = base.copy()
    if settings:
        for i, (item, (tried, reverse)) in enumerate(zip(inputs, backward, strict=True)):
            if item is not None and len(tried):
                result = choose(gallery, base[i], cities[i], *item, tried, reverse, settings)
                if result is not None:
                    values[i] = result[1]
    return values


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    OUT.mkdir(exist_ok=True)
    gallery, extension, config = gallery_fields()
    with np.load(DENSE, allow_pickle=False) as archive:
        dense_end = len(archive["image_ids"])
    val = read("val", extension, config, gallery, dense_end)
    plan, base, _, inputs, _ = val
    reverse = collect("val", gallery, plan, inputs)
    before = distances(plan["truth"], base)
    by_city = [plan["city"] == city for city in np.unique(plan["city"])]
    best, choice = (quality(before), 0), None
    for settings in product((15., 18., 22., 26.), (4., 7.), (4000., 12000., 22000.), (2., 4.)):
        updated = run(gallery, val, reverse, settings)
        errors = distances(plan["truth"], updated)
        key = quality(errors), -int(np.any(base != updated, axis=1).sum())
        if (key > best and np.median(errors) <= np.median(before)
                and all((errors[m] <= 1000).sum() >= (before[m] <= 1000).sum() for m in by_city)):
            best, choice = key, settings
    valid = comparison(plan, base, run(gallery, val, reverse, choice))
    print(f"Frozen validation policy: {choice}", flush=True)
    test = read("test", extension, config, gallery, dense_end)
    plan, base, _, inputs, _ = test
    if choice:
        reverse = collect("test", gallery, plan, inputs)
        finished = run(gallery, test, reverse, choice)
    else:
        finished = base
    evaluated = comparison(plan, base, finished)
    (OUT / "test.json").write_text(json.dumps(dict(settings=choice, val=valid, test=evaluated), indent=2),
                                   encoding="utf-8")
    print(f"Frozen: {evaluated['rescued']} recovered; {evaluated['lost']} lost; "
          f"median {evaluated['after']['median_m']:.0f} m", flush=True)


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
