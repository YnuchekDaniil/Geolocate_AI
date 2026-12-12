"""Compare geometry on a new shortlist with the released local pipeline."""
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import cv2
import numpy as np
import torch
from PIL import Image, ImageFile, ImageOps
from threadpoolctl import threadpool_limits

from evaluation.belarus import error_summary
from evaluation.benchmark_belarus_spatial_ranking import baseline_inputs, descriptors, gallery_fields, gallery_scores
from evaluation.benchmark_fresh_belarus import paired_intervals
from evaluation.train_belarus import distances
from models.belarus_expanded_geometry import choose, measure, shortlist
from models.belarus_geometry import local_features
from models.belarus_spatial_ranking import coordinates
from utils import ROOT

OUTPUT = ROOT / "output/belarus_expanded_geometry"


def collect(split, gallery, extra, coverage, assets):
    plan, base, extra_scores, guesses = baseline_inputs(split, extra, coverage)
    cache = OUTPUT / f"{split}_evidence.json"
    if cache.is_file():
        rows = json.loads(cache.read_text(encoding="utf-8"))
        if rows["ids"] == plan["image_ids"].tolist():
            return plan, base, rows["observations"]
    coords, xcoords = coordinates(gallery), coordinates(extra)
    observations = []

    def score(i, selected):
        if not selected:
            return []
        with Image.open(ROOT / plan["query_paths"][i]) as raw:
            query = local_features(ImageOps.exif_transpose(raw), bottom_margin=.06)
        return measure(query, selected, gallery, extra)

    with ThreadPoolExecutor(max_workers=6) as pool:
        for offset, dino, sal in gallery_scores(split, plan, gallery, extra, assets):
            tasks = []
            for j, i in enumerate(range(offset, offset + len(dino))):
                refs = [] if plan["paused"][i] else shortlist(
                    base[i], guesses[i], gallery, coords, dino[j], sal[j], extra, xcoords, extra_scores[i])
                tasks.append((i, refs))
            with threadpool_limits(limits=1):
                observations.extend(pool.map(lambda task: score(*task), tasks))
            print(f"{split} geometry: {len(observations)}/{len(base)}", flush=True)
    cache.write_text(json.dumps(dict(ids=plan["image_ids"].tolist(), observations=observations)), encoding="utf-8")
    return plan, base, observations


def apply(plan, base, evidence, settings):
    positions = np.asarray([choose(point, rows, *settings)[0] for point, rows in zip(base, evidence, strict=True)])
    return positions, distances(plan["truth"], positions)


def quality(error):
    return int(np.sum(error <= 1000)), -float(np.median(error)), int(np.sum(error <= 100))


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    OUTPUT.mkdir(exist_ok=True)
    gallery, extra, coverage = gallery_fields()
    assets = descriptors(gallery)
    val, base, evidence = collect("val", gallery, extra, coverage, assets)
    best = quality(distances(val["truth"], base))
    settings = None
    for proposal in product((12., 16., 21.), (3., 5., 8.), (1800, 4000, 9000)):
        _, error = apply(val, base, evidence, proposal)
        result = quality(error)
        if result > best:
            best, settings = result, proposal
    print(f"Frozen validation settings: {settings}, {best}", flush=True)
    plan, base, evidence = collect("test", gallery, extra, coverage, assets)
    before = distances(plan["truth"], base)
    points, after = apply(plan, base, evidence, settings) if settings else (base, before)
    paired = [dict(city=str(city), spatial_block=str(block), dense_error_m=old, final_error_m=new)
              for city, block, old, new in zip(plan["city"], plan["spatial_blocks"], before, after, strict=True)]
    passed = (quality(after) > quality(before) and np.median(after) < np.median(before)
              and all((after[plan["city"] == city] <= 1000).sum() >= (before[plan["city"] == city] <= 1000).sum()
                      for city in np.unique(plan["city"])))
    result = dict(settings=settings, passes_comparison=passed, images=len(before),
                  before=error_summary(before), after=error_summary(after),
                  rescued=int(((before > 1000) & (after <= 1000)).sum()),
                  regressed=int(((before <= 1000) & (after > 1000)).sum()),
                  changed=int(np.any(points != base, axis=1).sum()),
                  geometry_positive=int(sum(any(item[3] > 0 for item in rows) for rows in evidence)),
                  by_city={str(city): dict(before=error_summary(before[plan["city"] == city]),
                                           after=error_summary(after[plan["city"] == city]))
                           for city in np.unique(plan["city"])},
                  paired_95=paired_intervals(paired)["paired_improvement"])
    (OUTPUT / "test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savez_compressed(OUTPUT / "points.npz", ids=plan["image_ids"], base=base, points=points,
                        before=before, after=after, cities=plan["city"])
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
