import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import cv2
import numpy as np
from PIL import Image, ImageFile, ImageOps
from threadpoolctl import threadpool_limits

from evaluation.belarus import error_summary
from evaluation.benchmark_belarus_salad import REPORT, load, locate, write_json
from evaluation.train_belarus import distances
from evaluation.train_belarus_pair_ranker import retrieval_assets
from evaluation.train_street_gaps import publish
from models.belarus_geometry import geometric_evidence, local_features, reference_features
from models.belarus_reranker import file_digest
from models.belarus_salad import WORK
from models.finetuned_retrieval import verified_position
from utils import ROOT


def verify_candidates():
    cv2.setNumThreads(1)
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    index = retrieval_assets()[0]
    val = json.loads((REPORT / "validation.json").read_text(encoding="utf-8"))
    version = val["chosen"]["configuration"]["candidate"][0]
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=6) as pool:
        for split in ("val", "test"):
            plan, proposals = load(split)
            candidates = proposals["shortlist"][version]
            folder = WORK / f"geometry_{split}"
            folder.mkdir(exist_ok=True)

            def match(i):
                ids = index["image_ids"][candidates[i]]
                path = folder / f"{plan['image_ids'][i]}.npz"
                if plan["paused"][i]:
                    return np.zeros(len(ids), dtype=np.float32)
                if path.is_file():
                    with np.load(path, allow_pickle=False) as cached:
                        if np.array_equal(cached["ids"], ids):
                            return cached["support"]
                with Image.open(ROOT / plan["query_paths"][i]) as image:
                    query = local_features(ImageOps.exif_transpose(image))
                support = [geometric_evidence(query, reference_features(id_, ROOT / index["paths"][row]),
                                              include_weak=False, use_blas=True)[0]
                           for row, id_ in zip(candidates[i], ids, strict=True)]
                temporary = path.with_suffix(".tmp.npz")
                np.savez_compressed(temporary, ids=ids, support=support)
                publish(temporary, path)
                return support

            evidence = []
            for i, support in enumerate(pool.map(match, range(len(candidates))), 1):
                evidence.append(support)
                if i % 80 == 0 or i == len(candidates):
                    print(f"{split}: SALAD geometry {i}/{len(candidates)}", flush=True)
            target = WORK / f"verified_{split}.npz"
            tmp = target.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, rows=candidates, support=evidence,
                                signature=file_digest(WORK / f"published_{split}.npz"), version=version)
            publish(tmp, target)


def geometry_inputs(split, version):
    with np.load(WORK / f"verified_{split}.npz", allow_pickle=False) as source:
        if source["signature"].item() != file_digest(WORK / f"published_{split}.npz") or source["version"].item() != version:
            raise ValueError("Geometry uses a different SALAD shortlist")
        return source["rows"], source["support"]


def apply_geometry(index, plan, points, cities, evidence, config):
    if config is None:
        return points, cities, np.zeros(len(points), dtype=bool)
    rows, support = evidence
    points, cities = points.copy(), cities.copy()
    confirmed = np.zeros(len(points), dtype=bool)
    valid = ~plan["paused"] & (support.max(axis=1) >= config["threshold"])
    for i in np.flatnonzero(valid):
        result = verified_position(index, rows[i], support[i], config["threshold"], config["margin"])
        if result is None:
            continue
        city, point, _ = result
        if city != cities[i] and support[i].max() < config["cross"]:
            continue
        points[i], cities[i], confirmed[i] = point, city, True
    return points, cities, confirmed


def fit_geometry():
    validation = json.loads((REPORT / "validation.json").read_text(encoding="utf-8"))
    setting = validation["chosen"]["configuration"]
    index = retrieval_assets()[0]
    plan, signals = load("val")
    coords, cities, _ = locate(plan, signals, setting)
    evidence = geometry_inputs("val", setting["candidate"][0])
    old = distances(plan["truth"], coords)
    best = ((int((old <= 1000).sum()), -np.median(old), 0), None, old, 0)
    for threshold, margin, cross in product((13, 16, 20), (3, 5), (18, 24)):
        config = dict(threshold=threshold, margin=margin, cross=cross)
        points, _, accepted = apply_geometry(index, plan, coords, cities, evidence, config)
        error = distances(plan["truth"], points)
        key = int((error <= 1000).sum()), -np.median(error), -int(accepted.sum())
        if key > best[0]:
            best = key, config, error, int(accepted.sum())
    write_json("geometry_validation", dict(selected=best[1], changed=best[3], before=error_summary(old), after=error_summary(best[2]),
                                           signature=file_digest(WORK / "verified_val.npz"),
                                           config=file_digest(REPORT / "validation.json")))
