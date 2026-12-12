"""Calibrate city-level district comparison with held-out spatial blocks."""

import json

import numpy as np
import torch
from PIL import Image, ImageFile, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from evaluation.benchmark_belarus_extended_words import old_evidence, recovered_baseline
from evaluation.benchmark_belarus_geometry_consensus import comparison
from evaluation.benchmark_belarus_spatial_ranking import baseline_inputs, descriptors, gallery_fields, gallery_scores
from evaluation.build_belarus_fragment_search import cached
from evaluation.patch_consensus_belarus import preexisting, tokens_path
from evaluation.train_belarus import distances
from models.belarus_dual_city import CITIES, RELEASE, SCHEMA, choose, describe
from models.belarus_fragment_search import FragmentSearch
from models.belarus_spatial_ranking import coordinates
from models.geolocator import LocalGeolocator
from utils import ROOT

OUT = ROOT / "output/belarus_dual_city"


def examples(split, gallery, extra, settings, assets, fragments):
    plan, base, extra_scores, guesses = baseline_inputs(split, extra, settings)
    base = recovered_baseline(split, plan["image_ids"], base)
    late = json.loads((ROOT / "output/belarus_dense_geometry_recheck/late_geometry_live.json").read_text())
    ids = list(plan["image_ids"])
    for row in late[split]:
        candidate = row["candidate"]
        base[ids.index(row["image_id"])] = candidate["latitude"], candidate["longitude"]
    xy, extra_xy = coordinates(gallery), coordinates(extra)
    evidence = old_evidence(split, plan, gallery)
    center = np.asarray([xy[gallery["cities"] == city].mean(axis=0) for city in CITIES])
    cities = np.asarray(CITIES)[np.linalg.norm(base[:, None] - center, axis=2).argmin(axis=1)]
    known = preexisting()
    missing = [i for i in np.flatnonzero(~plan["paused"]) if not known.get(str(ids[i]), tokens_path(str(ids[i]))).is_file()]
    encoded = {}
    if missing:
        encoder = LocalGeolocator()
        for start in range(0, len(missing), 8):
            batch, photos = missing[start:start + 8], []
            for i in batch:
                with Image.open(ROOT / plan["query_paths"][i]) as photo:
                    photos.append(ImageOps.exif_transpose(photo).convert("RGB"))
            encoded.update(zip(batch, encoder.patch_features(photos), strict=True))
    records = {}
    for offset, dino, salad in gallery_scores(split, plan, gallery, extra, assets):
        for j in range(len(dino)):
            i = offset + j
            if not plan["paused"][i]:
                key = str(ids[i])
                tokens = encoded[i] if i in encoded else cached(known.get(key, tokens_path(key)))
                sources = ((gallery, xy, dino[j]), (gallery, xy, salad[j]), (extra, extra_xy, extra_scores[i]),
                           (fragments.gallery, fragments.points, fragments.scores(tokens)))
                records[i] = describe(sources, cities[i], *evidence[i])
        if (offset // 40) % 4 == 0:
            print(f"{split}: {offset + len(dino)}/{len(base)}", flush=True)
    return plan, base, cities, records


def fit(records, indices, truth, c):
    x = np.stack([records[i][0] for i in indices])
    scale = np.maximum(x.std(axis=0), .025)
    labels = truth[indices] == "Minsk"
    estimator = LogisticRegression(C=c, class_weight="balanced").fit(x / scale, labels)
    return estimator.coef_[0], scale, estimator.intercept_[0]


def apply(base, cities, records, model, margin, indices=None):
    points = base.copy()
    for i in records if indices is None else indices:
        change = choose(records[i], cities[i], *model, margin)
        if change is not None:
            points[i] = change[1]
    return points


def calibrate(plan, base, cities, records):
    indices = np.asarray(list(records))
    city = plan["city"]
    blocks = np.char.add(city[indices].astype(str), plan["spatial_blocks"][indices].astype(str))
    sequences = plan["sequence_ids"]
    before = distances(plan["truth"], base)
    best = None
    setting = None
    selected = base
    fallback = None
    for c in (.025, .09, .3, 1.):
        folds = []
        for train, val in GroupKFold(min(5, len(np.unique(blocks)))).split(indices, groups=blocks):
            hold = indices[val]
            seen = np.isin(sequences[indices[train]], sequences[hold])
            folds.append((hold, fit(records, indices[train][~seen], city, c)))
        for margin in (.05, .25, .6, 1., 1.4, 1.8, 2.4, 3.2):
            estimate = base.copy()
            for hold, model in folds:
                estimate[hold] = apply(base, cities, records, model, margin, hold)[hold]
            errors = distances(plan["truth"], estimate)
            change = int(np.any(base != estimate, axis=1).sum())
            key = (-int((errors > 200000).sum()), int((errors <= 1000).sum()), -np.median(errors), -change)
            if change and (fallback is None or key > fallback[0]):
                fallback = key, (c, margin), estimate
            if ((errors > 200000).sum() >= (before > 200000).sum() or (errors <= 1000).sum() < (before <= 1000).sum()
                    or np.median(errors) > np.median(before) or (best is not None and key <= best)):
                continue
            best, setting, selected = key, (c, margin), estimate
    if setting is None and fallback is not None:
        _, setting, selected = fallback
    model = fit(records, indices, city, setting[0]) if setting else None
    return setting, model, selected


def summary(plan, base, revised):
    result = comparison(plan, base, revised)
    before, after = (distances(plan["truth"], xy) for xy in (base, revised))
    result["over_200km"] = [int((errors > 200000).sum()) for errors in (before, after)]
    for city, values in result["by_city"].items():
        mask = plan["city"] == city
        values["over_200km"] = [int((errors[mask] > 200000).sum()) for errors in (before, after)]
    return result


def main():
    OUT.mkdir(exist_ok=True)
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    torch.set_num_threads(4)
    gallery, extra, settings = gallery_fields()
    assets = descriptors(gallery)
    fragments = FragmentSearch()
    splits = [examples(split, gallery, extra, settings, assets, fragments) for split in ("val", "test")]
    plan = {key: np.concatenate([split[0][key] for split in splits])
            for key in ("city", "spatial_blocks", "sequence_ids", "truth")}
    base = np.concatenate([split[1] for split in splits])
    cities = np.concatenate([split[2] for split in splits])
    cutoff = len(splits[0][1])
    records = splits[0][3] | {i + cutoff: item for i, item in splits[1][3].items()}
    setting, model, estimate = calibrate(plan, base, cities, records)
    validation = summary(plan, base, estimate)
    print(f"Frozen {setting}; development over 200 km: {validation['over_200km']}", flush=True)
    if model is not None:
        RELEASE.parent.mkdir(exist_ok=True)
        np.savez_compressed(RELEASE, schema=SCHEMA, weights=model[0], scale=model[1], intercept=model[2], margin=setting[1])
    (OUT / "archived.json").write_text(json.dumps(dict(development=validation, settings=setting, schema=SCHEMA), indent=2),
                                       encoding="utf-8")
    print(f"Development: 1 km: {validation['rescued']} rescued / {validation['lost']} lost", flush=True)


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
