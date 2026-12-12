"""Calibrate full-gallery fragment retrieval and check spatial recall."""

import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import cv2
import numpy as np
import torch
from PIL import Image, ImageFile, ImageOps
from threadpoolctl import threadpool_limits

from evaluation.benchmark_belarus_extended_words import old_evidence, recovered_baseline
from evaluation.benchmark_belarus_geometry_consensus import comparison
from evaluation.benchmark_belarus_spatial_ranking import baseline_inputs, descriptors, gallery_fields, gallery_scores
from evaluation.build_belarus_fragment_search import cached
from evaluation.patch_consensus_belarus import preexisting, tokens_path
from evaluation.train_belarus import distances
from models.belarus_alternative_areas import AlternativeAreas
from models.belarus_fragment_search import FragmentSearch, offer_area, relocate
from models.belarus_geometry import local_features
from models.belarus_spatial_ranking import coordinates
from models.geolocator import LocalGeolocator
from utils import ROOT

OUT = ROOT / "output/belarus_fragment_search"


def nearest(truth, base, visual):
    options = np.vstack((base, *visual))
    return float(distances(np.broadcast_to(truth, options.shape), options).min())


def examples(split, search, gallery, extra, coverage, assets):
    plan, base, extra_scores, guesses = baseline_inputs(split, extra, coverage)
    base = recovered_baseline(split, plan["image_ids"], base)
    late = json.loads((ROOT / "output/belarus_dense_geometry_recheck/late_geometry_live.json").read_text())
    ids = list(plan["image_ids"])
    for row in late[split]:
        candidate = row["candidate"]
        base[ids.index(row["image_id"])] = candidate["latitude"], candidate["longitude"]
    known, xy, xxy = preexisting(), coordinates(gallery), coordinates(extra)
    missing = [i for i in np.flatnonzero(~plan["paused"]) if not known.get(str(ids[i]), tokens_path(str(ids[i]))).is_file()]
    newly_encoded = {}
    if missing:
        encoder = LocalGeolocator()
        for start in range(0, len(missing), 8):
            batch, photos = missing[start:start + 8], []
            for i in batch:
                with Image.open(ROOT / plan["query_paths"][i]) as photo:
                    photos.append(ImageOps.exif_transpose(photo).convert("RGB"))
            newly_encoded.update(zip(batch, encoder.patch_features(photos), strict=True))
    pool, existing, shortlist = [[] for _ in base], [()] * len(base), [None] * len(base)
    model = AlternativeAreas()
    for offset, dino, salad in gallery_scores(split, plan, gallery, extra, assets):
        for j in range(len(dino)):
            i = offset + j
            if plan["paused"][i]:
                continue
            key = str(ids[i])
            tokens = newly_encoded[i] if i in newly_encoded else cached(known.get(key, tokens_path(key)))
            scores = search.scores(tokens)
            pool[i] = search.neighborhoods(scores, guesses[i], base[i])
            shortlist[i] = search.candidates(scores, guesses[i], pool[i])
            existing[i] = model.propose(base[i], guesses[i], gallery, xy, dino[j], salad[j], extra, xxy, extra_scores[i])
        if (offset // 40) % 4 == 0:
            print(f"{split}: {offset + len(dino)}/{len(base)}", flush=True)
    previous = old_evidence(split, plan, gallery)

    def measure(i):
        rows = shortlist[i]
        if rows is None or not len(rows):
            return None
        with Image.open(ROOT / plan["query_paths"][i]) as photo:
            query = local_features(ImageOps.exif_transpose(photo))
        return rows, search.evidence(rows, query), *previous[i]

    with ThreadPoolExecutor(max_workers=6) as executor:
        readings = list(executor.map(measure, range(len(base))))
    return plan, base, existing, pool, readings


def confirmed(search, base, readings, gate):
    if gate is None:
        return base
    points = base.copy()
    threshold, margin, cap = gate
    for i, row in enumerate(readings):
        if row is not None:
            result = search.confirm(*row, threshold, margin, anchor=base[i], cap=cap)
            if result is not None:
                points[i] = result[1]
    return points


def geometry_policy(search, plan, base, readings):
    before = distances(plan["truth"], base)
    groups = [plan["city"] == city for city in np.unique(plan["city"])]
    best = None
    selection = None
    for gate in product((14., 18., 23., 30.), (4., 7., 11.), (3500., 8000., 16000.)):
        revised = confirmed(search, base, readings, gate)
        after = distances(plan["truth"], revised)
        key = int((after <= 1000).sum()), -np.median(after), -int(np.any(base != revised, axis=1).sum())
        if (key[0] > (before <= 1000).sum() and np.median(after) <= np.median(before) and (best is None or key > best)
                and all((after[g] <= 1000).sum() >= (before[g] <= 1000).sum() for g in groups)):
            selection, best = gate, key
    return selection


def point_policy(plan, base, pool):
    before = distances(plan["truth"], base)
    groups = [plan["city"] == city for city in np.unique(plan["city"])]
    best = None
    selection = None
    fallback = None
    for settings in product((.15, .4, .75, 1.3), (.15, .35, .65), (2000., 4500., 8500.), (.5, 1.)):
        revised = np.asarray([relocate(p, areas, settings) for p, areas in zip(base, pool, strict=True)])
        errors = distances(plan["truth"], revised)
        changed = int(np.any(base != revised, axis=1).sum())
        key = (int((errors <= 1000).sum()), -np.median(errors), -changed)
        if changed and (fallback is None or key > fallback[0]):
            fallback = key, settings
        if ((errors <= 1000).sum() <= (before <= 1000).sum() or np.median(errors) > np.median(before)
                or any((errors[g] <= 1000).sum() < (before[g] <= 1000).sum() for g in groups)):
            continue
        if best is None or key > best:
            selection, best = settings, key
    return selection if selection is not None else (fallback[1] if fallback is not None else None)


def areas_policy(plan, base, existing, pool):
    truth = plan["truth"]
    before = np.asarray([nearest(tr, point, alternatives) for tr, point, alternatives in zip(truth, base, existing, strict=True)])
    groups = [plan["city"] == city for city in np.unique(plan["city"])]
    best = None
    selection = None
    fallback = None
    for gate in product((0., .2, .5, 1.), (4500., 9000., 16000.)):
        revised = [offer_area(p, alt, areas, *gate) for p, alt, areas in zip(base, existing, pool, strict=True)]
        after = np.asarray([nearest(tr, p, alt) for tr, p, alt in zip(truth, base, revised, strict=True)])
        key = (int((after <= 1000).sum()), -np.median(after))
        if any(a != b for a, b in zip(revised, existing, strict=True)) and (fallback is None or key > fallback[0]):
            fallback = key, gate
        if (key[0] > (before <= 1000).sum() and (best is None or key > best)
                and all((after[g] <= 1000).sum() >= (before[g] <= 1000).sum() for g in groups)):
            selection, best = gate, key
    return selection if selection is not None else (fallback[1] if fallback is not None else None)


def main():
    OUT.mkdir(exist_ok=True)
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    index = FragmentSearch()
    gallery, extra, coverage = gallery_fields()
    assets = descriptors(gallery)
    point = alternative = geometry = None
    report = {}
    for split in ("val", "test"):
        plan, base, visual, pool, readings = examples(split, index, gallery, extra, coverage, assets)
        if split == "val":
            point = point_policy(plan, base, pool)
            alternative = areas_policy(plan, base, visual, pool)
            geometry = geometry_policy(index, plan, base, readings)
            print(f"Frozen first point: {point}; alternative: {alternative}; geometry: {geometry}", flush=True)
        revision = np.asarray([relocate(p, areas, point) for p, areas in zip(base, pool, strict=True)]) if point else base
        rows = []
        for city, truth, p, alt, areas in zip(plan["city"], plan["truth"], base, visual, pool, strict=True):
            candidate = offer_area(p, alt, areas, *alternative) if alternative else alt
            rows.append(dict(city=str(city), before=nearest(truth, p, alt), after=nearest(truth, p, candidate),
                             fragment_only=nearest(truth, p, [a[0] for a in areas[:2]]),
                             combined_oracle=nearest(truth, p, (*alt, *(a[0] for a in areas[:2])))))
        report[split] = dict(main=comparison(plan, base, revision),
                             verified=comparison(plan, base, confirmed(index, base, readings, geometry)), candidates=rows)
        print(f"{split}: areas {sum(r['before'] <= 1000 for r in rows)} -> {sum(r['after'] <= 1000 for r in rows)}; "
              f"including all areas {sum(r['combined_oracle'] <= 1000 for r in rows)}", flush=True)
        measured = report[split]["main"]
        geometric = report[split]["verified"]
        print(f"{split}: first point {measured['rescued']} rescued / {measured['lost']} lost; "
              f"geometry {geometric['rescued']} rescued / {geometric['lost']} lost", flush=True)
    report.update(point=point, alternative=alternative, geometry=geometry)
    (OUT / "archived.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
