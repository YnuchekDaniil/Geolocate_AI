"""Verify exact local matches found by indexing previously omitted reference photographs."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import cv2
import numpy as np
import torch
from PIL import Image, ImageFile, ImageOps
from threadpoolctl import threadpool_limits

from evaluation.benchmark_belarus_geometry_cap import OUTPUT as PREVIOUS_CAP
from evaluation.benchmark_belarus_geometry_consensus import comparison
from evaluation.benchmark_belarus_district_pairwise import NEW as PAIRWISE_HOLDOUT
from evaluation.benchmark_belarus_districts import MANIFEST as DISTRICT_HOLDOUT
from evaluation.benchmark_belarus_spatial_ranking import baseline_inputs, gallery_fields, quality
from evaluation.benchmark_repeat_drives import extra
from evaluation.benchmark_street_gaps import geometry_path
from evaluation.city_coverage import read_rows
from evaluation.collect_belarus_final_holdout import MANIFEST as PRIOR_HOLDOUT
from evaluation.train_belarus import distances
from evaluation.train_belarus_reranker import records
from models.belarus_geometry import local_features
from models.belarus_geometry_recheck import dense_match, rejects_earlier_match
from models.belarus_reranker import file_digest
from models.belarus_words_geometry import INDEX, ExtendedWordGeometry
from utils import DATASET, ROOT

OUT = ROOT / "output/belarus_extended_words"
FRESH = DATASET / "belarus_geometry_holdout_v1" / "manifest.csv"


def save(name, value):
    dest = OUT / name
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temp.replace(dest)


def old_evidence(split, plan, index):
    look = {r["image_id"]: (r, q) for r, q in records(split)}
    same = [look[x] for x in plan["image_ids"]]
    original = extra(split, same)
    coordinates = np.column_stack((index["latitudes"], index["longitudes"]))
    result = []
    for i, (row, _) in enumerate(same):
        with np.load(geometry_path(split, row["image_id"]), allow_pickle=False) as latest:
            rows, score = original[i]
            picks = np.r_[rows, latest["rows"]]
            result.append((coordinates[picks], np.r_[score, latest["support"]]))
    return result


def collect(split, plan, places, matcher):
    dest = OUT / f"{split}_scores.json"
    signature = file_digest(INDEX)
    ids = list(plan["image_ids"])
    archived = json.loads(dest.read_text(encoding="utf-8")) if dest.is_file() else {}
    found = archived.get("pairs", {}) if archived.get("ids") == ids and archived.get("index") == signature else {}

    def one(i):
        if plan["paused"][i]:
            return [], []
        with Image.open(ROOT / plan["query_paths"][i]) as opened:
            query = local_features(ImageOps.exif_transpose(opened))
        shortlist = matcher.shortlist(query[1], places[i])
        evidence = matcher.measure(query, shortlist, use_blas=True)
        return shortlist.tolist(), evidence.tolist()

    pending = [i for i in range(len(ids)) if ids[i] not in found]
    with threadpool_limits(1), ThreadPoolExecutor(max_workers=6) as pool:
        for i, pair in zip(pending, pool.map(one, pending), strict=True):
            found[ids[i]] = pair
            if len(found) % 40 == 0:
                save(dest.name, dict(ids=ids, index=signature, pairs=found))
                print(f"{split}: {len(found)}/{len(ids)} verified shortlists", flush=True)
    save(dest.name, dict(ids=ids, index=signature, pairs=found))
    return [tuple(np.asarray(x, dtype=dtype) for x, dtype in zip(found[k], (int, float), strict=True)) for k in ids]


def apply(matcher, base, scores, records, settings):
    points = base.copy()
    if settings:
        for i, ((rows, strength), (prior, support)) in enumerate(zip(scores, records, strict=True)):
            result = matcher.choose(base[i], rows, strength, prior, support, settings)
            if result is not None:
                points[i] = result[1]
    return points


def recovered_baseline(split, ids, base):
    source = json.loads((PREVIOUS_CAP / "test.json").read_text(encoding="utf-8"))
    live = json.loads((PREVIOUS_CAP / "recovered_live_cases.json").read_text(encoding="utf-8"))
    expected = {r["image_id"] for r in live if r["split"] == split}
    changes = {r["image_id"] for r in source[split]["cases"] if r["image_id"] in expected}
    if not changes:
        return base
    from evaluation.benchmark_street_gaps import geometry, load_inputs

    cached = load_inputs(split)
    if list(ids) != [r["image_id"] for r, _ in cached["rows"]]:
        raise ValueError("The previous geometry correction uses a different test")
    adjusted = base.copy()
    for i, estimate in enumerate(geometry(cached, split, True)):
        if ids[i] in changes:
            adjusted[i] = estimate[1]
    return adjusted


def measures(split, gallery, extension, config, matcher):
    plan, base, _, places = baseline_inputs(split, extension, config)
    base = recovered_baseline(split, plan["image_ids"], base)
    scores = collect(split, plan, places, matcher)
    rivals = old_evidence(split, plan, gallery)
    return plan, base, scores, rivals


def fit(matcher, plan, base, scores, rivals):
    baseline = distances(plan["truth"], base)
    positions = [plan["city"] == city for city in np.unique(plan["city"])]
    best, choice = (quality(baseline), 0), None
    for gate in product((16., 20., 25., 34.), (4., 7., 11.), (3500., 8000., 18000.)):
        updated = apply(matcher, base, scores, rivals, gate)
        error = distances(plan["truth"], updated)
        value = quality(error), -int(np.any(base != updated, axis=1).sum())
        if (value > best and np.median(error) <= np.median(baseline)
                and all((error[m] <= 1000).sum() >= (baseline[m] <= 1000).sum() for m in positions)):
            best, choice = value, gate
    return choice


def report(matcher, plan, base, scores, rivals, settings):
    candidate = apply(matcher, base, scores, rivals, settings)
    results = comparison(plan, base, candidate)
    results["predictions"] = [dict(image_id=str(key), city=str(city), before_m=float(a), after_m=float(b))
                              for key, city, a, b in zip(plan["image_ids"], plan["city"],
                                                        distances(plan["truth"], base),
                                                        distances(plan["truth"], candidate), strict=True)
                              if a != b]
    return results


class TracedWords(ExtendedWordGeometry):
    def find(self, *args, **kwargs):
        self.last = super().find(*args, **kwargs)
        return self.last


class TracedDense:
    def __init__(self, settings):
        self.settings = settings
        self.last = None

    def __call__(self, *args):
        self.last = dense_match(*args, self.settings)
        return self.last


class TracedLate:
    last = False

    def __call__(self, *args):
        self.last = rejects_earlier_match(*args)
        return self.last


def qualified(settings, report):
    return bool(settings and report["rescued"] > report["lost"]
                and report["after"]["median_m"] <= report["before"]["median_m"]
                and all(group["after"]["within"]["1000"] >= group["before"]["within"]["1000"]
                        for group in report["by_city"].values()))


@torch.inference_mode()
def fresh():
    from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
    from models.belarus_v2 import normalized_mean
    from models.fused_belarus_geolocator import FusedBelarusGeolocator

    fixture = json.loads((OUT / "test.json").read_text(encoding="utf-8"))
    settings = fixture["settings"] if qualified(fixture["settings"], fixture["test"]) else None
    if fixture["index"] != file_digest(INDEX):
        raise ValueError("The fixed policy belongs to a different index")
    engine = FusedBelarusGeolocator()
    matcher = TracedWords(settings=settings) if settings else None
    dense_path = ROOT / "output/belarus_dense_geometry_recheck/test.json"
    dense_report = json.loads(dense_path.read_text(encoding="utf-8"))
    dense_gate = dense_report["settings"] if qualified(dense_report["settings"], dense_report["test"]) else None
    verifier = TracedDense(dense_gate) if dense_gate else None
    late_path = ROOT / "output/belarus_dense_geometry_recheck/late_geometry_live.json"
    late_report = json.loads(late_path.read_text(encoding="utf-8"))
    conflicts = [r for phase in ("val", "test") for r in late_report[phase]]
    late_gate = bool(conflicts and all(r["candidate"]["error_m"] <= r["previous"]["error_m"] for r in conflicts))
    late = TracedLate() if late_gate else None
    print(f"Fresh frozen policy: dense={dense_gate}, extended_words={settings}, late_conflict={late_gate}", flush=True)
    rows = read_rows(FRESH)
    if len(rows) != 80 or len({r["sequence_id"] for r in rows}) != 80 or len({r["image_id"] for r in rows}) != 80:
        raise ValueError("Expected 80 independent capture series")
    heldout_sources = (PRIOR_HOLDOUT, DISTRICT_HOLDOUT, PAIRWISE_HOLDOUT)
    for key in ("image_id", "sequence_id"):
        reserved = {r[key] for path in heldout_sources for r in read_rows(path)}
        reserved.update(engine.gallery[key + "s"])
        reserved.update(engine.coverage_25.index[key + "s"])
        if reserved.intersection(row[key] for row in rows):
            raise ValueError(f"{key} overlap in the new holdout")
    for split in ("val", "test"):
        from evaluation.patch_consensus_belarus import saved

        old = saved(split)
        for key in ("image_id", "sequence_id"):
            if set(old[key + "s"]).intersection(row[key] for row in rows):
                raise ValueError(f"{key} overlap with {split}")
    prior, current, predictions = [], [], []
    for start in range(0, len(rows), 6):
        batch, images = rows[start:start + 6], []
        for row in batch:
            with Image.open(ROOT / row["path"]) as photo:
                images.append(ImageOps.exif_transpose(photo).convert("RGB"))
        for row, image, patches in zip(batch, images, engine.patch_features(images), strict=True):
            vlad = aggregate_vlad(patches, engine.centers)
            mean = normalized_mean(patches)
            engine.extended_words = matcher
            engine.dense_recheck = verifier
            engine.late_geometry_check = late
            if matcher:
                matcher.last = None
            if verifier:
                verifier.last = None
            if late:
                late.last = False
            candidate = engine.locate_encoded(image, vlad, mean)
            used = ("dense" if verifier and verifier.last is not None else
                    "words" if matcher and matcher.last is not None else
                    "late_conflict" if late and late.last else None)
            if used:
                engine.extended_words = None
                engine.dense_recheck = None
                engine.late_geometry_check = None
                base = engine.locate_encoded(image, vlad, mean)
            else:
                base = candidate
            prior.append((base.latitude, base.longitude))
            current.append((candidate.latitude, candidate.longitude))
            predictions.append(dict(image_id=row["image_id"], city=row["city"], before=prior[-1],
                                    after=current[-1], trigger=used, geometrically_verified=candidate.geometrically_verified))
        print(f"Fresh: {len(predictions)}/{len(rows)}", flush=True)
    plan = dict(city=np.asarray([r["city"] for r in rows]), spatial_blocks=[r["spatial_block"] for r in rows],
                truth=np.asarray([(float(r["latitude"]), float(r["longitude"])) for r in rows]))
    result = comparison(plan, np.asarray(prior), np.asarray(current))
    result.update(photos=len(rows), settings=dict(dense=dense_gate, extended_words=settings, late_conflict=late_gate),
                  predictions=predictions)
    save("fresh_revision.json" if late_gate else "fresh.json", result)
    print(f"Fresh: {result['rescued']} recovered; {result['lost']} lost; "
          f"median {result['before']['median_m']:.0f} to {result['after']['median_m']:.0f} m", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Independent verification of the frozen policy")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    OUT.mkdir(exist_ok=True)
    if args.fresh:
        fresh()
        return
    matcher = ExtendedWordGeometry()
    gallery, extension, coverage = gallery_fields()
    validation = measures("val", gallery, extension, coverage, matcher)
    settings = fit(matcher, *validation)
    print(f"Frozen validation policy: {settings}", flush=True)
    valid = report(matcher, *validation, settings)
    test = report(matcher, *measures("test", gallery, extension, coverage, matcher), settings)
    save("test.json", dict(settings=settings, validation=valid, test=test, index=file_digest(INDEX)))
    print(f"Frozen: {test['rescued']} recovered; {test['lost']} lost; median {test['after']['median_m']:.0f} m",
          flush=True)


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
