"""Fit consensus on separate drives and compare one, two, and three photos."""
import json
from collections import Counter, defaultdict
from itertools import product

import cv2
import numpy as np
import torch
from PIL import Image, ImageFile, ImageOps
from threadpoolctl import threadpool_limits

from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
from evaluation.belarus import error_summary
from evaluation.benchmark_fresh_belarus import paired_intervals
from evaluation.city_coverage import CITIES, read_rows
from evaluation.collect_belarus_sequences import MANIFEST, TARGET, gallery_fields
from evaluation.train_belarus import distances
from models.belarus_sequence_search import SequenceConsensus, combine_locations
from models.belarus_v2 import normalized_mean
from models.fused_belarus_geolocator import FusedBelarusGeolocator
from utils import Location, ROOT

OUTPUT = ROOT / "output/belarus_sequence_search"


def load_drives():
    images, reserved = gallery_fields()
    rows = read_rows(MANIFEST)
    if images.intersection(r["image_id"] for r in rows) or reserved.intersection(r["sequence_id"] for r in rows):
        raise ValueError("A control sequence overlaps the reference gallery")
    if len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("A control photo appears more than once")
    groups = defaultdict(list)
    for row in rows:
        groups[row["sequence_id"]].append(row)
    sets = defaultdict(list)
    for group in groups.values():
        group.sort(key=lambda r: int(r["position"]))
        if [r["position"] for r in group] != ["0", "1", "2"] or len(
            {(r["split"], r["city"]) for r in group}
        ) != 1:
            raise ValueError("A test drive has missing photos or belongs to more than one group")
        sets[group[0]["split"]].append(group)
    for split, expected in TARGET.items():
        if Counter(group[0]["city"] for group in sets[split]) != Counter({city: expected for city in CITIES}):
            raise ValueError(f"{split} does not match the fixed test composition")
    return sets


def predictions(model, drives, split):
    flat = [row for group in drives for row in group]
    archive = OUTPUT / f"{split}_single.json"
    records = json.loads(archive.read_text(encoding="utf-8")) if archive.is_file() else {}
    pending = [row for row in flat if row["image_id"] not in records]
    for start in range(0, len(pending), 6):
        batch = pending[start:start + 6]
        photos = []
        for row in batch:
            with Image.open(ROOT / row["path"]) as raw:
                photos.append(ImageOps.exif_transpose(raw).convert("RGB"))
        patches = model.patch_features(photos)
        for row, photo, patch in zip(batch, photos, patches, strict=True):
            answer = model.locate_encoded(photo, aggregate_vlad(patch, model.centers), normalized_mean(patch))
            records[row["image_id"]] = dict(city=str(answer.city), latitude=answer.latitude, longitude=answer.longitude,
                                             alternative_areas=answer.alternative_areas,
                                             geometrically_verified=answer.geometrically_verified)
        temp = archive.with_suffix(".tmp")
        temp.write_text(json.dumps(records), encoding="utf-8")
        temp.replace(archive)
        if start % 18 == 0 or start + len(batch) == len(pending):
            print(f"{split}: {start + len(batch)}/{len(pending)} newly analysed frames", flush=True)
    return [tuple(Location(country="Belarus", **{
        **records[row["image_id"]],
        "alternative_areas": tuple(map(tuple, records[row["image_id"]]["alternative_areas"])),
    }) for row in group) for group in drives]


def positions(results):
    return np.array([(loc.latitude, loc.longitude) for loc in results])


def known(drives):
    return np.array([[float(g[0][key]) for key in ("latitude", "longitude")] for g in drives])


def score(errors):
    return int(np.sum(errors <= 1000)), -float(np.median(errors)), -float(np.quantile(errors, .9))


def fit(drives, predictions, frame_count):
    truth = known(drives)
    first = [stack[0] for stack in predictions]
    baseline = distances(truth, positions(first))
    best, choice = score(baseline), None
    hypotheses = [SequenceConsensus(stack[:frame_count]) for stack in predictions]
    for radius, alternative_weight in product((400, 800, 1400, 2400), (.0, .45, .68)):
        evidence = [item.clusters(radius, alternative_weight) for item in hypotheses]
        for margin, cap, cross_city_penalty, blend in product((.15, .55, .9), (2000, 6000, 18000), (.2, .8), (.5, 1.)):
            gate = dict(margin=margin, cap=cap, cross_city_penalty=cross_city_penalty, blend=blend)
            outcomes = [item.select(votes, **gate) for item, votes in zip(hypotheses, evidence, strict=True)]
            current = distances(truth, positions(outcomes))
            quality = score(current)
            if quality > best and np.median(current) <= np.median(baseline):
                best, choice = quality, dict(radius=radius, alternative_weight=alternative_weight, **gate)
    return choice, best


def report(drives, predictions, choice):
    truth = known(drives)
    first = [stack[0] for stack in predictions]
    expected_city = np.array([group[0]["city"] for group in drives])
    summary, predictions_log = {}, []
    for count in (1, 2, 3):
        locations = first if count == 1 else [combine_locations(stack[:count], choice) for stack in predictions]
        current = distances(truth, positions(locations))
        summary[str(count)] = dict(**error_summary(current),
                                   city_correct=sum(result.city == city for result, city in
                                                    zip(locations, expected_city, strict=True)),
                                   by_city={str(city): error_summary(current[expected_city == city])
                                            for city in np.unique(expected_city)})
        if count == 1:
            old = current
        else:
            paired = [dict(city=g[0]["city"], spatial_block=g[0]["spatial_block"], dense_error_m=a, final_error_m=b)
                      for g, a, b in zip(drives, old, current, strict=True)]
            summary[str(count)]["gain_95"] = paired_intervals(paired)["paired_improvement"]
        predictions_log.append(dict(count=count, errors=current.tolist(), points=positions(locations).tolist(),
                                    cities=[str(outcome.city) for outcome in locations]))
    return summary, predictions_log


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    OUTPUT.mkdir(exist_ok=True)
    drives = load_drives()
    local = FusedBelarusGeolocator()
    validation = predictions(local, drives["val"], "val")
    settings = {}
    for count in (2, 3):
        chosen, metric = fit(drives["val"], validation, count)
        settings[str(count)] = chosen
        print(f"Frozen validation policy for {count} frames: {chosen}, {metric}", flush=True)
    control = predictions(local, drives["test"], "test")
    test, outcomes = report(drives["test"], control, settings)
    val, _ = report(drives["val"], validation, settings)
    passed = {str(n): bool(settings[str(n)] and test[str(n)]["within"]["1000"] > test["1"]["within"]["1000"]
                           and test[str(n)]["median_m"] < test["1"]["median_m"]
                           and test[str(n)]["city_correct"] >= test["1"]["city_correct"]
                           and all(test[str(n)]["by_city"][city]["within"]["1000"]
                                   >= test["1"]["by_city"][city]["within"]["1000"] for city in CITIES))
              for n in (2, 3)}
    data = dict(settings=settings, passes_comparison=passed, validation=val, test=test,
                test_anchor_ids=[g[0]["image_id"] for g in drives["test"]])
    (OUTPUT / "test.json").write_text(json.dumps(dict(**data, predictions=outcomes), indent=2), encoding="utf-8")
    print(json.dumps(data, indent=2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
