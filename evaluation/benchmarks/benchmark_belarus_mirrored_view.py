"""Test whether mirror agreement improves single-photo street retrieval."""
import json
from itertools import product

import numpy as np
import torch
from PIL import Image, ImageFile, ImageOps
from threadpoolctl import threadpool_limits

from evaluation import encode_belarus_salad as salad
from evaluation.benchmark_belarus_spatial_ranking import baseline_inputs, gallery_fields, quality
from evaluation.benchmark_belarus_street_specificity import choose, metrics, unit
from evaluation.benchmark_expanded_salad import features
from evaluation.city_coverage import read_rows
from evaluation.collect_belarus_final_holdout import MANIFEST
from evaluation.train_belarus import distances
from models.belarus_salad import image_tensor
from models.belarus_spatial_ranking import coordinates
from models.belarus_street_specificity import estimate
from utils import ROOT

OUTPUT = ROOT / "output/belarus_mirror"


def descriptors(name, ids, paths, active, mirror, engine, signature):
    chosen = np.flatnonzero(active)
    if not len(chosen):
        raise ValueError(f"No active {name} queries")
    cache = OUTPUT / f"{name}_{'mirror' if mirror else 'original'}.npz"
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as archive:
            if archive["signature"].item() == signature and np.array_equal(archive["ids"], ids[chosen]):
                return archive["vectors"]
    values = []
    for start in range(0, len(chosen), salad.BATCH):
        batch = []
        for i in chosen[start:start + salad.BATCH]:
            with Image.open(ROOT / paths[i]) as photo:
                scene = ImageOps.exif_transpose(photo)
                batch.append(image_tensor(ImageOps.mirror(scene) if mirror else scene))
        values.append(engine(np.stack(batch)))
    vectors = unit(np.concatenate(values))
    np.savez_compressed(cache, ids=ids[chosen], vectors=vectors, signature=signature)
    return vectors


def proposals(index, reference, original, mirror, base, places, active, policies):
    voters = {p: (base.copy(), np.zeros(len(base)), np.zeros(len(base), dtype=int), np.zeros(len(base)))
              for p in policies}
    xy = coordinates(index)
    selected = np.flatnonzero(active)
    for start in range(0, len(selected), 32):
        batch = slice(start, start + 32)
        normal, flipped = (view[batch] @ reference.T for view in (original, mirror))
        for i, current, other in zip(selected[batch], normal, flipped, strict=True):
            for balance, radius in policies:
                point, gain, support, shift = voters[balance, radius]
                point[i], gain[i], support[i], shift[i] = estimate(
                    base[i], index, xy, places[i], current, other if balance else current, radius, balance)
    return voters


def test(index, gallery, original, mirror, base, truth, places, cities, active, settings):
    if settings is None:
        return metrics(base, base, truth, cities)
    policy, gate = settings
    raw = (0., policy[1])
    candidates = proposals(index, gallery, original, mirror, base, places, active, (policy, raw))
    report = metrics(base, choose(base, candidates[policy], gate), truth, cities)
    report["raw_ablation"] = metrics(base, choose(base, candidates[raw], gate), truth, cities)
    return report


def main():
    torch.set_num_threads(4)
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    OUTPUT.mkdir(exist_ok=True)
    primary, extra, coverage = gallery_fields()
    extra_vectors, signature = features(extra)
    original_reference = salad.encoded("gallery", primary["image_ids"], signature)
    gallery = unit(np.concatenate((original_reference, extra_vectors)))
    keys = ("image_ids", "sequence_ids", "cities", "latitudes", "longitudes")
    index = {k: np.concatenate((primary[k], extra[k])) for k in keys}
    del original_reference, extra_vectors, primary
    val, base, _, places = baseline_inputs("val", extra, coverage)
    active = ~val["paused"] & (places == "Minsk")
    first = np.flatnonzero(active)[0]
    engine = salad.engine(np.stack([salad.read_image(val["query_paths"][first])]))
    original = unit(salad.encoded("val", val["image_ids"], signature)[active])
    mirror = descriptors("val", val["image_ids"], val["query_paths"], active, True, engine, signature)
    policies = tuple(product((.25, .6, .9), (300., 600., 1000.)))
    candidates = proposals(index, gallery, original, mirror, base, places, active, policies)
    mins = val["city"] == "Minsk"
    before = distances(val["truth"], base)
    key, settings = (quality(before[mins]), quality(before)), None
    for policy, gate in product(policies, product((.07, .13, .22), (2, 3, 5), (1400, 3300, 6500), (.5, 1.))):
        error = distances(val["truth"], choose(base, candidates[policy], gate))
        value = quality(error[mins]), quality(error)
        if value > key and np.median(error[mins]) <= np.median(before[mins]) and value[1] >= quality(before):
            key, settings = value, (policy, gate)
    print(f"Frozen validation policy: {settings}", flush=True)
    validation = test(index, gallery, original, mirror, base, val["truth"], places, val["city"], active, settings)
    control, base, _, places = baseline_inputs("test", extra, coverage)
    active = ~control["paused"] & (places == "Minsk")
    if settings:
        original = unit(salad.encoded("test", control["image_ids"], signature)[active])
        mirror = descriptors("test", control["image_ids"], control["query_paths"], active, True, engine, signature)
    frozen = test(index, gallery, original, mirror, base, control["truth"], places, control["city"], active, settings)
    data = dict(settings=settings, validation=validation, test=frozen)
    (OUTPUT / "test.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Frozen test: {frozen['before']['median_m']:.0f} to {frozen['after']['median_m']:.0f} m", flush=True)
    if not settings:
        return
    report = ROOT / "output/belarus_expanded_salad/fresh_holdout.json"
    rows = json.loads(report.read_text(encoding="utf-8"))["predictions"]
    manifest = {row["image_id"]: row for row in read_rows(MANIFEST)}
    if set(manifest) != {row["image_id"] for row in rows} or len(rows) != 60:
        raise ValueError("Different independent holdout")
    for key in ("image_id", "sequence_id"):
        if set(index[key + "s"]) & {r[key] for r in manifest.values()}:
            raise ValueError(f"{key} overlap in the independent holdout")
    ids = np.asarray([row["image_id"] for row in rows])
    paths = [manifest[key]["path"] for key in ids]
    base = np.asarray([(r["predicted_latitude"], r["predicted_longitude"]) for r in rows])
    truth = np.asarray([(r["latitude"], r["longitude"]) for r in rows])
    places = np.asarray([r["automatic_city"] for r in rows])
    cities = np.asarray([r["city"] for r in rows])
    active = np.array([not r["geometrically_verified"] for r in rows]) & (places == "Minsk")
    original, mirror = (descriptors("fresh", ids, paths, active, flip, engine, signature) for flip in (False, True))
    fresh = test(index, gallery, original, mirror, base, truth, places, cities, active, settings)
    (OUTPUT / "fresh.json").write_text(json.dumps(fresh, indent=2), encoding="utf-8")
    print(f"New holdout: {fresh['before']['median_m']:.0f} to {fresh['after']['median_m']:.0f} m", flush=True)


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
