import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
from evaluation.belarus import error_summary
from evaluation.city_coverage import read_rows, write_rows
from evaluation.fresh_belarus_sample import REPORT, SAMPLE, TARGET, file_digest, previous_rows, validation_overlap
from evaluation.train_belarus import coords, distances
from models.belarus_geometry import local_features
from models.belarus_v2 import CITIES, INDEX_FIELDS, RELEASE as CITY_RELEASE, normalized_mean
from models.dense_belarus import RELEASE as DENSE_RELEASE
from models.finetuned_retrieval import (
    RELEASE as LEARNED_RELEASE, base_city_margin, estimate_dense, geometry_candidates, learned_city,
    load_state, read_classifier, score_geometry, verified_position,
)
from models.geolocator import VOCABULARY, LocalGeolocator
from models.learned_belarus import GeoDescriptor, encode_index
from models.local_words import LocalWords, WORD_INDEX
from utils import ROOT

ASSETS = (CITY_RELEASE, DENSE_RELEASE, LEARNED_RELEASE, WORD_INDEX, VOCABULARY)
VARIANTS = ("dense", "learned", "final")
BUCKETS = ("0", "1–9", "10+")


def asset_digests():
    return {path.relative_to(ROOT).as_posix(): file_digest(path) for path in ASSETS}


def load_sample():
    rows = read_rows(SAMPLE)
    validation_overlap(rows, previous_rows())
    if Counter(row["city"] for row in rows) != Counter({city: TARGET for city in CITIES}):
        raise ValueError("Unexpected test composition")
    return rows


def read_image(row):
    with Image.open(ROOT / row["path"]) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def encode_queries(rows):
    model = LocalGeolocator()
    vectors, pooled = [], []
    for offset in range(0, len(rows), 8):
        images = [read_image(row) for row in rows[offset:offset + 8]]
        patches = model.patch_features(images)
        vectors.extend(aggregate_vlad(item, model.centers) for item in patches)
        pooled.extend(normalized_mean(patches))
        n = offset + len(images)
        if n % 80 == 0 or n == len(rows):
            print(f"Encoded: {n}/{len(rows)}", flush=True)
    return {"embeddings": np.stack(vectors), "means": np.stack(pooled)}


def density(count):
    return "10+" if count >= 10 else ("1–9" if count else "0")


def explain(final_error, predicted_city, actual_city, nearest_ref, nearest_candidate):
    if final_error <= 1000:
        return "within_1km"
    if predicted_city != actual_city:
        return "wrong_city"
    if nearest_ref > 1000:
        return "no_reference_within_1km"
    if nearest_candidate > 1000:
        return "near_reference_missed_by_retrieval"
    return "near_reference_found_but_wrong_point"


def evaluate(rows, queries):
    with np.load(DENSE_RELEASE, allow_pickle=False) as data:
        index = {field: data[field] for field in INDEX_FIELDS}
        dense_config = json.loads(str(data["retrieval_configuration"].item()))
    if dense_config["anchor_fraction"] != 0:
        raise ValueError("Unexpected dense baseline anchor")
    with np.load(LEARNED_RELEASE, allow_pickle=False) as data:
        if data["dense_sha256"].item() != file_digest(DENSE_RELEASE):
            raise ValueError("Descriptor was trained on a different dense index")
        model = load_state(GeoDescriptor(), data)
        config = json.loads(str(data["configuration"].item()))
        projected, logits = encode_index(model, queries)
        reference_scores = projected @ data["learned_reference"].T

    margin = base_city_margin(queries["embeddings"], queries["means"], read_classifier())
    baseline_cities = np.asarray(CITIES)[(margin >= 0).astype(int)]
    predicted_cities = learned_city(margin, logits, config["city_weight"])
    raw = 0.65 * (queries["embeddings"] @ index["embeddings"].T) + 0.35 * (queries["means"] @ index["means"].T)
    mixed = (1 - config["metric_weight"]) * raw + config["metric_weight"] * reference_scores
    words = LocalWords(index["image_ids"])
    ref_points = coords(index)
    ref_masks = {city: index["cities"] == city for city in CITIES}

    def one(i):
        row = rows[i]
        city = row["city"]
        actual = np.asarray([float(row["latitude"]), float(row["longitude"])])
        baseline_point, _ = estimate_dense(index, raw[i], baseline_cities[i], dense_config)
        learned_point, _ = estimate_dense(index, mixed[i], predicted_cities[i], config)
        query = local_features(read_image(row))
        candidates = geometry_candidates(index, raw[i], mixed[i], predicted_cities[i], words.rank(query[1]))
        support = score_geometry(index, query, candidates)
        verified = verified_position(index, candidates, support, config["threshold"], config["margin"])
        if verified is None:
            final_city, final_point = predicted_cities[i], learned_point
        else:
            final_city, final_point, _ = verified
        near = (ref_points[ref_masks[city]], ref_points[candidates[ref_masks[city][candidates]]])
        oracle_distances = [
            float(distances(np.broadcast_to(actual, points.shape), points).min()) if len(points) else None
            for points in near
        ]
        errors = distances(np.broadcast_to(actual, (3, 2)), np.stack((baseline_point, learned_point, final_point)))
        data = dict(
            **row, density=density(int(row["reference_count"])), verified=verified is not None,
            nearest_reference_m=oracle_distances[0], nearest_geometry_candidate_m=oracle_distances[1],
            failure_stage=explain(errors[-1], final_city, city, oracle_distances[0],
                                  oracle_distances[1] if oracle_distances[1] is not None else np.inf),
        )
        for name, guess, point, error in zip(
            VARIANTS, (baseline_cities[i], predicted_cities[i], final_city),
            (baseline_point, learned_point, final_point), errors, strict=True,
        ):
            data.update({f"{name}_city": str(guess), f"{name}_latitude": float(point[0]),
                         f"{name}_longitude": float(point[1]), f"{name}_error_m": float(error)})
        return data

    results = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for n, result in enumerate(pool.map(one, range(len(rows))), 1):
            results.append(result)
            if n % 60 == 0 or n == len(rows):
                print(f"Compared: {n}/{len(rows)}", flush=True)
    return results


def summarized(rows):
    return {
        "images": len(rows),
        "estimates": {
            variant: {
                "city_correct": sum(row[f"{variant}_city"] == row["city"] for row in rows),
                "errors": error_summary([row[f"{variant}_error_m"] for row in rows]),
                "within_correct_city": error_summary(
                    [row[f"{variant}_error_m"] for row in rows if row[f"{variant}_city"] == row["city"]]
                ),
            }
            for variant in VARIANTS
        },
    }


def paired_intervals(rows):
    rng = np.random.default_rng(54101)
    by_city = {}
    for city in CITIES:
        block_rows = {}
        for row in rows:
            if row["city"] != city:
                continue
            baseline, current = row["dense_error_m"], row["final_error_m"]
            values = np.array([1, baseline <= 1000, current <= 1000,
                               float(current <= 1000) - float(baseline <= 1000)])
            block = row["spatial_block"]
            block_rows[block] = block_rows.get(block, np.zeros(4)) + values
        blocks = np.stack(list(block_rows.values()))
        draws = rng.integers(0, len(blocks), size=(4000, len(blocks)))
        totals = blocks[draws].sum(axis=1)
        by_city[city] = totals[:, 1:] / totals[:, :1]
    combined = np.mean(list(by_city.values()), axis=0)
    return {
        name: [float(value) for value in np.percentile(combined[:, i], [2.5, 97.5])]
        for i, name in enumerate(("dense_within_1km", "final_within_1km", "paired_improvement"))
    }


def report(rows, digests):
    metrics = {
        "assets_sha256": digests,
        "overall": summarized(rows),
        "by_city": {city: summarized([row for row in rows if row["city"] == city]) for city in CITIES},
        "by_density": {bucket: summarized([row for row in rows if row["density"] == bucket]) for bucket in BUCKETS},
        "by_geometry": {
            flag: summarized([row for row in rows if row["verified"] == verified])
            for flag, verified in (("verified", True), ("unverified", False))
        },
        "failure_stages": dict(Counter(row["failure_stage"] for row in rows)),
        "grid_cells": len({(row["city"], row["grid_cell_1km"]) for row in rows}),
        "blocks": len({(row["city"], row["spatial_block"]) for row in rows}),
        "block_bootstrap_95": paired_intervals(rows),
    }
    write_rows(REPORT / "predictions.csv", list(rows[0]), rows)
    (REPORT / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False), flush=True)


def main(stage):
    rows = load_sample()
    digests = asset_digests()
    cache = REPORT / "query_features.npz"
    ids = np.asarray([row["image_id"] for row in rows])
    if stage == "encode":
        encoded = encode_queries(rows)
        temp = cache.with_suffix(".tmp.npz")
        np.savez_compressed(temp, image_ids=ids, **encoded, digests=np.asarray(json.dumps(digests)))
        temp.replace(cache)
        return
    with np.load(cache, allow_pickle=False) as data:
        if not np.array_equal(data["image_ids"], ids) or json.loads(str(data["digests"].item())) != digests:
            raise ValueError("Fresh queries or deployed weights changed after encoding")
        queries = {field: data[field] for field in ("embeddings", "means")}
    results = evaluate(rows, queries)
    if asset_digests() != digests:
        raise ValueError("Model assets changed during the benchmark")
    report(results, digests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("encode", "test"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        main(args.stage)
