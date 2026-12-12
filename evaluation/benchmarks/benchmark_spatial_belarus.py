import argparse
import json

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from evaluation.belarus import error_summary
from evaluation.benchmark_fresh_belarus import REPORT as FRESH, asset_digests, load_sample, paired_intervals, read_image
from evaluation.city_coverage import read_rows, reserved_sequences, write_rows
from evaluation.train_patch_belarus import PatchAdapter, embeddings
from evaluation.train_belarus import distances
from evaluation.train_spatial_belarus import CANDIDATE, REPORT, evaluate, features, legacy_scores, old_predictions
from models.belarus_reranker import file_digest
from models.belarus_v2 import CITIES, INDEX_FIELDS
from models.dense_belarus import RELEASE as DENSE
from models.finetuned_retrieval import RELEASE as PREVIOUS, learned_city, load_state
from models.geolocator import LocalGeolocator, VOCABULARY
from models.learned_belarus import GeoDescriptor
from models.spatial_belarus import WORK, SpatialDescriptor, encode, posterior, rank_scores


def test_patches(sample):
    from concurrent.futures import ThreadPoolExecutor

    cache = WORK / "fresh_patch_tokens"
    cache.mkdir(exist_ok=True)
    model = None
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(sample), 8):
            rows = sample[start:start + 8]
            paths = [cache / f"{row['image_id']}.npy" for row in rows]
            missing = [(row, path) for row, path in zip(rows, paths, strict=True) if not path.is_file()]
            if missing:
                if model is None:
                    model = LocalGeolocator()
                images = list(pool.map(read_image, (row for row, _ in missing)))
                matrix = model.patch_features(images)
                for value, (_, path) in zip(matrix, missing, strict=True):
                    tmp = path.with_suffix(".tmp.npy")
                    np.save(tmp, value)
                    tmp.replace(path)
            count = start + len(rows)
            if count % 80 == 0 or count == len(sample):
                print(f"Test tokens: {count}/{len(sample)}", flush=True)
            yield torch.from_numpy(np.stack([np.load(path, allow_pickle=False) for path in paths]))


def patch_scores(sample, index, queries, raw):
    settings = json.loads((REPORT / "query_patch_validation.json").read_text(encoding="utf-8"))
    if settings["weight"] <= 0:
        raise ValueError("Patch model did not improve validation")
    patch = torch.load(WORK / "query_patch_candidate.pt", weights_only=True, map_location="cpu")
    if settings["weight"] != patch["blend"]:
        raise ValueError("Patch checkpoint and validation choices differ")
    with np.load(VOCABULARY, allow_pickle=False) as data:
        model = PatchAdapter(data["centers"].astype(np.float32))
    model.load_state_dict(patch["weights"])
    with np.load(PREVIOUS, allow_pickle=False) as data:
        trained = load_state(GeoDescriptor(), data)
        original_gallery = data["learned_reference"]
        config = json.loads(str(data["configuration"].item()))
    weight = config["metric_weight"]
    adapted = []
    for tokens in test_patches(sample):
        vlad, mean, vector = embeddings(model, trained, tokens)
        visual = 0.65 * (vlad @ index["embeddings"].T) + 0.35 * (mean @ index["means"].T)
        adapted.append((1 - weight) * visual + weight * (vector @ original_gallery.T))
    scores = np.concatenate(adapted)
    if patch["blend"] < 1:
        previous = (1 - weight) * raw + weight * legacy_scores(queries)[0]
        scores = (1 - patch["blend"]) * previous + patch["blend"] * scores
    return scores, dict(config, max_shift_m=patch["max_move"], use_old_city=True, epoch=patch["epoch"], blend=patch["blend"])


def spatial_scores(index, queries, raw, margin):
    with np.load(CANDIDATE, allow_pickle=False) as data:
        if data["dense_sha256"].item() != file_digest(DENSE) or data["previous_sha256"].item() != file_digest(PREVIOUS):
            raise ValueError("Candidate binaries and original assets do not match")
        model = load_state(SpatialDescriptor(int(data["regions"].item())), data)
        config = json.loads(str(data["configuration"].item()))
        gallery, cells = data["gallery"], data["cells"]
    vectors, logits, regions = encode(model, queries)
    regional = np.log(posterior(regions)[:, cells].clip(1e-8))
    legacy = legacy_scores(queries)[0] if config.get("legacy_fraction", 0) else None
    scores = rank_scores(raw, vectors @ gallery.T, regional, config, legacy)
    return scores, learned_city(margin, logits, config["city_weight"]), config


def benchmark(use_patch=False):
    sample = load_sample()
    ids = np.asarray([row["image_id"] for row in sample])
    with np.load(FRESH / "query_features.npz", allow_pickle=False) as data:
        if not np.array_equal(ids, data["image_ids"]) or json.loads(str(data["digests"].item())) != asset_digests():
            raise ValueError("Holdout descriptors do not match the frozen test")
        queries = {field: data[field] for field in ("embeddings", "means")}
    with np.load(DENSE, allow_pickle=False) as data:
        index = {field: data[field] for field in INDEX_FIELDS}
    if set(index["sequence_ids"]) & reserved_sequences():
        raise ValueError("A validation or test sequence appears in the gallery")
    old = old_predictions("test", ids)
    published = {row["image_id"]: row for row in read_rows(FRESH / "predictions.csv")}
    before = np.asarray([[float(published[i]["final_latitude"]), float(published[i]["final_longitude"])] for i in ids])
    if distances(before, old[0]).max() >= 2 or list(old[1]) != [published[i]["final_city"] for i in ids]:
        raise ValueError("Current model differs from the published baseline")
    raw, margin = features(index, queries)
    if use_patch:
        scores, config = patch_scores(sample, index, queries, raw)
        new_cities = old[1]
    else:
        scores, new_cities, config = spatial_scores(index, queries, raw, margin)
    points, cities = evaluate(index, old, scores, new_cities, config)
    truth = np.asarray([[float(row["latitude"]), float(row["longitude"])] for row in sample])
    true_city = np.asarray([row["city"] for row in sample])
    current_error, candidate_error = distances(truth, before), distances(truth, points)
    rows = []
    for i, metadata in enumerate(sample):
        rows.append(dict(
            image_id=metadata["image_id"], city=metadata["city"], sequence_id=metadata["sequence_id"],
            spatial_block=metadata["spatial_block"], latitude=truth[i, 0], longitude=truth[i, 1],
            baseline_city=old[1][i], baseline_latitude=before[i, 0], baseline_longitude=before[i, 1],
            predicted_city=cities[i], predicted_latitude=points[i, 0], predicted_longitude=points[i, 1],
            dense_error_m=current_error[i], final_error_m=candidate_error[i], geometry_verified=bool(old[2][i]),
            previous_failure_stage=published[metadata["image_id"]]["failure_stage"],
        ))
    result = dict(
        images=len(ids), before=error_summary(current_error), after=error_summary(candidate_error),
        city_correct_before=int(np.count_nonzero(old[1] == true_city)),
        city_correct_after=int(np.count_nonzero(cities == true_city)),
        rescued=int(np.count_nonzero((current_error > 1000) & (candidate_error <= 1000))),
        regressed=int(np.count_nonzero((current_error <= 1000) & (candidate_error > 1000))),
        paired_bootstrap_95=paired_intervals(rows), configuration=config,
        by_city={city: dict(images=int(np.count_nonzero(true_city == city)),
                            before=error_summary(current_error[true_city == city]),
                            after=error_summary(candidate_error[true_city == city])) for city in CITIES},
    )
    exported = [dict(("baseline_error_m" if key == "dense_error_m" else key, value)
                     for key, value in row.items()) for row in rows]
    stem = "patch_" if use_patch else ""
    write_rows(REPORT / f"{stem}predictions.csv", list(exported[0]), exported)
    (REPORT / f"{stem}test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--patch", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        benchmark(args.patch)
