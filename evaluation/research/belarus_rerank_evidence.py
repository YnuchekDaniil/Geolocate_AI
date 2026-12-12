import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from evaluation.belarus_features import load_split_features
from evaluation.benchmark_fresh_belarus import REPORT as FRESH_REPORT, load_sample, read_image
from evaluation.city_coverage import reserved_sequences
from models.belarus_geometry import local_features, reference_features
from models.belarus_reranker import WORK, candidate_features, file_digest
from models.belarus_v2 import CITIES, INDEX_FIELDS, RELEASE as CITY_RELEASE
from models.dense_belarus import RELEASE as DENSE_RELEASE
from models.finetuned_retrieval import RELEASE as LEARNED_RELEASE, base_city_margin, load_state, read_classifier
from models.learned_belarus import GeoDescriptor, encode_index
from models.local_words import LocalWords
from utils import ROOT, reference_path

REPORT = ROOT / "output" / "belarus_reranker"
TRAIN_QUERIES = 720
SEED = 413019


def select_training(index):
    with np.load(CITY_RELEASE, allow_pickle=False) as base:
        exclusion = set(base["image_ids"])
    rng = np.random.default_rng(SEED)
    output = []
    for city in CITIES:
        selected = []
        seen = set()
        remaining = rng.permutation(np.flatnonzero(index["cities"] == city))
        # One query per sequence while keeping city and geographic block coverage balanced.
        blocks = {}
        for row in remaining:
            if index["sequence_ids"][row] in seen or index["image_ids"][row] in exclusion:
                continue
            seen.add(index["sequence_ids"][row])
            blocks.setdefault(index["spatial_blocks"][row], []).append(row)
        for round_idx in range(max(map(len, blocks.values()))):
            selected.extend(rows[round_idx] for rows in blocks.values() if len(rows) > round_idx)
            if len(selected) >= TRAIN_QUERIES // 2:
                break
        if len(selected) < TRAIN_QUERIES // 2:
            raise ValueError(f"Insufficient distinct training sequences in {city}")
        output.extend(selected[:TRAIN_QUERIES // 2])
    return np.asarray(output)


def query_set(index, split):
    if split == "train":
        selection = select_training(index)
        data = {field: values[selection] for field, values in index.items()}
        rows = [
            dict(image_id=str(image_id), city=str(city), latitude=float(lat), longitude=float(lon), path=str(path),
                 sequence_id=str(seq), spatial_block=str(block))
            for image_id, city, lat, lon, path, seq, block in zip(
                data["image_ids"], data["cities"], data["latitudes"], data["longitudes"], data["paths"],
                data["sequence_ids"], data["spatial_blocks"], strict=True,
            )
        ]
    elif split == "val":
        data = load_split_features("val")
        rows = [
            dict(image_id=str(image_id), city=str(city), latitude=float(lat), longitude=float(lon),
                 path=reference_path(str(city), str(image_id)).relative_to(ROOT).as_posix(),
                 sequence_id=str(seq), spatial_block=str(block))
            for image_id, city, lat, lon, seq, block in zip(
                data["image_ids"], data["cities"], data["latitudes"], data["longitudes"],
                data["sequence_ids"], data["spatial_blocks"], strict=True,
            )
        ]
    else:
        rows = load_sample()
        with np.load(FRESH_REPORT / "query_features.npz", allow_pickle=False) as archive:
            if not np.array_equal(archive["image_ids"], [row["image_id"] for row in rows]):
                raise ValueError("Fresh sample IDs differ from the cached encodings")
            data = {field: archive[field] for field in ("embeddings", "means")}
    return rows, data


def evidence_path(split, image_id):
    return WORK / split / f"{image_id}.npz"


def extract(split, workers=10):
    with np.load(DENSE_RELEASE, allow_pickle=False) as archive:
        index = {field: archive[field] for field in INDEX_FIELDS}
    if set(index["sequence_ids"]) & reserved_sequences():
        raise ValueError("A reserved sequence is in the reference index")
    rows, data = query_set(index, split)
    known = set(index["sequence_ids"])
    if split != "train" and known.intersection(row["sequence_id"] for row in rows):
        raise ValueError("Evaluation and reference sequences overlap")
    manifest = WORK / f"{split}_queries.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    (WORK / split).mkdir(exist_ok=True)

    missing = [i for i, row in enumerate(rows) if not evidence_path(split, row["image_id"]).is_file()]
    if not missing:
        print(f"{split}: {len(rows)} evidence files already exist", flush=True)
        return
    data = {key: data[key][missing] for key in ("embeddings", "means")}
    rows = [rows[i] for i in missing]
    with np.load(LEARNED_RELEASE, allow_pickle=False) as archive:
        if archive["dense_sha256"].item() != file_digest(DENSE_RELEASE):
            raise ValueError("Dense gallery differs from the descriptor model")
        model = load_state(GeoDescriptor(), archive)
        config = json.loads(str(archive["configuration"].item()))
        projected, logits = encode_index(model, data)
        neural = projected @ archive["learned_reference"].T

    margin = base_city_margin(data["embeddings"], data["means"], read_classifier())
    raw = 0.65 * (data["embeddings"] @ index["embeddings"].T) + 0.35 * (data["means"] @ index["means"].T)
    words = LocalWords(index["image_ids"])

    def process(item):
        row = rows[item]
        excluded = None
        if split == "train":
            sift = reference_features(row["image_id"], ROOT / row["path"])
            excluded = index["sequence_ids"] == row["sequence_id"]
        else:
            sift = local_features(read_image(row))
        result = candidate_features(index, config, sift, words, raw[item], neural[item],
                                    margin[item], logits[item], data["embeddings"][item], excluded=excluded,
                                    use_blas=True)
        path = evidence_path(split, row["image_id"])
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            temp, rows=result.rows, features=result.features, points=result.points, city=result.city,
            old_point=result.old_point, old_ranked=result.old_ranked, verified=result.geometry_verified,
        )
        temp.replace(path)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for done, _ in enumerate(pool.map(process, range(len(rows))), 1):
            if done % 50 == 0 or done == len(rows):
                print(f"{split} evidence: {done}/{len(rows)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("train", "val", "test"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    with threadpool_limits(limits=1):
        extract(args.split, args.workers)
