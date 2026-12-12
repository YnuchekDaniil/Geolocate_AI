import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from evaluation.city_coverage import reserved_sequences
from evaluation.finetune_belarus import coordinates_in_meters
from evaluation.train_belarus_reranker import records
from models.belarus_geometry import geometric_evidence, reference_features
from models.belarus_reranker import file_digest
from models.belarus_v2 import INDEX_FIELDS
from models.dense_belarus import RELEASE as DENSE
from models.finetuned_retrieval import RELEASE as BASE
from utils import DATASET, ROOT

WORK = DATASET / "belarus_geometry_training_v1"
PAIRS = WORK / "pairs.npz"
REPORT = ROOT / "output" / "belarus_geometry_training"
RADIUS_M = 160


def index_and_teacher():
    with np.load(DENSE, allow_pickle=False) as data:
        index = {key: data[key] for key in INDEX_FIELDS}
    with np.load(BASE, allow_pickle=False) as data:
        if data["dense_sha256"].item() != file_digest(DENSE):
            raise ValueError("Baseline weights require a different gallery")
        teacher = data["learned_reference"]
    if set(index["sequence_ids"]) & reserved_sequences():
        raise ValueError("Reserved sequences must stay out of training")
    return index, teacher


def normalize_pair(i, j):
    return (min(i, j), max(i, j))


def candidates(index, teacher):
    xy = coordinates_in_meters(index)
    neighbors = cKDTree(xy).query_ball_point(xy, RADIUS_M)
    sequences = index["sequence_ids"]
    selected = set()
    for i, nearby in enumerate(neighbors):
        ids = np.asarray(nearby, dtype=int)
        ids = ids[(sequences[ids] != sequences[i]) & (index["cities"][ids] == index["cities"][i])]
        if not len(ids):
            continue
        raw = index["embeddings"][ids] @ index["embeddings"][i]
        visual = 0.65 * raw + 0.35 * (teacher[ids] @ teacher[i])
        distance = np.linalg.norm(xy[ids] - xy[i], axis=1)
        priority = visual - 0.15 * distance / RADIUS_M
        seen = set()
        for j in np.argsort(-priority):
            row = ids[j]
            if sequences[row] in seen:
                continue
            seen.add(sequences[row])
            selected.add(normalize_pair(i, row))
            if len(seen) == 5:
                break
        selected.update(normalize_pair(i, row) for row in ids[np.argsort(distance)[:2]])
    return sorted(selected)


def confirmed(evidence):
    strength, _, affine, fundamental, spread, fraction = np.asarray(evidence).T
    return ((strength >= 12) & (np.maximum(affine, fundamental) >= 15) &
            (spread >= 42) & (fraction >= 0.42))


def cached_evidence(index):
    rows = {image_id: n for n, image_id in enumerate(index["image_ids"])}
    xy = coordinates_in_meters(index)
    accumulated = {}
    for record, query in records("train"):
        i = rows[record["image_id"]]
        for j, evidence in zip(query.rows, query.features[:, 11:17], strict=True):
            if np.linalg.norm(xy[i] - xy[j]) <= RADIUS_M and index["sequence_ids"][i] != index["sequence_ids"][j]:
                pair = normalize_pair(i, j)
                old = accumulated.get(pair)
                if old is None or evidence[0] > old[0]:
                    accumulated[pair] = evidence.copy()
    return accumulated


def match(index, pair):
    features = [reference_features(str(index["image_ids"][row]), ROOT / str(index["paths"][row])) for row in pair]
    return geometric_evidence(*features, use_blas=True)


def mine():
    WORK.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    index, teacher = index_and_teacher()
    cached = cached_evidence(index)
    pairs = sorted(set(candidates(index, teacher)) | cached.keys())
    print(f"Geometry: {len(pairs)} candidate pairs; {len(cached)} cached matches", flush=True)
    evidence = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        def run(pair):
            return cached[pair] if pair in cached else match(index, pair)
        digest = file_digest(DENSE)
        for start in range(0, len(pairs), 1000):
            batch = np.asarray(pairs[start:start + 1000], dtype=np.int32)
            path = WORK / f"mined_{start:05}.npz"
            if path.is_file():
                with np.load(path, allow_pickle=False) as saved:
                    if saved["digest"].item() != digest or not np.array_equal(saved["pairs"], batch):
                        raise ValueError(f"Stale evidence batch: {path}")
                    result = saved["evidence"]
            else:
                result = np.asarray(list(pool.map(run, map(tuple, batch))), dtype=np.float32)
                temp = path.with_suffix(".tmp.npz")
                np.savez_compressed(temp, pairs=batch, evidence=result, digest=digest)
                temp.replace(path)
            evidence.append(result)
            print(f"Geometry: {start + len(batch)}/{len(pairs)}; confirmed in batch: {confirmed(result).sum()}", flush=True)
    evidence = np.concatenate(evidence)
    pairs = np.asarray(pairs, dtype=np.int32)
    positives = pairs[confirmed(evidence)]
    cities = index["cities"][positives[:, 0]]
    summary = {
        "examined_pairs": len(pairs), "cached_pairs": len(cached), "confirmed_pairs": len(positives),
        "confirmed_photos": len(np.unique(positives)),
        "by_city": {str(city): int(np.count_nonzero(cities == city)) for city in np.unique(index["cities"])},
    }
    temporary = PAIRS.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, pairs=pairs, evidence=evidence, dense_sha256=file_digest(DENSE))
    temporary.replace(PAIRS)
    (REPORT / "pairs.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        mine()
