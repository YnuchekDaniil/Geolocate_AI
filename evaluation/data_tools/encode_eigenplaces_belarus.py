import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from evaluation.mine_geometric_pairs import DENSE, WORK
from evaluation.train_belarus_reranker import records
from models.belarus_reranker import file_digest
from models.eigenplaces_belarus import EigenPlaces, WEIGHTS
from utils import ROOT


def source(split):
    if split == "gallery":
        with np.load(DENSE, allow_pickle=False) as data:
            return list(zip(data["image_ids"], data["paths"], strict=True))
    return [(row["image_id"], row["path"]) for row, _ in records(split)]


def read(path):
    with Image.open(ROOT / path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def encode(split):
    rows = source(split)
    directory = WORK / f"eigenplaces_{split}"
    directory.mkdir(parents=True, exist_ok=True)
    digest = file_digest(WEIGHTS)
    model = EigenPlaces()
    pieces = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for offset in range(0, len(rows), 32):
            chunk = rows[offset:offset + 32]
            ids = np.asarray([i for i, _ in chunk])
            output = directory / f"batch_{offset:05}.npz"
            if output.is_file():
                with np.load(output, allow_pickle=False) as data:
                    if not np.array_equal(ids, data["ids"]) or data["weights"].item() != digest:
                        raise ValueError(f"Stale cache {output}")
                    features = data["features"]
            else:
                images = list(pool.map(read, (path for _, path in chunk)))
                features = np.concatenate([model.encode(images[start:start + 8]) for start in range(0, len(images), 8)])
                temp = output.with_suffix(".tmp.npz")
                np.savez_compressed(temp, ids=ids, features=features, weights=digest)
                temp.replace(output)
            pieces.append(features)
            n = offset + len(chunk)
            if n % 320 == 0 or n == len(rows):
                print(f"EigenPlaces {split}: {n}/{len(rows)}", flush=True)
    result = WORK / f"eigenplaces_{split}.npz"
    temp = result.with_suffix(".tmp.npz")
    np.savez_compressed(temp, ids=[row[0] for row in rows], features=np.concatenate(pieces), weights=digest)
    temp.replace(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", nargs="+", choices=("gallery", "val", "test"))
    args = parser.parse_args()
    torch.set_num_threads(6)
    with threadpool_limits(limits=4):
        for split in args.split:
            encode(split)
