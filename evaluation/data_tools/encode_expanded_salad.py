"""Encode the existing expansion photographs with the installed SALAD weights."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import ImageFile
from threadpoolctl import threadpool_limits

from evaluation import encode_belarus_salad as existing
from models.belarus_salad_refinement import cache_directory
from models.coverage_25 import RELEASE as COVERAGE
from utils import ROOT

OUTPUT = ROOT / "output" / "belarus_expanded_salad"


def main():
    torch.set_num_threads(5)
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with np.load(COVERAGE, allow_pickle=False) as index:
        ids, paths = index["image_ids"], index["paths"]
    existing.WORK = cache_directory()
    existing.CHECKPOINT = existing.WORK / "dino_salad.ckpt"
    signature = existing.model_signature()
    split = OUTPUT / "features"
    split.mkdir(exist_ok=True)
    model = existing.engine(np.stack([existing.read_image(path) for path in paths[:existing.BATCH]]))
    with ThreadPoolExecutor(max_workers=5) as pool:
        for start in range(0, len(ids), existing.CHUNK):
            batch = slice(start, start + existing.CHUNK)
            path = split / f"batch_{start:05}.npz"
            if path.is_file():
                with np.load(path, allow_pickle=False) as saved:
                    if np.array_equal(saved["ids"], ids[batch]) and saved["signature"].item() == signature:
                        continue
            data = list(pool.map(existing.read_image, paths[batch]))
            features = np.concatenate([model(np.stack(data[i:i + existing.BATCH]))
                                       for i in range(0, len(data), existing.BATCH)])
            if not np.isfinite(features).all():
                raise ValueError(f"Invalid expansion features at {start}")
            existing.write_batch(path, ids[batch], features.astype(np.float16), signature)
            print(f"Additional SALAD references: {min(start + existing.CHUNK, len(ids))}/{len(ids)}", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=5):
        main()
