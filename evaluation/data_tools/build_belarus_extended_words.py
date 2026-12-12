"""Build a separate word index for repeat drives and the coverage expansions."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import ImageFile
from threadpoolctl import threadpool_limits

from models.belarus_geometry import CACHE, reference_features, write_features
from models.belarus_words_geometry import FIELDS, INDEX, WORK
from models.coverage_25 import RELEASE as COVERAGE
from models.fused_belarus_geolocator import REPEAT_GALLERY, STREET_GALLERY
from models.local_words import VOCABULARY, WORD_INDEX, words
from utils import ROOT


def main():
    cv2.setNumThreads(1)
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    WORK.mkdir(exist_ok=True)
    index = {name: [] for name in FIELDS}
    for path in (REPEAT_GALLERY, STREET_GALLERY, COVERAGE):
        with np.load(path, allow_pickle=False) as catalog:
            for name in FIELDS:
                index[name].append(catalog[name])
    index = {name: np.concatenate(parts) for name, parts in index.items()}
    if len(np.unique(index["image_ids"])) != len(index["image_ids"]):
        raise ValueError("An image appears twice in the extended gallery")
    if INDEX.is_file():
        with np.load(INDEX, allow_pickle=False) as previous:
            if np.array_equal(previous["image_ids"], index["image_ids"]):
                print(f"Extended word index already built: {len(index['image_ids'])} images", flush=True)
                return
    with np.load(WORD_INDEX, allow_pickle=False) as vocabulary:
        projection, thresholds = vocabulary["projection"], vocabulary["thresholds"]
    new = [(str(i), ROOT / p) for i, p in zip(index["image_ids"], index["paths"], strict=True)]
    missing = [(i, p) for i, p in new if not (CACHE / f"{i}.npz").is_file()]
    print(f"Building extended word index: {len(new)} images, {len(missing)} need SIFT features", flush=True)

    def cached(item):
        try:
            write_features(*item)
        except OSError:
            return

    with ThreadPoolExecutor(max_workers=5) as pool:
        for n, _ in enumerate(pool.map(cached, missing), 1):
            if n % 250 == 0:
                print(f"SIFT: {n}/{len(missing)}", flush=True)
    tokens = []
    for n, (key, path) in enumerate(new, 1):
        try:
            token = words(reference_features(key, path)[1], projection, thresholds)
        except OSError:
            token = np.empty(0, dtype=np.int32)
        tokens.append(token)
        if n % 1000 == 0:
            print(f"Words: {n}/{len(new)}", flush=True)
    counts = np.asarray(list(map(len, tokens)), dtype=np.int32)
    codes = np.concatenate(tokens).astype(np.int32)
    indptr = np.insert(np.cumsum(counts, dtype=np.int32), 0, 0)
    idf = np.log1p(len(counts) / (1 + np.bincount(codes, minlength=VOCABULARY))).astype(np.float32)
    values = idf[codes]
    norms = np.sqrt(np.bincount(np.repeat(np.arange(len(counts)), counts), weights=values**2, minlength=len(counts)))
    values /= np.repeat(np.maximum(norms, 1), counts).astype(np.float32)
    temporary = INDEX.with_suffix(".tmp.npz")
    np.savez(temporary, **index, projection=projection, thresholds=thresholds, idf=idf, values=values,
             indices=codes, indptr=indptr)
    temporary.replace(INDEX)
    print(f"Extended word index: {len(new)} images, {(counts > 0).sum()} with features", flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
