"""Build the regional DINOv2 index with existing weights and local photographs."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageFile, ImageOps
from threadpoolctl import threadpool_limits

from evaluation.patch_consensus_belarus import preexisting, tokens_path
from models.belarus_fragment_search import INDEX, WINDOW_COUNT, WORK, project, windows
from models.belarus_words_geometry import FIELDS
from models.coverage_25 import RELEASE as COVERAGE
from models.dense_belarus import RELEASE as DENSE
from models.fused_belarus_geolocator import REPEAT_GALLERY, STREET_GALLERY
from models.geolocator import LocalGeolocator
from utils import ROOT


def metadata():
    tables = []
    for path in (DENSE, REPEAT_GALLERY, STREET_GALLERY, COVERAGE):
        with np.load(path, allow_pickle=False) as table:
            tables.append({key: table[key] for key in FIELDS})
    joined = {key: np.concatenate([table[key] for table in tables]) for key in FIELDS}
    _, identities = np.unique(joined["image_ids"], return_index=True)
    return {key: data[np.sort(identities)] for key, data in joined.items()}


def cached(path):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as file:
            return file["features"]
    return np.load(path, allow_pickle=False)


def image(path):
    try:
        with Image.open(ROOT / path) as photo:
            return ImageOps.exif_transpose(photo).convert("RGB")
    except (OSError, ValueError):
        return None


def main():
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    WORK.mkdir(exist_ok=True)
    gallery = metadata()
    ids = gallery["image_ids"]
    partial = WORK / "windows.npy"
    complete = WORK / "present.npy"
    resume = partial.is_file() and complete.is_file() and np.array_equal(np.load(WORK / "ids.npy"), ids)
    shape = (len(ids), WINDOW_COUNT, 384)
    features = np.lib.format.open_memmap(partial, mode="r+" if resume else "w+", dtype=np.float16, shape=shape)
    present = np.lib.format.open_memmap(complete, mode="r+" if resume else "w+", dtype=bool, shape=(len(ids),))
    if not resume:
        np.save(WORK / "ids.npy", ids)
        present[:] = False
    known = preexisting()
    pending = []
    for row in np.flatnonzero(~present):
        key = str(ids[row])
        path = known.get(key, tokens_path(key))
        if path.is_file():
            features[row] = windows(cached(path))[0]
            present[row] = True
        else:
            pending.append(row)
    features.flush()
    present.flush()
    print(f"Indexed from cache: {present.sum()}/{len(ids)}; need to encode {len(pending)}", flush=True)
    if pending:
        model = LocalGeolocator()
        from evaluation.openvino_coverage import OpenVinoPatches, verify

        try:
            accelerated = OpenVinoPatches(model, "GPU")
            verify(model, accelerated, [{"path": gallery["paths"][row]} for row in pending[:8]], benchmark=True)
            model = accelerated
        except (RuntimeError, ImportError, ValueError, OSError) as exc:
            print(f"CPU encoder: {type(exc).__name__}", flush=True)
        with ThreadPoolExecutor(max_workers=6) as pool:
            for start in range(0, len(pending), 8):
                batch = pending[start:start + 8]
                readable = [(row, photo) for row, photo in zip(batch, pool.map(image, gallery["paths"][batch]), strict=True)
                            if photo is not None]
                if readable:
                    entries, photos = zip(*readable, strict=True)
                    features[list(entries)] = windows(model.patch_features(list(photos)))
                    present[list(entries)] = True
                if start % 160 == 0 or start + 8 >= len(pending):
                    features.flush()
                    present.flush()
                    print(f"Gallery: {present.sum()}/{len(ids)}", flush=True)
    sample = np.random.default_rng(76349).choice(np.flatnonzero(present), min(int(present.sum()), 3000), replace=False)
    train = features[sample].reshape(-1, 384).astype(np.float32)
    mean = train.mean(axis=0)
    train -= mean
    _, basis = np.linalg.eigh(train.T @ train)
    basis = np.ascontiguousarray(basis[:, -96:])
    output = np.empty((len(ids), WINDOW_COUNT, basis.shape[1]), dtype=np.float16)
    for start in range(0, len(ids), 128):
        batch = slice(start, start + 128)
        output[batch] = project(features[batch].astype(np.float32), mean, basis)
    temporary = INDEX.with_suffix(".tmp.npz")
    np.savez(temporary, **gallery, present=np.asarray(present), mean=mean, basis=basis, regions=output)
    temporary.replace(INDEX)
    print(f"Saved {INDEX}, {present.sum()}/{len(ids)} references", flush=True)


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
