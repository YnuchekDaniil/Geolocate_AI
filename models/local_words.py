import numpy as np
from scipy import sparse

from models.belarus_geometry import CACHE
from utils import DATASET

WORD_INDEX = DATASET / "belarus_finetuning_v1" / "local_words.npz"
TABLES = 4
BITS = 14
VOCABULARY = TABLES * 2**BITS
POWERS = (1 << np.arange(BITS)).astype(np.int32)
OFFSETS = (np.arange(TABLES) * 2**BITS).astype(np.int32)


def words(descriptors, projection, thresholds):
    if not len(descriptors):
        return np.empty(0, dtype=np.int32)
    responses = (descriptors.astype(np.float32) @ projection >= thresholds).reshape(-1, TABLES, BITS)
    codes = (responses @ POWERS) + OFFSETS
    return np.unique(codes)


class LocalWords:
    def __init__(self, image_ids, path=WORD_INDEX):
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(data["image_ids"], image_ids):
                raise ValueError("Local features index and dense index use different reference photos")
            self.projections, self.thresholds, self.idf = data["projection"], data["thresholds"], data["idf"]
            matrix = sparse.csr_matrix((data["values"], data["indices"], data["indptr"]),
                                       shape=(len(image_ids), VOCABULARY))
            self.index = matrix.T.tocsr()

    def rank(self, descriptors, count=28):
        if not len(descriptors):
            return np.empty(0, dtype=int)
        similarities = self.similarities(descriptors)
        ranked = np.argsort(-similarities)[:count]
        return ranked[similarities[ranked] > 0]

    def similarities(self, descriptors):
        code = words(descriptors, self.projections, self.thresholds)
        if not len(code):
            return np.zeros(self.index.shape[1], np.float32)
        query = sparse.csr_matrix(
            (self.idf[code], (np.zeros(len(code), dtype=int), code)), shape=(1, VOCABULARY)
        )
        return (query @ self.index).toarray().ravel()


def build_word_index(image_ids):
    rng = np.random.default_rng(76213)

    def descriptors(image_id):
        with np.load(CACHE / f"{image_id}.npz", allow_pickle=False) as source:
            return source["descriptors"]

    pooled = []
    for image_id in rng.choice(image_ids, size=min(len(image_ids), 320), replace=False):
        values = descriptors(image_id)
        if len(values):
            pooled.append(values[rng.choice(len(values), size=min(len(values), 120), replace=False)])
    sample = np.concatenate(pooled).astype(np.float32)
    projection = rng.standard_normal((128, TABLES * BITS), dtype=np.float32)
    thresholds = np.median(sample @ projection, axis=0)
    token_rows = []
    for number, image_id in enumerate(image_ids, 1):
        token_rows.append(words(descriptors(image_id), projection, thresholds))
        if number % 2000 == 0:
            print(f"Visual words: {number}/{len(image_ids)}", flush=True)
    tokens = np.concatenate(token_rows).astype(np.int32)
    counts = np.asarray([len(row) for row in token_rows], dtype=np.int32)
    pointers = np.insert(np.cumsum(counts, dtype=np.int32), 0, 0)
    idf = np.log1p(len(image_ids) / (1 + np.bincount(tokens, minlength=VOCABULARY))).astype(np.float32)
    values = idf[tokens]
    norms = np.sqrt(np.bincount(np.repeat(np.arange(len(counts)), counts), weights=values**2, minlength=len(counts)))
    values /= np.repeat(np.maximum(norms, 1), counts).astype(np.float32)
    temporary = WORD_INDEX.with_suffix(".tmp.npz")
    np.savez(temporary, image_ids=image_ids, projection=projection, thresholds=thresholds,
             idf=idf, values=values, indices=tokens, indptr=pointers)
    temporary.replace(WORD_INDEX)
