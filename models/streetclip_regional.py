"""Use agreement among StreetCLIP street references as an open-set regional cue."""
import numpy as np

MIN_SIMILARITY = 0.765
MIN_MARGIN = 0.01

def regional_scores(index, vectors, *, exclude_sequences=None):
    cities = np.unique(index["cities"])
    similarities = np.atleast_2d(vectors) @ index["embeddings"].T
    if exclude_sequences is not None:
        same_sequence = np.asarray(exclude_sequences)[:, None] == index["sequence_ids"][None, :]
        similarities[same_sequence] = -np.inf
    supports = []
    for city in cities:
        rows = np.flatnonzero(index["cities"] == city)
        sequences = index["sequence_ids"][rows]
        _, labels = np.unique(sequences, return_inverse=True)
        peaks = np.full((len(similarities), labels.max() + 1), -np.inf)
        np.maximum.at(peaks.T, labels, similarities[:, rows].T)
        count = min(peaks.shape[1], 3)
        supports.append(np.partition(peaks, -count, axis=1)[:, -count:].mean(axis=1))
    support = np.stack(supports, axis=1)
    order = np.argsort(support, axis=1)
    best = order[:, -1]
    strongest = support[np.arange(len(support)), best]
    margin = strongest - support[np.arange(len(support)), order[:, -2]]
    return cities[best], strongest, margin


def regional_city(index, vector):
    if index is None or len(np.unique(index["cities"])) < 2:
        return None
    names, scores, margins = regional_scores(index, vector)
    if scores[0] >= MIN_SIMILARITY and margins[0] >= MIN_MARGIN:
        return str(names[0])
    return None


def balanced_references(index):
    rows_by_city = []
    for city in np.unique(index["cities"]):
        rows = np.flatnonzero(index["cities"] == city)
        geographic = rows[np.lexsort((index["longitudes"][rows], index["latitudes"][rows]))]
        _, first = np.unique(index["sequence_ids"][geographic], return_index=True)
        rows_by_city.append(geographic[np.sort(first)])
    size = min(map(len, rows_by_city))
    selected = np.concatenate([rows[np.linspace(0, len(rows) - 1, size, dtype=int)] for rows in rows_by_city])
    return {field: values[selected] for field, values in index.items()}


def expand_references(belarus, path):
    if belarus is None or not path.is_file():
        return None
    domestic = dict(belarus, countries=np.full(len(belarus["cities"]), "Belarus"))
    fields = ("image_ids", "sequence_ids", "cities", "countries", "latitudes", "longitudes", "embeddings")
    with np.load(path, allow_pickle=False) as archive:
        if archive["embeddings"].shape[1:] != domestic["embeddings"].shape[1:]:
            raise ValueError("Global reference descriptors do not match StreetCLIP")
        merged = {field: np.concatenate((domestic[field], archive[field])) for field in fields}
        if "balanced" in archive and archive["balanced"].item():
            return dict(balanced_references(merged), balanced=True)
        return merged
