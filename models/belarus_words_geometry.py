"""Find geometric matches in reference photos outside the main word index."""
import numpy as np

from models.belarus_geometry import geometric_evidence, reference_features
from models.finetuned_retrieval import verified_position
from models.local_words import LocalWords
from utils import DATASET, ROOT

WORK = DATASET / "belarus_words_geometry_v1"
INDEX = WORK / "index.npz"
RELEASE = WORK / "release.json"
FIELDS = ("image_ids", "sequence_ids", "cities", "latitudes", "longitudes", "paths")


class ExtendedWordGeometry:
    def __init__(self, path=INDEX, settings=None):
        with np.load(path, allow_pickle=False) as archive:
            self.gallery = {key: archive[key] for key in FIELDS}
        self.words = LocalWords(self.gallery["image_ids"], path)
        self.settings = settings

    def shortlist(self, descriptors, city, count=20, per_drive=2):
        similarities = self.words.similarities(descriptors)
        mask = self.gallery["cities"] == city
        candidates = np.flatnonzero(mask & (similarities > 0))
        ordered = candidates[np.argsort(-similarities[candidates], kind="stable")]
        order, counts = [], {}
        for i in ordered:
            sequence = self.gallery["sequence_ids"][i]
            count_for_drive = counts.get(sequence, 0)
            if count_for_drive == per_drive:
                continue
            counts[sequence] = count_for_drive + 1
            order.append(int(i))
            if len(order) == count:
                break
        return np.asarray(order, dtype=int)

    def measure(self, query, rows, pool=None, *, use_blas=False):
        def verify(row):
            try:
                reference = reference_features(str(self.gallery["image_ids"][row]), ROOT / self.gallery["paths"][row])
            except OSError:
                return 0.
            return geometric_evidence(query, reference, include_weak=False, use_blas=use_blas)[0]

        measured = map(verify, rows) if pool is None else pool.map(verify, rows)
        return np.asarray(list(measured))

    def confirm(self, rows, support, threshold, margin):
        return verified_position(self.gallery, rows, support, threshold, margin)

    def choose(self, base, rows, support, prior_points, prior_support, settings):
        threshold, margin, max_move = settings
        result = self.confirm(rows, support, threshold, margin)
        if result is None:
            return None
        _, point, matched = result
        scale = np.array([111195., 111195. * np.cos(np.radians(base[0]))])
        if np.linalg.norm((point - base) * scale) > max_move:
            return None
        rival = np.linalg.norm((prior_points - point) * scale, axis=1) > 300
        available = prior_support[rival].max(initial=0.)
        peak = support[rows == matched[0]].max()
        if peak < available + margin:
            return None
        return result

    def find(self, query, city, base, prior_points, support, pool):
        rows = self.shortlist(query[1], city)
        evidence = self.measure(query, rows, pool)
        return self.choose(base, rows, evidence, prior_points, support, self.settings)
