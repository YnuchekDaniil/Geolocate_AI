"""Verify international StreetCLIP matches against real street reference photos."""
import csv
from dataclasses import replace

import numpy as np

from utils import DATASET, ROOT, sequence_matches

WORK = DATASET / "global_street_references_v1"
RELEASE = DATASET / "streetclip_foreign_geometry/release.json"


class ForeignGeometry:
    def __init__(self):
        with (WORK / "manifest.csv").open(newline="", encoding="utf-8-sig") as file:
            manifest = {row["image_id"]: row for row in csv.DictReader(file) if row["split"] == "gallery"}
        with np.load(WORK / "release.npz", allow_pickle=False) as archive:
            self.index = {key: archive[key] for key in ("image_ids", "sequence_ids", "cities", "countries",
                                                         "latitudes", "longitudes", "embeddings")}
        self.index["paths"] = np.asarray([manifest[key]["path"] for key in self.index["image_ids"]])

    def locate(self, image, vector, baseline, catalog):
        from dataset_builder.dinov2_vlad_retrieval import unique_sequence_ranking
        from models.belarus_geometry import geometric_support, local_features, reference_features
        from models.finetuned_retrieval import verified_position

        if baseline.method or baseline.country == "Belarus":
            return baseline
        index = self.index
        similarities = index["embeddings"] @ vector
        ranked = unique_sequence_ranking(similarities, index["sequence_ids"])[:10]
        query = local_features(image)
        candidates, support = [], []
        for i in ranked:
            try:
                reference = reference_features(str(index["image_ids"][i]), ROOT / index["paths"][i])
            except (OSError, ValueError, KeyError):
                continue
            candidates.append(i)
            support.append(geometric_support(query, reference))
        confirmed = verified_position(index, np.asarray(candidates, dtype=int), np.asarray(support), 20., 5.)
        if confirmed is None:
            return baseline
        city, point, matched = confirmed
        country = str(index["countries"][matched[0]])
        known = catalog.get(country, {}).get(str(city))
        if known is None:
            return baseline
        alternatives = dict.fromkeys((f"{baseline.city}, {baseline.country}", *baseline.alternatives))
        alternatives.pop(f"{known.city}, {known.country}", None)
        return replace(known, latitude=float(point[0]), longitude=float(point[1]), alternatives=tuple(alternatives)[:2],
                       method="StreetCLIP · геометрическая проверка", matches=sequence_matches(index, matched))
