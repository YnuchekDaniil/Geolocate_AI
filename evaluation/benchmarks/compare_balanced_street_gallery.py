"""Measure reference-only retrieval after equalizing the number of capture series per city."""
import json

import numpy as np

from evaluation.city_coverage import read_rows
from evaluation.collect_global_streets import WORK
from models.streetclip_regional import balanced_references, regional_scores
from utils import EXPERIMENTS, ROOT, load_streetclip_index


def main():
    from collections import Counter

    cacheable = [r for r in read_rows(WORK / "manifest.csv") if (ROOT / r["path"]).is_file()]
    rows = [r for r in cacheable if (WORK / "embeddings" / f"{r['image_id']}.npy").is_file()]
    totals = Counter(r["city"] for r in cacheable)
    available = Counter(r["city"] for r in rows)
    rows = [r for r in rows if available[r["city"]] == totals[r["city"]]]
    foreign = [r for r in rows if r["split"] == "gallery"]
    queries = [r for r in rows if r["split"] == "test"]
    if not foreign or not queries:
        raise ValueError("Reference caches are not ready")
    cache = {r["image_id"]: np.load(WORK / "embeddings" / f"{r['image_id']}.npy") for r in rows}
    old = load_streetclip_index()
    extra = {key: np.asarray([r[field] for r in foreign], dtype=dtype) for key, field, dtype in (
        ("cities", "city", str), ("sequence_ids", "sequence_id", str), ("latitudes", "latitude", float),
        ("longitudes", "longitude", float))}
    extra["embeddings"] = np.stack([cache[r["image_id"]] for r in foreign])
    full = {field: np.concatenate((old[field], arr)) for field, arr in extra.items()}
    adjusted = balanced_references(full)
    test = np.stack([cache[r["image_id"]] for r in queries])
    labels = [r["city"] for r in queries]
    with np.load(EXPERIMENTS / "streetclip_retrieval/test_flat_embeddings.npz", allow_pickle=False) as data:
        domestic = data["embeddings"]
        domestic_labels = data["cities"]
    report = {}
    for name, reference in (("all_references", full), ("balanced", adjusted)):
        prediction, _, _ = regional_scores(reference, test)
        by, _, _ = regional_scores(reference, domestic)
        report[name] = dict(reference_count=len(reference["cities"]), foreign_correct=int(np.sum(prediction == labels)),
                            foreign_total=len(test), belarus_correct=int(np.sum(by == domestic_labels)),
                            belarus_total=len(domestic))
    output = ROOT / "output/global_street_references/balance_test.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
