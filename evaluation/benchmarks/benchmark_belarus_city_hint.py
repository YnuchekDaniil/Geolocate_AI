import json

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from evaluation.belarus import error_summary
from evaluation.benchmark_fresh_belarus import REPORT as CONTROL, paired_intervals
from evaluation.benchmark_scene_consensus import sample_data
from evaluation.city_coverage import read_rows, write_rows
from evaluation.train_belarus import distances
from evaluation.train_belarus_reranker import records
from models.belarus_reranker import GEOMETRY_SUPPORT_COLUMN, file_digest
from models.dense_belarus import RELEASE as DENSE
from models.finetuned_retrieval import RELEASE, estimate_dense, load_state, verified_position
from models.learned_belarus import GeoDescriptor, encode_index
from utils import ROOT

REPORT = ROOT / "output" / "belarus_city_hint"


def test():
    ids, queries = sample_data("test")
    evidence = {row["image_id"]: (row, candidate) for row, candidate in records("test")}
    control = {row["image_id"]: row for row in read_rows(CONTROL / "predictions.csv")}
    if set(ids) != set(evidence) or set(ids) != set(control):
        raise ValueError("Different sets of control photos")
    with np.load(DENSE, allow_pickle=False) as source:
        index = {key: source[key] for key in ("cities", "sequence_ids", "latitudes", "longitudes", "embeddings", "means")}
    with np.load(RELEASE, allow_pickle=False) as source:
        if source["dense_sha256"].item() != file_digest(DENSE):
            raise ValueError("The app weights and the reference photos differ")
        mix, _ = encode_index(load_state(GeoDescriptor(), source), queries)
        config = json.loads(source["configuration"].item())
        raw = 0.65 * (queries["embeddings"] @ index["embeddings"].T) + 0.35 * (queries["means"] @ index["means"].T)
        scores = (1 - config["metric_weight"]) * raw + config["metric_weight"] * (mix @ source["learned_reference"].T)
    results, baseline, hinted, actual, automatic_city = [], [], [], [], []
    for i, key in enumerate(ids):
        row, evidence_row = evidence[key]
        old = control[key]
        expected = np.array([float(old[f"final_{axis}"]) for axis in ("latitude", "longitude")])
        if old["final_city"] != evidence_row.city or distances(expected[None, :], evidence_row.old_point[None, :])[0] > 2:
            raise ValueError(f"App baseline parity failed for {key}")
        city = row["city"]
        eligible = index["cities"][evidence_row.rows] == city
        geometry = verified_position(index, evidence_row.rows[eligible], evidence_row.features[eligible, GEOMETRY_SUPPORT_COLUMN],
                                     config["threshold"], config["margin"])
        point = geometry[1] if geometry else estimate_dense(index, scores[i], city, config)[0]
        truth = np.asarray([float(row[k]) for k in ("latitude", "longitude")])
        actual.append(truth)
        baseline.append(evidence_row.old_point)
        hinted.append(point)
        automatic_city.append(evidence_row.city)
        results.append(dict(image_id=key, city=city, sequence_id=row["sequence_id"], spatial_block=row["spatial_block"],
                            latitude=truth[0], longitude=truth[1], automatic_city=evidence_row.city,
                            automatic_latitude=evidence_row.old_point[0], automatic_longitude=evidence_row.old_point[1],
                            hinted_latitude=point[0], hinted_longitude=point[1]))
    before, after = (distances(actual, p) for p in (baseline, hinted))
    for row, old, new in zip(results, before, after, strict=True):
        row.update(dense_error_m=old, final_error_m=new)
    gold_city = np.asarray([row["city"] for row in results])
    wrong = np.asarray(automatic_city) != gold_city
    split_by_city = {city: dict(before=error_summary(before[gold_city == city]), after=error_summary(after[gold_city == city]))
                     for city in np.unique(gold_city)}
    report = dict(images=len(results), correct_city_provided=True, before=error_summary(before), after=error_summary(after),
                  wrong_city_automatic=int(wrong.sum()), changed=int(np.any(np.asarray(baseline) != np.asarray(hinted), axis=1).sum()),
                  rescued=int(((before > 1000) & (after <= 1000)).sum()), regressed=int(((before <= 1000) & (after > 1000)).sum()),
                  rescued_city_errors=int((wrong & (before > 1000) & (after <= 1000)).sum()),
                  by_city=split_by_city, paired_95=paired_intervals(results)["paired_improvement"])
    exported = [{("automatic_error_m" if k == "dense_error_m" else "hinted_error_m" if k == "final_error_m" else k): v
                 for k, v in row.items()} for row in results]
    write_rows(REPORT / "predictions.csv", list(exported[0]), exported)
    (REPORT / "test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        test()
