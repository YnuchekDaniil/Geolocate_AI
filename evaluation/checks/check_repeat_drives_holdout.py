import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from evaluation.belarus import error_summary, read_split
from evaluation.belarus_features import load_split_features
from evaluation.benchmark_finetuning import REPORT as PREVIOUS
from evaluation.benchmark_fresh_belarus import paired_intervals
from evaluation.build_repeat_drives import read
from evaluation.city_coverage import read_rows, reserved_sequences, write_rows
from evaluation.repeat_drives import REPORT
from evaluation.train_belarus import coords, distances
from models.repeat_drives import RepeatDrivesGeolocator
from utils import reference_path


def benchmark(locator=None, report=REPORT, config=None, gallery=None):
    queries = load_split_features("test")
    ids = queries["image_ids"]
    metadata = {row["image_id"]: row for row in read_split("test")}
    previous = {row["image_id"]: row for row in read_rows(PREVIOUS / "test_predictions.csv")}
    if set(ids) != previous.keys() or not set(ids).issubset(metadata):
        raise ValueError("Second holdout differs from the published baseline")
    if locator is None:
        locator = RepeatDrivesGeolocator("trained")
    if config is None:
        config = locator.repeat_config
    if gallery is None:
        gallery = locator.expanded
    if set(gallery["image_ids"]) & set(ids) or set(gallery["sequence_ids"]) & reserved_sequences():
        raise ValueError("An evaluation reference entered the expanded gallery")
    locator.geometry_pool.shutdown()
    locator.geometry_pool = ThreadPoolExecutor(max_workers=10)

    def one(i):
        image = read(reference_path(queries["cities"][i], ids[i]))
        return locator.locate_encoded(image, queries["embeddings"][i], queries["means"][i])

    predicted = []
    try:
        with ThreadPoolExecutor(max_workers=5) as pool:
            for n, item in enumerate(pool.map(one, range(len(ids))), 1):
                predicted.append(item)
                if n % 40 == 0 or n == len(ids):
                    print(f"Second holdout: {n}/{len(ids)}", flush=True)
    finally:
        locator.geometry_pool.shutdown()
    truth = coords(queries)
    old_points = np.asarray([[float(previous[i]["latitude"]), float(previous[i]["longitude"])] for i in ids])
    points = np.asarray([[item.latitude, item.longitude] for item in predicted])
    old, new = distances(truth, old_points), distances(truth, points)
    rows = [dict(image_id=key, city=queries["cities"][i], sequence_id=queries["sequence_ids"][i],
                 spatial_block=metadata[key]["spatial_block"], latitude=truth[i, 0], longitude=truth[i, 1],
                 baseline_latitude=old_points[i, 0], baseline_longitude=old_points[i, 1],
                 baseline_city=previous[key]["predicted_city"], predicted_city=predicted[i].city,
                 predicted_latitude=points[i, 0], predicted_longitude=points[i, 1], dense_error_m=old[i],
                 final_error_m=new[i]) for i, key in enumerate(ids)]
    metrics = dict(images=len(ids), before=error_summary(old), after=error_summary(new), config=config,
                   paired_bootstrap_95=paired_intervals(rows),
                   city_before=sum(row["city"] == row["baseline_city"] for row in rows),
                   city_after=sum(row["city"] == row["predicted_city"] for row in rows),
                   rescued=int(np.count_nonzero((old > 1000) & (new <= 1000))),
                   regressed=int(np.count_nonzero((old <= 1000) & (new > 1000))))
    exported = [{("baseline_error_m" if key == "dense_error_m" else key): value for key, value in row.items()} for row in rows]
    write_rows(report / "second_holdout_predictions.csv", list(exported[0]), exported)
    (report / "second_holdout.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    with threadpool_limits(limits=1):
        benchmark()
