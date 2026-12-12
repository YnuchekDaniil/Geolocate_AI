"""Find alternate camera directions for the reviewed Minsk validation failures."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
from dotenv import dotenv_values
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from evaluation.benchmark_belarus_district_pairwise import NEW, OUT
from evaluation.benchmark_belarus_districts import MANIFEST as DISTRICTS
from evaluation.city_coverage import read_rows, reserved_sequences
from evaluation.collect_belarus_final_holdout import MANIFEST as PRIOR
from evaluation.collect_belarus_sequences import MANIFEST as SEQUENCES, gallery_fields
from evaluation.expand_belarus import download
from evaluation.patch_consensus_belarus import saved
from evaluation.train_belarus import distances
from models.belarus_geometry import geometric_evidence, local_features
from utils import DATASET, ROOT

PHOTOS = DATASET / "minsk_targeted_views_v1" / "photos"


def angle(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def inventory(plan, anchors):
    source = ROOT / "data/coverage/images_minsk_v3_full.csv"
    columns = ("image_id", "sequence_id", "city", "latitude", "longitude", "is_pano", "compass_angle")
    frame = pd.read_csv(source, usecols=columns, dtype={"image_id": str, "sequence_id": str})
    frame = frame.dropna(subset=["image_id", "sequence_id", "latitude", "longitude"])
    headings = frame.drop_duplicates("image_id").set_index("image_id")["compass_angle"]
    ids, drives = gallery_fields()
    drives.update(reserved_sequences())
    paths = (PRIOR, DISTRICTS, NEW, SEQUENCES)
    heldout = [row for path in paths for row in read_rows(path)]
    ids.update(row["image_id"] for row in heldout)
    drives.update(row["sequence_id"] for row in heldout)
    frame = frame.loc[~frame["is_pano"] & ~frame["image_id"].isin(ids) & ~frame["sequence_id"].isin(drives)]
    points = frame[["latitude", "longitude"]].to_numpy()
    compass = frame["compass_angle"].to_numpy()
    proposed = {}
    for i in anchors:
        key = str(plan["image_ids"][i])
        target = plan["truth"][i]
        meters = distances(np.broadcast_to(target, points.shape), points)
        bearing = headings.get(key, np.nan)
        gap = angle(compass, bearing)
        near = np.flatnonzero(meters <= 85)
        priority = meters[near] + np.where(np.isfinite(gap[near]), gap[near] * 1.25, 115)
        local = frame.iloc[near[np.argsort(priority, kind="stable")]].drop_duplicates("sequence_id").head(12)
        rows = []
        for item, distance, delta in zip(local.to_dict("records"), meters[frame.index.get_indexer(local.index)],
                                         gap[frame.index.get_indexer(local.index)], strict=True):
            rows.append(dict(image_id=item["image_id"], sequence_id=item["sequence_id"], city=item["city"],
                             meters=float(distance), heading_gap=float(delta) if np.isfinite(delta) else None))
        proposed[key] = rows
    return proposed


def extract(path):
    with Image.open(path) as image:
        return local_features(ImageOps.exif_transpose(image), bottom_margin=.06)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    plan = saved("val")
    audit = json.loads((OUT / "review_decisions.json").read_text(encoding="utf-8"))
    anchors = audit["rejected_anchors"]
    target = OUT / "targeted_plan.json"
    proposed = json.loads(target.read_text(encoding="utf-8")) if args.download and target.is_file() else {}
    if set(proposed) != {str(plan["image_ids"][i]) for i in anchors}:
        proposed = inventory(plan, anchors)
        target.write_text(json.dumps(proposed, indent=2), encoding="utf-8")
    print(f"Found candidate views for {sum(bool(v) for v in proposed.values())}/{len(proposed)} locations", flush=True)
    if not args.download:
        return
    token = dotenv_values(ROOT / ".env").get("MAPILLARY_ACCESS_TOKEN")
    if not token:
        raise RuntimeError("The Mapillary token is unavailable")
    PHOTOS.mkdir(parents=True, exist_ok=True)
    results = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i in anchors:
            id_ = str(plan["image_ids"][i])
            rows = proposed[id_]
            verified = extract(ROOT / plan["query_paths"][i])

            def measure(row):
                path = PHOTOS / f"{row['image_id']}.jpg"
                if not path.is_file():
                    download(row, token, output=path)
                if not path.is_file():
                    return None
                score = geometric_evidence(verified, extract(path), include_weak=False, use_blas=True)[0]
                return dict(**row, path=path.relative_to(ROOT).as_posix(), sift=float(score))

            observations = []
            cursor = 0
            while len(observations) < 3 and cursor < len(rows):
                group = rows[cursor:cursor + 3 - len(observations)]
                observations.extend(r for r in pool.map(measure, group) if r is not None)
                cursor += len(group)
            results[id_] = observations
    metrics = dict(locations=len(results), photos=sum(map(len, results.values())),
                   locations_with_geometry=sum(any(r["sift"] >= 12 for r in v) for v in results.values()))
    (OUT / "targeted_audit.json").write_text(json.dumps(dict(metrics=metrics, observations=results), indent=2),
                                            encoding="utf-8")
    print(metrics, flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
