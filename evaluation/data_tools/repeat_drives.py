import argparse
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from dotenv import dotenv_values
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from evaluation.city_coverage import ATTEMPTS, ARCHIVE, CITIES, FRESH_TEST_SAMPLE, attach_grid, available_rows, projected_boundary, read_rows, reserved_sequences, write_rows
from evaluation.expand_belarus import download
from evaluation.finetune_belarus import coordinates_in_meters
from evaluation.mine_geometric_pairs import PAIRS, confirmed, index_and_teacher
from evaluation.train_belarus import distances
from evaluation.train_belarus_reranker import records
from utils import DATASET, ROOT

WORK = DATASET / "belarus_repeat_drives_v1"
REPORT = ROOT / "output" / "belarus_repeat_drives"
PLAN = WORK / "plan.csv"
LOG = WORK / "download_results.csv"
GOALS = {"Grodno": 1800, "Minsk": 1300}
FIELDS = ("image_id", "sequence_id", "city", "latitude", "longitude", "grid_cell_1km", "spatial_block", "path",
          "anchor_id", "anchor_distance_m", "heading_difference", "anchor_prior_error_m")


def angular_difference(first, second):
    return abs((first - second + 180) % 360 - 180)


def reserved_images():
    splits = DATASET / "spatial_splits_v2"
    return {row["image_id"] for path in (splits / "val.csv", splits / "test.csv", FRESH_TEST_SAMPLE)
            if path.is_file() for row in read_rows(path)}


def load_catalog(city):
    keys = ["image_id", "sequence_id", "longitude", "latitude", "is_pano", "compass_angle", "captured_at_ms"]
    source = ROOT / "data" / "coverage" / f"images_{city.lower()}_v3_full.csv"
    regular = pd.read_csv(source, usecols=keys, dtype={"image_id": str, "sequence_id": str})
    extra = pd.read_csv(ARCHIVE / "catalog_refresh.csv", dtype={"image_id": str, "sequence_id": str})
    updated = extra.loc[extra["city"] == city].drop(columns="city")
    data = pd.concat((regular, updated), ignore_index=True).dropna(subset=["image_id", "sequence_id", "latitude", "longitude"])
    flat = data.loc[~data["is_pano"].astype(str).str.lower().isin(["true", "1"])].drop_duplicates("image_id")
    return flat


def anchor_weights(index):
    with np.load(PAIRS, allow_pickle=False) as archive:
        pairs = archive["pairs"][confirmed(archive["evidence"])]
    degree = np.bincount(pairs.ravel(), minlength=len(index["image_ids"]))
    errors = {}
    for row, query in records("train"):
        truth = np.asarray([[float(row["latitude"]), float(row["longitude"])]])
        errors[row["image_id"]] = float(distances(truth, query.old_point[None, :])[0])
    return degree, np.asarray([errors.get(key, np.nan) for key in index["image_ids"]])


def select(city, index, catalog, known, held, degree, error):
    boundary, transform = projected_boundary(city)
    headings = catalog.set_index("image_id")["compass_angle"].to_dict()
    candidates = attach_grid(catalog.loc[~catalog["image_id"].isin(known) & ~catalog["sequence_id"].isin(held)].copy(),
                             city, boundary, transform)
    candidates = candidates.sort_values("image_id").reset_index(drop=True)
    if candidates.empty:
        return []
    anchor = np.flatnonzero(index["cities"] == city)
    xy = coordinates_in_meters(index)
    cx = (candidates["latitude"].to_numpy() - 53.8) * 111195
    cy = (candidates["longitude"].to_numpy() - 25) * 65700
    points = np.column_stack((cx, cy))
    tree = cKDTree(points)
    search = tree.query_ball_point(xy[anchor], 96)
    sequence = candidates["sequence_id"].to_numpy()
    angle = candidates["compass_angle"].to_numpy(dtype=float)
    order = sorted(range(len(anchor)), key=lambda pos: (
        degree[anchor[pos]] > 0, not (np.isfinite(error[anchor[pos]]) and error[anchor[pos]] >= 750),
        -min(np.nan_to_num(error[anchor[pos]]), 10000), str(index["image_ids"][anchor[pos]]),
    ))
    eligible = []
    for k in order:
        i, options = anchor[k], np.asarray(search[k], dtype=int)
        near = np.linalg.norm(points[options] - xy[i], axis=1)
        keep = (sequence[options] != index["sequence_ids"][i]) & (near >= 5)
        options, near = options[keep], near[keep]
        if not len(options):
            continue
        heading = angular_difference(angle[options], headings.get(index["image_ids"][i], np.nan))
        eligible.append((i, options, near, heading))
    output, used, passages, per_site = [], set(), Counter(), Counter()
    covered = Counter()
    for pass_id in range(4):
        for i, options, near, heading in eligible:
            patch = tuple(np.floor(xy[i] / 85).astype(int))
            if covered[patch] >= (pass_id + 1) * 2:
                continue
            angle_penalty = np.where(np.isfinite(heading),
                                     abs(heading - (20 if pass_id % 2 == 0 else 55)) / 5, 12)
            cost = near + angle_penalty
            for j in np.argsort(cost, kind="stable"):
                pos = options[j]
                seq = sequence[pos]
                if pos in used or passages[seq] >= 20 or per_site[i, seq]:
                    continue
                row = candidates.iloc[pos].to_dict()
                path = WORK / "photos" / city.lower() / f"{row['image_id']}.jpg"
                output.append(dict(row, path=path.relative_to(ROOT).as_posix(), anchor_id=index["image_ids"][i],
                                   anchor_distance_m=round(float(near[j]), 1),
                                   heading_difference=round(float(heading[j]), 1) if np.isfinite(heading[j]) else "",
                                   anchor_prior_error_m=round(float(error[i]), 1) if np.isfinite(error[i]) else ""))
                used.add(pos)
                passages[seq] += 1
                per_site[i, seq] += 1
                covered[patch] += 1
                break
            if len(output) == GOALS[city]:
                return output
    return output


def plan():
    WORK.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    index, _ = index_and_teacher()
    degree, error = anchor_weights(index)
    held = reserved_sequences()
    permanent = {"metadata HTTP 400", "metadata HTTP 404", "identity mismatch", "thumbnail unavailable"}
    known = {row["image_id"] for row in available_rows()} | set(index["image_ids"]) | reserved_images()
    known.update(row["image_id"] for row in read_rows(ATTEMPTS) if row["status"] in permanent)
    rows = []
    info = {}
    for city in reversed(CITIES):
        selected = select(city, index, load_catalog(city), known, held, degree, error)
        rows.extend(selected)
        info[city] = dict(planned=len(selected), passages=len({r["sequence_id"] for r in selected}),
                          cells=len({r["grid_cell_1km"] for r in selected}), anchors=len({r["anchor_id"] for r in selected}))
    if len({row["image_id"] for row in rows}) != len(rows) or any(row["sequence_id"] in held for row in rows):
        raise ValueError("A duplicate image or held-out sequence was selected")
    write_rows(PLAN, FIELDS, rows)
    (REPORT / "plan.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info), flush=True)


def fetch(limit=None):
    token = os.environ.get("MAPILLARY_ACCESS_TOKEN") or dotenv_values(ROOT / ".env").get("MAPILLARY_ACCESS_TOKEN")
    if not token:
        raise RuntimeError("Mapillary access token missing")
    rows = [row for row in read_rows(PLAN) if not (ROOT / row["path"]).is_file()]
    held = reserved_sequences()
    held_images = reserved_images()
    if any(row["sequence_id"] in held or row["image_id"] in held_images for row in rows):
        raise ValueError("Plan contains a reserved image or series")
    if limit:
        rows = rows[:limit]
    for city in CITIES:
        (WORK / "photos" / city.lower()).mkdir(parents=True, exist_ok=True)
    prior = {row["image_id"]: row for row in read_rows(LOG)} if LOG.is_file() else {}
    counts = Counter()
    with ThreadPoolExecutor(max_workers=10) as pool:
        for i, (row, state) in enumerate(zip(rows, pool.map(lambda r: download(r, token, ROOT / r["path"]), rows), strict=True), 1):
            counts[state] += 1
            prior[row["image_id"]] = {"image_id": row["image_id"], "city": row["city"], "status": state}
            if i % 100 == 0 or i == len(rows):
                write_rows(LOG, ("image_id", "city", "status"), prior.values())
                print(f"{i}/{len(rows)}: {dict(counts)}", flush=True)
    if rows and not counts["downloaded"] and not counts["existing"]:
        raise RuntimeError(f"No images downloaded. Status counts: {dict(counts)}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("plan", "download"))
    cli.add_argument("--limit", type=int)
    args = cli.parse_args()
    with threadpool_limits(limits=3):
        plan() if args.stage == "plan" else fetch(args.limit)
