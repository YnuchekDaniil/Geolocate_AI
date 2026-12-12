import argparse
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from dotenv import dotenv_values
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from evaluation.city_coverage import CITIES, attach_grid, available_rows, projected_boundary, read_rows, reserved_sequences, write_rows
from evaluation.expand_belarus import download
from evaluation.finetune_belarus import coordinates_in_meters
from evaluation.repeat_drives import FIELDS, LOG as PREVIOUS_LOG, PLAN as PREVIOUS_PLAN, load_catalog, reserved_images
from evaluation.train_repeat_drives import combined_gallery
from utils import DATASET, ROOT

WORK = DATASET / "belarus_street_gaps_v1"
REPORT = ROOT / "output" / "belarus_street_gaps"
PLAN = WORK / "plan.csv"
LOG = WORK / "downloads.csv"
GOALS = {"Minsk": 1400, "Grodno": 900}


def points(rows):
    return np.column_stack(((rows["latitude"].to_numpy() - 53.8) * 111195,
                            (rows["longitude"].to_numpy() - 25) * 65700))


def select(index, city, candidates):
    ref_rows = np.flatnonzero(index["cities"] == city)
    tree = cKDTree(coordinates_in_meters(index)[ref_rows])
    position = points(candidates)
    distance, anchor = tree.query(position)
    mask = (distance >= 25) & (distance <= 480)
    mask &= candidates["sequence_id"].to_numpy() != index["sequence_ids"][ref_rows[anchor]]
    candidates = candidates.loc[mask].copy()
    distance, anchor, position = distance[mask], anchor[mask], position[mask]
    candidates["anchor_id"] = index["image_ids"][ref_rows[anchor]]
    candidates["anchor_distance_m"] = np.round(distance, 1)
    cells = np.floor(position / 125).astype(int)
    candidates["street_patch"] = [f"{x}_{y}" for x, y in cells]
    population = tree.query_ball_point(position, 115, return_length=True)
    # Favor streets with little coverage while keeping them connected to the existing catalog.
    candidates["priority"] = (1 / (1 + population) + 0.25 * np.exp(-((distance - 100) / 130) ** 2))
    candidates = candidates.sort_values(["priority", "image_id"], ascending=[False, True], kind="stable")
    candidates = candidates.drop_duplicates(["street_patch", "sequence_id"])
    groups = {cell: group.to_dict("records") for cell, group in candidates.groupby("street_patch", sort=False)}
    result, passages, covered = [], Counter(), Counter()
    anchors = {}
    for phase in ("breadth", "match", "breadth", "match"):
        if phase == "breadth":
            target = int(0.7 * GOALS[city]) if not result else GOALS[city]
        else:
            target = GOALS[city]
        for patch, options in groups.items():
            if (phase == "match") != (patch in anchors):
                continue
            picked = [item for item in options if covered[patch, item["sequence_id"]] == 0
                      and passages[item["sequence_id"]] < 22]
            if not picked:
                continue
            if phase == "match":
                original = anchors[patch]
                def closest(item):
                    return np.hypot((item["latitude"] - original["latitude"]) * 111195,
                                    (item["longitude"] - original["longitude"]) * 65700)
                picked = [item for item in picked if closest(item) <= 58]
                if not picked:
                    continue
                picked.sort(key=closest)
            row = dict(picked[0])
            row["path"] = (WORK / "photos" / city.lower() / f"{row['image_id']}.jpg").relative_to(ROOT).as_posix()
            if phase == "breadth":
                anchors[patch] = row
            result.append(row)
            passages[row["sequence_id"]] += 1
            covered[patch, row["sequence_id"]] += 1
            if len(result) >= target:
                break
        if len(result) >= GOALS[city]:
            break
    return result


def plan():
    index, _, _ = combined_gallery()
    held, known = reserved_sequences(), reserved_images() | set(index["image_ids"])
    known.update(row["image_id"] for row in available_rows())
    known.update(row["image_id"] for row in read_rows(PREVIOUS_PLAN))
    if PREVIOUS_LOG.is_file():
        known.update(row["image_id"] for row in read_rows(PREVIOUS_LOG))
    result, summary = [], {}
    for city in CITIES:
        catalog = load_catalog(city)
        available = catalog.loc[~catalog["image_id"].isin(known) & ~catalog["sequence_id"].isin(held)]
        boundary, transformer = projected_boundary(city)
        rows = select(index, city, attach_grid(available, city, boundary, transformer))
        result.extend(rows)
        summary[city] = dict(planned=len(rows), street_patches=len({r["street_patch"] for r in rows}),
                             sequences=len({r["sequence_id"] for r in rows}))
    if len(result) != len({row["image_id"] for row in result}):
        raise ValueError("Duplicate Mapillary IDs")
    write_rows(PLAN, (*FIELDS, "street_patch"), result)
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "plan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


def fetch():
    token = os.environ.get("MAPILLARY_ACCESS_TOKEN") or dotenv_values(ROOT / ".env").get("MAPILLARY_ACCESS_TOKEN")
    if not token:
        raise RuntimeError("Mapillary access token missing")
    items = read_rows(PLAN)
    held, ids = reserved_sequences(), reserved_images()
    if any(r["image_id"] in ids or r["sequence_id"] in held for r in items):
        raise ValueError("A held-out image or capture sequence appears in the plan")
    prior = {r["image_id"]: r for r in read_rows(LOG)} if LOG.is_file() else {}
    for city in CITIES:
        (WORK / "photos" / city.lower()).mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with ThreadPoolExecutor(max_workers=10) as pool:
        for n, (row, status) in enumerate(zip(items, pool.map(lambda r: download(r, token, ROOT / r["path"]), items),
                                              strict=True), 1):
            prior[row["image_id"]] = dict(image_id=row["image_id"], status=status, city=row["city"])
            counts[status] += 1
            if n % 100 == 0 or n == len(items):
                write_rows(LOG, ("image_id", "city", "status"), prior.values())
                print(f"{n}/{len(items)}: {dict(counts)}", flush=True)
    if not (counts["downloaded"] or counts["existing"]):
        raise ValueError("No street-gap photos were available")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("plan", "download"))
    args = p.parse_args()
    with threadpool_limits(limits=3):
        (plan if args.stage == "plan" else fetch)()
