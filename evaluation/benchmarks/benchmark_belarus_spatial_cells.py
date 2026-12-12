"""Calibrate spatially diverse retrieval before testing on separate drives."""

import json
from itertools import product

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from evaluation.benchmark_belarus_extended_words import recovered_baseline
from evaluation.benchmark_belarus_geometry_consensus import comparison
from evaluation.benchmark_belarus_spatial_ranking import baseline_inputs, descriptors, gallery_fields, gallery_scores
from evaluation.train_belarus import distances
from models.belarus_spatial_cells import proposal, spatial_modes, spatial_shortlist
from models.dense_belarus import nearby_candidates
from utils import ROOT

OUT = ROOT / "output/belarus_spatial_cells"
RADII = (350, 650, 950)
OPTIONS = tuple(product(RADII, (0., .003, .008), (1500, 4000, 10000), (.12, .25, .4, .55)))


def archive(split, gallery, coverage, settings, assets):
    plan, base, extra_scores, guesses = baseline_inputs(split, coverage, settings)
    base = recovered_baseline(split, plan["image_ids"], base)
    late = json.loads((ROOT / "output/belarus_dense_geometry_recheck/late_geometry_live.json").read_text())
    ids = list(plan["image_ids"])
    for row in late[split]:
        candidate = row["candidate"]
        base[ids.index(row["image_id"])] = candidate["latitude"], candidate["longitude"]
    evaluated = np.broadcast_to(base, (len(OPTIONS), *base.shape)).copy()
    coords = [np.column_stack((x["latitudes"], x["longitudes"])) for x in (gallery, coverage)]
    baseline_error = distances(plan["truth"], base)
    diagnostic = []
    for offset, dino, salad in gallery_scores(split, plan, gallery, coverage, assets):
        for j in range(len(dino)):
            i = offset + j
            if guesses[i] != "Minsk" or plan["paused"][i]:
                continue
            sources = ((gallery, coords[0], dino[j]), (gallery, coords[0], salad[j]),
                       (coverage, coords[1], extra_scores[i]))
            if baseline_error[i] > 1000 and plan["city"][i] == "Minsk":
                record = {"image_id": str(ids[i])}
                for name, (idx, pts, scores) in zip(("dino", "salad", "coverage"), sources, strict=True):
                    error = distances(np.broadcast_to(plan["truth"][i], pts.shape), pts)
                    raw = np.flatnonzero(idx["cities"] == "Minsk")
                    raw = raw[np.argsort(-scores[raw], kind="stable")[:40]]
                    old = nearby_candidates(idx, scores, idx["cities"] == "Minsk")
                    new = spatial_shortlist(idx, pts, scores, "Minsk")
                    old_40 = spatial_shortlist(idx, pts, scores, "Minsk", limit=40)
                    record[name] = dict(raw=float(error[raw].min()), live=float(error[old].min()),
                                        spatial_40=float(error[old_40].min()), spatial_70=float(error[new].min()))
                diagnostic.append(record)
            modes = spatial_modes(base[i], "Minsk", sources, RADII)
            configurations = {}
            for k, (radius, agreement, cap, gate) in enumerate(OPTIONS):
                key = radius, agreement, cap
                if key not in configurations:
                    configurations[key] = proposal(modes[radius], agreement, cap)
                point, gain = configurations[key]
                if gain >= gate:
                    evaluated[k, i] = point
        if (offset // 40) % 4 == 0:
            print(f"{split}: {offset + len(dino)}/{len(base)}", flush=True)
    return plan, base, evaluated, diagnostic


def select(plan, base, variants):
    before = distances(plan["truth"], base)
    minsk = plan["city"] == "Minsk"
    grodno = ~minsk
    best = None
    winner = None
    for k, point in enumerate(variants):
        after = distances(plan["truth"], point)
        gain = int((after[minsk] <= 1000).sum() - (before[minsk] <= 1000).sum())
        loss_grodno = (before[grodno] <= 1000).sum() - (after[grodno] <= 1000).sum()
        if gain <= 0 or loss_grodno > 0 or np.median(after) > np.median(before):
            continue
        quality = (gain, -np.median(after[minsk]), -np.median(after), -int(np.any(base != point, axis=1).sum()))
        if best is None or quality > best:
            winner, best = k, quality
    return winner


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    gallery, coverage, config = gallery_fields()
    assets = descriptors(gallery)
    result = {}
    winner = None
    for split in ("val", "test"):
        plan, base, variants, diagnostic = archive(split, gallery, coverage, config, assets)
        if split == "val":
            winner = select(plan, base, variants)
            result["settings"] = OPTIONS[winner] if winner is not None else None
            print(f"Frozen settings: {result['settings']}", flush=True)
        report = comparison(plan, base, variants[winner] if winner is not None else base)
        report["diagnostic"] = diagnostic
        result[split] = report
        print(f"{split}: rescued {report['rescued']}; lost {report['lost']}; "
              f"median {report['before']['median_m']:.0f} -> {report['after']['median_m']:.0f}", flush=True)
    (OUT / "archived.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
