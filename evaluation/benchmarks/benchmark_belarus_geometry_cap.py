"""Check which verified points the distance cap currently discards."""
import json

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from evaluation.benchmark_belarus_geometry_consensus import comparison
from evaluation.benchmark_belarus_spatial_ranking import baseline_inputs, gallery_fields
from evaluation.benchmark_street_gaps import geometry, load_inputs
from evaluation.train_belarus import distances
from utils import ROOT

OUTPUT = ROOT / "output/belarus_geometry_cap"


def audit(split, extra, coverage):
    plan, base, _, _ = baseline_inputs(split, extra, coverage)
    sample = load_inputs(split)
    ids = [row["image_id"] for row, _ in sample["rows"]]
    if not np.array_equal(ids, plan["image_ids"]):
        raise ValueError("Geometry archive does not match the baseline split")
    selected = geometry(sample, split, True)
    index = sample["index"]
    cap = sample["state"]["cap"]
    changed = base.copy()
    corroborated = base.copy()
    cases = []
    for i, proposal in enumerate(selected):
        if proposal is None:
            continue
        city, point, rows = proposal
        old = sample["rows"][i][1]
        move = distances(np.asarray([old.old_point]), np.asarray([point]))[0]
        if old.city != city or move <= cap or distances(base[i:i + 1], np.asarray([old.old_point]))[0] > 4:
            continue
        matches = len(set(index["sequence_ids"][rows]))
        changed[i] = point
        if matches >= 2:
            corroborated[i] = point
        errors = distances(np.broadcast_to(plan["truth"][i], (2, 2)), np.asarray([base[i], point]))
        cases.append(dict(image_id=ids[i], city=str(city), matches=matches, move_m=float(move),
                          before_m=float(errors[0]), verified_m=float(errors[1])))
    return dict(cap_m=cap, all_verified=comparison(plan, base, changed),
                corroborated=comparison(plan, base, corroborated), cases=cases)


def main():
    torch.set_num_threads(4)
    _, extra, coverage = gallery_fields()
    result = {}
    for split in ("val", "test"):
        result[split] = audit(split, extra, coverage)
        report = result[split]["all_verified"]
        print(f"{split}: {len(result[split]['cases'])} discarded positions, "
              f"{report['rescued']} within-1km recoveries and {report['lost']} losses", flush=True)
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
