"""Verify that read street names improve an existing visual point before release."""
import json
from itertools import product

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from evaluation.benchmark_belarus_districts import OUT as DISTRICT_RESULTS
from evaluation.benchmark_belarus_geometry_consensus import comparison
from evaluation.benchmark_belarus_spatial_ranking import descriptors, gallery_fields, propose, quality
from evaluation.city_coverage import read_rows
from evaluation.read_belarus_street_text import DISTRICT_HOLDOUT, OUT
from evaluation.train_belarus import distances
from models.belarus_alternative_areas import AlternativeAreas, area_indices
from models.belarus_street_text import ROUTE_NUMBER, StreetGazetteer, select


def build_text(catalog, ids, positions, cities, lines):
    results = []
    for key, points, city in zip(ids, positions, cities, strict=True):
        clues = catalog[city].clues(lines[key])
        values = tuple((clue, catalog[city].distances(clue, points)) for clue in clues)
        results.append(values)
    return results


def points_on_validation():
    gallery, extra, coverage = gallery_fields()
    radius, minimum, spacing, limit = AlternativeAreas().settings
    plan, base, probes = propose("val", gallery, extra, coverage, descriptors(gallery))
    proposals = []
    for points, evidence, _ in probes[int(radius)]:
        likelihood = evidence[:, :3].mean(axis=1)
        indices = area_indices(points, likelihood, minimum, spacing, limit)
        proposals.append(points[[0, *indices]])
    # The archive's inferred city determines which streets can match the OCR.
    from evaluation.benchmark_belarus_spatial_ranking import baseline_inputs

    _, points, _, cities = baseline_inputs("val", extra, coverage)
    if not np.allclose(points, base):
        raise ValueError("Validation baseline differs from the alternative-area archive")
    return plan, cities, proposals


def points_on_holdout():
    rows = read_rows(DISTRICT_HOLDOUT)
    predictions = json.loads((DISTRICT_RESULTS / "new_predictions.json").read_text(encoding="utf-8"))["predictions"]
    if set(predictions) != {row["image_id"] for row in rows} or len(rows) != 60:
        raise ValueError("The archived visual predictions must match the 60 sealed images")
    values = [predictions[r["image_id"]] for r in rows]
    points = [np.asarray([v["base"], *v["prior_areas"]]) for v in values]
    plan = dict(image_ids=[row["image_id"] for row in rows], city=np.asarray([r["city"] for r in rows]),
                spatial_blocks=[r["spatial_block"] for r in rows],
                truth=np.asarray([(float(r["latitude"]), float(r["longitude"])) for r in rows]))
    return plan, [v["city"] for v in values], points


def picks(positions, measures, settings):
    ids = [select(s, **settings) if settings else 0 for s in measures]
    return np.asarray([p[i] for p, i in zip(positions, ids, strict=True)]), ids


def fit(plan, positions, measures):
    initial = distances(plan["truth"], np.asarray([p[0] for p in positions]))
    groups = [plan["city"] == c for c in np.unique(plan["city"])]
    best, choice = (quality(initial), 0), None
    for near, far, strict in product((140., 240., 360.), (550., 820., 1200.), (True, False)):
        settings = dict(near=near, far=far, explicit_only=strict)
        points, ids = picks(positions, measures, settings)
        error = distances(plan["truth"], points)
        score = quality(error), -sum(bool(i) for i in ids)
        if (score > best and np.median(error) <= np.median(initial)
                and all((error[m] <= 1000).sum() >= (initial[m] <= 1000).sum() for m in groups)):
            best, choice = score, settings
    return choice


def summarize(plan, cities, positions, measures, lines, settings):
    before = np.asarray([p[0] for p in positions])
    after, ids = picks(positions, measures, settings)
    report = comparison(plan, before, after)
    rows = []
    for key, city, text, choice in zip(plan["image_ids"], cities, measures, ids, strict=True):
        clues = [dict(kind=clue.kind, name=" ".join(clue.name), phrase=clue.phrase, explicit=clue.explicit,
                      distance_to_candidates_m=np.rint(meters).astype(int).tolist()) for clue, meters in text]
        routes = sorted({match.group(1) for line in lines[key] for match in ROUTE_NUMBER.finditer(line.casefold())})
        rows.append(dict(image_id=key, predicted_city=city, ocr_lines=len(lines[key]),
                         clues=clues, route_labels=routes, chosen=choice))
    report["text"] = dict(photos=len(rows), readable=sum(r["ocr_lines"] > 0 for r in rows),
                          named_candidates=sum(bool(r["clues"]) for r in rows),
                          explicit_named_candidates=sum(any(c["explicit"] for c in r["clues"]) for r in rows),
                          explicit_route_labels=sum(bool(r["route_labels"]) for r in rows))
    report["observations"] = [r for r in rows if r["clues"] or r["route_labels"]]
    return report


def main():
    torch.set_num_threads(4)
    catalog = {}
    for city in ("Minsk", "Grodno"):
        osm = json.loads((OUT / f"{city.lower()}_osm.json").read_text(encoding="utf-8"))
        catalog[city] = StreetGazetteer(osm["elements"])
    reports = {}
    settings = None
    for split, dataset in (("validation", points_on_validation), ("district_holdout", points_on_holdout)):
        plan, city, points = dataset()
        lines = json.loads((OUT / f"{split}_ocr.json").read_text(encoding="utf-8"))
        text = build_text(catalog, plan["image_ids"], points, city, lines)
        if split == "validation":
            settings = fit(plan, points, text)
            print(f"Frozen validation policy: {settings}", flush=True)
        reports[split] = summarize(plan, city, points, text, lines, settings)
        print(split, reports[split]["text"], flush=True)
    (OUT / "test.json").write_text(json.dumps(dict(settings=settings, **reports), indent=2, ensure_ascii=False),
                                  encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
