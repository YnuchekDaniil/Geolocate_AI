"""Compare unrestricted fragment retrieval on 80 separate capture series."""

import argparse
import json

import cv2
import numpy as np
import torch
from PIL import Image, ImageFile, ImageOps
from threadpoolctl import threadpool_limits

from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
from evaluation.benchmark_belarus_fragment_search import OUT, nearest
from evaluation.benchmark_belarus_geometry_consensus import comparison
from evaluation.check_belarus_minsk_reranker import MANIFEST as RANKER
from evaluation.check_belarus_spatial_cells import MANIFEST as CELLS, audit
from evaluation.city_coverage import read_rows
from evaluation.train_belarus import distances
from models.belarus_fragment_search import FragmentSearch, append_areas, offer_area
from models.belarus_v2 import normalized_mean
from models.fused_belarus_geolocator import FusedBelarusGeolocator
from utils import DATASET, ROOT

MANIFEST = DATASET / "belarus_fragment_holdout_v1/manifest.csv"


class TracedSearch(FragmentSearch):
    regions = None
    tokens = None

    def scores(self, tokens):
        return super().scores(self.tokens)

    def neighborhoods(self, *args, **kwargs):
        regions = super().neighborhoods(*args, **kwargs)
        self.regions = regions
        return regions


@torch.inference_mode()
def main(baseline_only=False):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    OUT.mkdir(exist_ok=True)
    policy = None
    if not baseline_only:
        archive = json.loads((OUT / "archived.json").read_text(encoding="utf-8"))
        policy = {key: archive[key] for key in ("alternative", "geometry", "point")}
    engine = FusedBelarusGeolocator()
    search = None if baseline_only else TracedSearch()
    rows = read_rows(MANIFEST)
    audit(rows, engine, exclusions=(CELLS, RANKER))
    engine.fragment_policy = policy
    engine.spatial_cell_settings = engine.minsk_reranker = None
    engine.geometry_area_evidence = False
    encode = engine.patch_features
    records = []
    snapshot = OUT / "fresh_baseline.json"
    prior = {} if baseline_only or not snapshot.is_file() else {
        record["image_id"]: record for record in json.loads(snapshot.read_text(encoding="utf-8"))}
    for start in range(0, len(rows), 6):
        batch, images = rows[start:start + 6], []
        for row in batch:
            with Image.open(ROOT / row["path"]) as photo:
                images.append(ImageOps.exif_transpose(photo).convert("RGB"))
        tokens = encode(images)
        for row, image, patches in zip(batch, images, tokens, strict=True):
            vlad, mean = aggregate_vlad(patches, engine.centers), normalized_mean(patches)
            if search is not None:
                search.regions, search.tokens = None, patches
            engine.fragment_search = search
            engine.patch_features = lambda _: patches[None]
            candidate = engine.locate_encoded(image, vlad, mean)
            new_point = (candidate.latitude, candidate.longitude)
            if baseline_only:
                records.append(dict(image_id=row["image_id"], point=new_point, areas=candidate.alternative_areas))
                continue
            old = candidate
            if search.regions is not None and row["image_id"] not in prior:
                engine.fragment_search = None
                old = engine.locate_encoded(image, vlad, mean)
            saved_point = prior.get(row["image_id"])
            old_point, old_areas = (saved_point["point"], saved_point["areas"]) if saved_point else (
                (old.latitude, old.longitude), old.alternative_areas)
            gps = (float(row["latitude"]), float(row["longitude"]))
            extra = [area[0] for area in (search.regions or [])[:2]]
            isolated = offer_area(old_point, tuple(old_areas), search.regions, *policy["alternative"]) if policy["alternative"] else old_areas
            expanded = append_areas(old_point, old_areas, search.regions or [])
            records.append(dict(image_id=row["image_id"], city=row["city"], block=row["spatial_block"], gps=gps,
                                before=old_point, after=new_point, before_areas=old_areas,
                                after_areas=candidate.alternative_areas,
                                before_best_m=nearest(gps, old_point, old_areas),
                                after_best_m=nearest(gps, new_point, candidate.alternative_areas),
                                alternative_best_m=nearest(gps, old_point, isolated),
                                extended_best_m=nearest(gps, old_point, expanded),
                                all_candidates_best_m=nearest(gps, old_point, (*old_areas, *extra))))
        print(f"{'Baseline' if baseline_only else 'Fresh'}: {len(records)}/{len(rows)}", flush=True)
    if baseline_only:
        snapshot.write_text(json.dumps(records, indent=2), encoding="utf-8")
        return
    plan = dict(city=np.asarray([r["city"] for r in records]), spatial_blocks=[r["block"] for r in records],
                truth=np.asarray([r["gps"] for r in records]))
    before = np.asarray([r["before"] for r in records])
    after = np.asarray([r["after"] for r in records])
    results = comparison(plan, before, after)
    for entry, old, new in zip(records, distances(plan["truth"], before), distances(plan["truth"], after), strict=True):
        entry.update(before_m=float(old), after_m=float(new))
    areas = {city: [sum(r[key] <= 1000 for r in records if city == "all" or r["city"] == city)
                    for key in ("before_best_m", "after_best_m", "alternative_best_m", "all_candidates_best_m", "extended_best_m")]
             for city in ("all", "Minsk", "Grodno")}
    results.update(area_counts=areas, policy=policy, predictions=records, photos=len(records))
    (OUT / "fresh.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Fresh: {results['before']['median_m']:.0f} -> {results['after']['median_m']:.0f} m; areas {areas}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true", help="Cache the released search without evaluating any new rules")
    args = parser.parse_args()
    with threadpool_limits(4):
        main(args.baseline)
