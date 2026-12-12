"""Evaluate balanced geometric retrieval on old failures and a final independent holdout."""

import json

import cv2
import numpy as np
import torch
from PIL import Image, ImageFile, ImageOps
from threadpoolctl import threadpool_limits

from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
from evaluation.check_belarus_dual_city import MANIFEST as DUAL, OUT as PRIOR
from evaluation.check_belarus_fragment_search import MANIFEST as FRAGMENTS
from evaluation.check_belarus_minsk_reranker import MANIFEST as RANKER
from evaluation.check_belarus_spatial_cells import MANIFEST as CELLS, audit
from evaluation.city_coverage import read_rows
from evaluation.train_belarus import distances
from evaluation.train_belarus_dual_city import summary
from models.belarus_balanced_geometry import BalancedGeometry
from models.belarus_v2 import normalized_mean
from models.fused_belarus_geolocator import FusedBelarusGeolocator
from utils import DATASET, ROOT

MANIFEST = DATASET / "belarus_release_holdout_v1/manifest.csv"
OUT = ROOT / "output/belarus_release_check"


class TracedGeometry(BalancedGeometry):
    accepted = False
    peaks = None

    def measure(self, query, candidates, pool):
        values = super().measure(query, candidates, pool)
        cities = self.gallery["cities"][candidates]
        self.peaks = {city: float(values[cities == city].max(initial=0.)) for city in ("Minsk", "Grodno")}
        return values

    def refine(self, *args):
        result = super().refine(*args)
        self.accepted = result is not None
        return result


def run(rows, engine, candidate, label):
    records = []
    for start in range(0, len(rows), 6):
        batch, images = rows[start:start + 6], []
        for row in batch:
            with Image.open(ROOT / row["path"]) as photo:
                images.append(ImageOps.exif_transpose(photo).convert("RGB"))
        for row, image, patches in zip(batch, images, engine.patch_features(images), strict=True):
            vlad = aggregate_vlad(patches, engine.centers)
            mean = normalized_mean(patches)
            candidate.accepted, candidate.peaks = False, None
            engine.balanced_geometry = candidate
            new = engine.locate_encoded(image, vlad, mean)
            old = new
            if candidate.accepted:
                engine.balanced_geometry = None
                old = engine.locate_encoded(image, vlad, mean)
            gps = (float(row["latitude"]), float(row["longitude"]))
            records.append(dict(image_id=row["image_id"], city=row["city"], gps=gps, before_city=old.city, after_city=new.city,
                                before=[old.latitude, old.longitude], after=[new.latitude, new.longitude],
                                peaks=candidate.peaks, confirmed=new.geometrically_verified))
        print(f"{label}: {len(records)}/{len(rows)}", flush=True)
    plan = dict(city=np.asarray([r["city"] for r in rows]), spatial_blocks=[r["spatial_block"] for r in rows],
                truth=np.asarray([r["gps"] for r in records]))
    before, after = (np.asarray([r[key] for r in records]) for key in ("before", "after"))
    result = summary(plan, before, after)
    for row, old, new in zip(records, distances(plan["truth"], before), distances(plan["truth"], after), strict=True):
        row.update(before_m=float(old), after_m=float(new))
    result.update(photos=len(records), predictions=records)
    (OUT / f"{label}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{label}: median {result['before']['median_m']:.0f} -> {result['after']['median_m']:.0f} m; "
          f"over 200 km {result['over_200km']}; at 1 km rescued {result['rescued']} / lost {result['lost']}", flush=True)


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    engine = FusedBelarusGeolocator()
    engine.fragment_search = engine.dual_city = engine.minsk_reranker = engine.spatial_cell_settings = None
    engine.geometry_area_evidence = False
    candidate = TracedGeometry(engine.gallery, engine.coverage_25.index)
    previous = json.loads((PRIOR / "clean_geometry_replay.json").read_text(encoding="utf-8"))["cases"]
    misses = {r["image_id"] for r in previous if r["after_m"] > 200000}
    run([row for row in read_rows(DUAL) if row["image_id"] in misses], engine, candidate, "remaining_nine")
    rows = read_rows(MANIFEST)
    audit(rows, engine, exclusions=(CELLS, RANKER, FRAGMENTS, DUAL))
    run(rows, engine, candidate, "fresh")


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
