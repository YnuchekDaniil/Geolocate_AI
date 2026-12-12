"""Run paired single-image geolocation on independent capture series."""

import json

import cv2
import numpy as np
import torch
from PIL import Image, ImageFile, ImageOps
from threadpoolctl import threadpool_limits

from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
from evaluation.check_belarus_fragment_search import MANIFEST as FRAGMENTS
from evaluation.check_belarus_minsk_reranker import MANIFEST as RANKER
from evaluation.check_belarus_spatial_cells import MANIFEST as CELLS, audit
from evaluation.city_coverage import read_rows
from evaluation.train_belarus import distances
from evaluation.train_belarus_dual_city import OUT, summary
from models.belarus_dual_city import DualCity, SCHEMA
from models.belarus_fragment_search import FragmentSearch
from models.belarus_v2 import normalized_mean
from models.fused_belarus_geolocator import FusedBelarusGeolocator
from utils import DATASET, ROOT

MANIFEST = DATASET / "belarus_dual_city_holdout_v1/manifest.csv"


class TracedDualCity(DualCity):
    switched = False

    def refine(self, *args):
        proposal = super().refine(*args)
        self.switched = proposal is not None
        return proposal


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    experiment = json.loads((OUT / "archived.json").read_text(encoding="utf-8"))
    if experiment["schema"] != SCHEMA:
        raise ValueError("The archived model uses a different feature schema")
    candidate = TracedDualCity() if experiment["settings"] else None
    engine = FusedBelarusGeolocator()
    engine.dual_city_fragments = FragmentSearch() if candidate else None
    engine.fragment_search = engine.minsk_reranker = engine.spatial_cell_settings = None
    engine.geometry_area_evidence = False
    rows = read_rows(MANIFEST)
    audit(rows, engine, exclusions=(CELLS, RANKER, FRAGMENTS))
    records = []
    encode = engine.patch_features
    for start in range(0, len(rows), 6):
        group, photos = rows[start:start + 6], []
        for row in group:
            with Image.open(ROOT / row["path"]) as opened:
                photos.append(ImageOps.exif_transpose(opened).convert("RGB"))
        for row, photo, patches in zip(group, photos, encode(photos), strict=True):
            vlad = aggregate_vlad(patches, engine.centers)
            mean = normalized_mean(patches)
            engine.dual_city = candidate
            engine.patch_features = lambda _: patches[None]
            if candidate:
                candidate.switched = False
            new = engine.locate_encoded(photo, vlad, mean)
            old = new
            if candidate and candidate.switched:
                engine.dual_city = None
                old = engine.locate_encoded(photo, vlad, mean)
            gps = (float(row["latitude"]), float(row["longitude"]))
            records.append(dict(image_id=row["image_id"], sequence_id=row["sequence_id"], city=row["city"], gps=gps,
                                before=[old.latitude, old.longitude], after=[new.latitude, new.longitude],
                                before_city=old.city, after_city=new.city))
        print(f"Fresh: {len(records)}/{len(rows)}", flush=True)
    plan = dict(city=np.asarray([r["city"] for r in rows]), spatial_blocks=[r["spatial_block"] for r in rows],
                truth=np.asarray([r["gps"] for r in records]))
    old = np.asarray([r["before"] for r in records])
    new = np.asarray([r["after"] for r in records])
    result = summary(plan, old, new)
    for row, before, after in zip(records, distances(plan["truth"], old), distances(plan["truth"], new), strict=True):
        row.update(before_m=float(before), after_m=float(after))
    city_correct = [sum(r["city"] == r[f"{phase}_city"] for r in records) for phase in ("before", "after")]
    result.update(settings=experiment["settings"], photos=len(records), city_correct=city_correct, predictions=records)
    (OUT / "fresh.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Fresh: {result['before']['median_m']:.0f} -> {result['after']['median_m']:.0f} m; "
          f"over 200 km: {result['over_200km']}; 1 km: {result['rescued']} rescued / {result['lost']} lost", flush=True)


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
