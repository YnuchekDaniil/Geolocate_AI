"""Run paired single-image inference on 80 unaffected capture series."""

import json

import cv2
import numpy as np
import torch
from PIL import Image, ImageFile, ImageOps
from threadpoolctl import threadpool_limits

from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
from evaluation.benchmark_belarus_geometry_consensus import comparison
from evaluation.check_belarus_spatial_cells import MANIFEST as PRIOR, audit
from evaluation.city_coverage import read_rows
from evaluation.train_belarus import distances
from evaluation.train_belarus_minsk_reranker import OUT
from models.belarus_minsk_reranker import MinskReranker
from models.belarus_v2 import normalized_mean
from models.fused_belarus_geolocator import FusedBelarusGeolocator
from utils import DATASET, ROOT

MANIFEST = DATASET / "belarus_minsk_reranking_holdout_v1/manifest.csv"


class TracedReranker(MinskReranker):
    changed = False

    def refine(self, *args):
        point = super().refine(*args)
        self.changed = point is not None
        return point


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    experiment = json.loads((OUT / "archived.json").read_text(encoding="utf-8"))
    checker = TracedReranker() if experiment["settings"] else None
    rows = read_rows(MANIFEST)
    engine = FusedBelarusGeolocator()
    engine.spatial_cell_settings = None
    audit(rows, engine, exclusions=(PRIOR,))
    records = []
    for start in range(0, len(rows), 6):
        group, photos = rows[start:start + 6], []
        for row in group:
            with Image.open(ROOT / row["path"]) as opened:
                photos.append(ImageOps.exif_transpose(opened).convert("RGB"))
        for row, photo, patches in zip(group, photos, engine.patch_features(photos), strict=True):
            vlad = aggregate_vlad(patches, engine.centers)
            mean = normalized_mean(patches)
            engine.minsk_reranker = checker
            if checker:
                checker.changed = False
            current = engine.locate_encoded(photo, vlad, mean)
            previous = current
            if checker and checker.changed:
                engine.minsk_reranker = None
                previous = engine.locate_encoded(photo, vlad, mean)
            records.append(dict(image_id=row["image_id"], sequence_id=row["sequence_id"], city=row["city"],
                                before=[previous.latitude, previous.longitude], after=[current.latitude, current.longitude],
                                before_city=previous.city, after_city=current.city))
        print(f"Fresh: {len(records)}/{len(rows)}", flush=True)
    plan = dict(city=np.asarray([r["city"] for r in rows]), spatial_blocks=[r["spatial_block"] for r in rows],
                truth=np.asarray([(float(r["latitude"]), float(r["longitude"])) for r in rows]))
    before = np.asarray([r["before"] for r in records])
    after = np.asarray([r["after"] for r in records])
    result = comparison(plan, before, after)
    for row, truth, old, new in zip(records, plan["truth"], distances(plan["truth"], before),
                                    distances(plan["truth"], after), strict=True):
        row.update(gps=truth.tolist(), before_m=float(old), after_m=float(new))
    result.update(settings=experiment["settings"], photos=len(records), predictions=records)
    (OUT / "fresh.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Fresh: rescued {result['rescued']}; lost {result['lost']}; "
          f"median {result['before']['median_m']:.0f} -> {result['after']['median_m']:.0f} m", flush=True)


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
