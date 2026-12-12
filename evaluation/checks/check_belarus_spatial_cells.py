"""Compare the frozen search rule on independent new street series."""

import hashlib
import json
from collections import Counter
from unittest.mock import patch

import cv2
import numpy as np
import torch
from PIL import Image, ImageFile, ImageOps
from threadpoolctl import threadpool_limits

from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
from evaluation.benchmark_belarus_extended_words import DISTRICT_HOLDOUT, FRESH, PAIRWISE_HOLDOUT, PRIOR_HOLDOUT
from evaluation.benchmark_belarus_geometry_consensus import comparison
from evaluation.benchmark_belarus_spatial_cells import OUT
from evaluation.city_coverage import read_rows
from evaluation.patch_consensus_belarus import saved
from models.belarus_spatial_cells import refine
from models.belarus_v2 import normalized_mean
from models.fused_belarus_geolocator import FusedBelarusGeolocator
from utils import DATASET, ROOT

MANIFEST = DATASET / "belarus_minsk_search_holdout_v1/manifest.csv"


def signature(row):
    with (ROOT / row["path"]).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def audit(rows, engine, exclusions=()):
    if Counter(row["city"] for row in rows) != {"Minsk": 40, "Grodno": 40}:
        raise ValueError("The holdout must contain 40 photographs from each city")
    older = [r for source in (PRIOR_HOLDOUT, DISTRICT_HOLDOUT, PAIRWISE_HOLDOUT, FRESH, *exclusions)
             for r in read_rows(source)]
    plans = [saved(split) for split in ("val", "test")]
    for key in ("image_id", "sequence_id"):
        reserved = {r[key] for r in older}
        for index in (engine.gallery, engine.coverage_25.index, *plans):
            reserved.update(index[key + "s"])
        current = {r[key] for r in rows}
        if len(current) != len(rows) or reserved.intersection(current):
            raise ValueError(f"Holdout contains a repeated {key}")
    digests = {signature(row) for row in rows}
    if len(digests) != len(rows) or any(signature(row) in digests for row in older):
        raise ValueError("Holdout contains identical image files")


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    archive = json.loads((OUT / "archived.json").read_text(encoding="utf-8"))
    settings = archive["settings"]
    rows = read_rows(MANIFEST)
    engine = FusedBelarusGeolocator()
    audit(rows, engine)
    records = []
    changed = False

    def trace(*args, **kwargs):
        nonlocal changed
        revised = refine(*args, **kwargs)
        changed = revised is not None
        return revised

    with patch("models.belarus_spatial_cells.refine", trace):
        for start in range(0, len(rows), 6):
            batch, photos = rows[start:start + 6], []
            for row in batch:
                with Image.open(ROOT / row["path"]) as opened:
                    photos.append(ImageOps.exif_transpose(opened).convert("RGB"))
            for row, photo, patches in zip(batch, photos, engine.patch_features(photos), strict=True):
                vlad = aggregate_vlad(patches, engine.centers)
                mean = normalized_mean(patches)
                engine.spatial_cell_settings = settings
                changed = False
                candidate = engine.locate_encoded(photo, vlad, mean)
                old = candidate
                if changed:
                    engine.spatial_cell_settings = None
                    old = engine.locate_encoded(photo, vlad, mean)
                records.append(dict(image_id=row["image_id"], city=row["city"],
                                    before=(old.latitude, old.longitude), after=(candidate.latitude, candidate.longitude)))
            print(f"Fresh: {len(records)}/{len(rows)}", flush=True)
    plan = dict(city=np.asarray([r["city"] for r in rows]), spatial_blocks=[r["spatial_block"] for r in rows],
                truth=np.asarray([(float(r["latitude"]), float(r["longitude"])) for r in rows]))
    result = comparison(plan, np.asarray([r["before"] for r in records]), np.asarray([r["after"] for r in records]))
    result.update(settings=settings, photos=len(records), predictions=records)
    (OUT / "fresh.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Fresh: rescued {result['rescued']}; lost {result['lost']}; "
          f"median {result['before']['median_m']:.0f} -> {result['after']['median_m']:.0f} m", flush=True)


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
