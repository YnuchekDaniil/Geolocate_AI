"""Replay the discarded-rival case through the normal search entry point."""
import json

import cv2
import torch
from PIL import Image, ImageFile, ImageOps
from threadpoolctl import threadpool_limits

from dataset_builder.dinov2_vlad_retrieval import haversine_m
from evaluation.benchmark_belarus_dense_geometry_recheck import OUT
from evaluation.patch_consensus_belarus import saved
from models.fused_belarus_geolocator import FusedBelarusGeolocator
from utils import ROOT


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    data = json.loads((OUT / "test.json").read_text(encoding="utf-8"))
    engine = FusedBelarusGeolocator()
    released_check = engine.late_geometry_check
    if released_check is None:
        raise RuntimeError("The released geometry consistency check must be enabled")
    result = {}
    for split in ("val", "test"):
        report = []
        plan = saved(split)
        index = {str(key): i for i, key in enumerate(plan["image_ids"])}
        for case in data[split]["late_conflicts"]:
            i = index[case["image_id"]]
            with Image.open(ROOT / plan["query_paths"][i]) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
            outputs = []
            for mode in (None, released_check):
                engine.late_geometry_check = mode
                location = engine.locate(image)
                error = haversine_m(*plan["truth"][i], location.latitude, location.longitude)
                outputs.append(dict(error_m=error, city=location.city, verified=location.geometrically_verified,
                                    latitude=location.latitude, longitude=location.longitude))
            report.append(dict(image_id=case["image_id"], previous=outputs[0], candidate=outputs[1]))
        result[split] = report
        print(split, report, flush=True)
    (OUT / "late_geometry_live.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
