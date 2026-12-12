"""Reproduce the known-city fallback and combine it with the released automatic results."""
import json

import cv2
import numpy as np
import torch
from PIL import Image, ImageFile, ImageOps
from threadpoolctl import threadpool_limits

from evaluation.belarus import error_summary
from evaluation.benchmark_belarus_salad import load, locate, REPORT as SALAD
from evaluation.benchmark_fresh_belarus import paired_intervals
from evaluation.benchmark_scene_consensus import sample_data
from evaluation.coverage_25 import OUTPUT as COVERAGE
from evaluation.train_belarus import distances
from models.finetuned_retrieval import LearnedBelarusGeolocator
from utils import ROOT

OUTPUT = ROOT / "output/belarus_guided_search"


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    OUTPUT.mkdir(exist_ok=True)
    plan, evidence = load("test")
    config = json.loads((SALAD / "validation.json").read_text(encoding="utf-8"))["chosen"]["configuration"]
    _, automatic_city, _ = locate(plan, evidence, config)
    with np.load(COVERAGE / "new_reference_points.npz", allow_pickle=False) as data:
        if not np.array_equal(data["ids"], plan["image_ids"]):
            raise ValueError("Automatic predictions use a different test order")
        auto = data["points"]
    ids, queries = sample_data("test")
    if not np.array_equal(ids, plan["image_ids"]):
        raise ValueError("DINO descriptors use a different test order")
    same = plan["city"] == automatic_city
    fallback = np.flatnonzero(~same)
    cached = OUTPUT / "hinted_fallback.npz"
    if cached.is_file():
        with np.load(cached, allow_pickle=False) as data:
            if not np.array_equal(data["ids"], ids[fallback]):
                raise ValueError("The fixed-city fallback cache uses different queries")
            hint = data["points"]
    else:
        model = LearnedBelarusGeolocator()
        guesses = []
        for done, i in enumerate(fallback, 1):
            with Image.open(ROOT / plan["query_paths"][i]) as raw:
                photo = ImageOps.exif_transpose(raw).convert("RGB")
            result = model.locate_encoded(photo, queries["embeddings"][i], queries["means"][i], str(plan["city"][i]))
            if result.city != plan["city"][i]:
                raise ValueError("The fixed-city search escaped the requested city")
            guesses.append((result.latitude, result.longitude))
            if done % 10 == 0 or done == len(fallback):
                print(f"City-constrained fallback: {done}/{len(fallback)}", flush=True)
        hint = np.asarray(guesses).reshape(-1, 2)
        np.savez_compressed(cached, ids=ids[fallback], points=hint)
    guided = auto.copy()
    guided[fallback] = hint
    automatic, updated = (distances(plan["truth"], points) for points in (auto, guided))
    paired = [dict(city=str(city), spatial_block=str(block), dense_error_m=before, final_error_m=after)
              for city, block, before, after in zip(plan["city"], plan["spatial_blocks"], automatic, updated, strict=True)]
    result = dict(images=len(ids), correct_city_provided=True, used_automatic_within_city=int(same.sum()),
                  automatic=error_summary(automatic), guided=error_summary(updated),
                  by_city={str(city): dict(automatic=error_summary(automatic[plan["city"] == city]),
                                           guided=error_summary(updated[plan["city"] == city]))
                           for city in np.unique(plan["city"])},
                  delta_within_1km_95=paired_intervals(paired)["paired_improvement"])
    (OUTPUT / "test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savez_compressed(OUTPUT / "points.npz", ids=ids, cities=plan["city"], automatic=automatic,
                        new=updated, automatic_points=auto, new_points=guided,
                        use_automatic=same, automatic_cities=automatic_city)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
