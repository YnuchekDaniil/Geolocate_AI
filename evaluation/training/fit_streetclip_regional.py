"""Calibrate regional retrieval and replay it over the previous global benchmark."""
import csv
import json
import sys
from itertools import product

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn.functional import normalize

from evaluation.global_course_dataset import FOLDER
from evaluation.global_examples import FOLDER as LANDMARKS
from models.streetclip_regional import regional_scores
from utils import EXPERIMENTS, ROOT, StreetGeolocator

REPORT = ROOT / "output/streetclip_regional"


@torch.inference_mode()
def encode(model, paths):
    result = []
    for start in range(0, len(paths), 6):
        batch = []
        for path in paths[start:start + 6]:
            with Image.open(path) as source:
                batch.append(ImageOps.exif_transpose(source).convert("RGB"))
        features = model.model.get_image_features(**model.processor(images=batch, return_tensors="pt"))
        result.append(normalize(getattr(features, "pooler_output", features), dim=-1).numpy())
    return np.concatenate(result)


def main(reuse_calibration=False):
    model = StreetGeolocator()
    index = model.visual_index
    REPORT.mkdir(exist_ok=True)
    calibration = json.loads((FOLDER / "candidates.json").read_text(encoding="utf-8"))
    held_out = {r["file"] for r in json.loads((FOLDER / "reviewed.json").read_text(encoding="utf-8"))}
    negatives = [r for r in calibration if r["file"] not in held_out]
    with np.load(EXPERIMENTS / "streetclip_retrieval/val_flat_embeddings.npz") as val:
        for field in ("image_ids", "sequence_ids"):
            if np.intersect1d(val[field], index[field]).size:
                raise ValueError(f"Training and validation overlap in {field}")
        val_prediction, val_support, val_margin = regional_scores(index, val["embeddings"])
        val_correct = val_prediction == val["cities"]
    configuration = REPORT / "configuration.json"
    if reuse_calibration:
        settings = json.loads(configuration.read_text(encoding="utf-8"))
    else:
        _, neg_support, neg_margin = regional_scores(index, encode(model, [FOLDER / r["file"] for r in negatives]))
        settings = None
        best = (0, 0)
        for score, margin in product(np.linspace(0.65, 0.96, 63), (0., .01, .02, .035, .05)):
            if np.any((neg_support >= score) & (neg_margin >= margin)):
                continue
            accepted = (val_support >= score) & (val_margin >= margin)
            wrong = int((accepted & ~val_correct).sum())
            correct = int((accepted & val_correct).sum())
            key = correct - 2 * wrong, -wrong
            if key > best:
                best, settings = key, dict(similarity=float(score), margin=margin, correct=correct, wrong=wrong)
        if settings is None:
            raise ValueError("No validation gain for regional retrieval")
        configuration.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print("Regional gate", settings, flush=True)
    with (REPORT / "baseline_predictions.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    others = [r for r in rows if r["dataset"] == "Commons"]
    reviewed = json.loads((FOLDER / "reviewed.json").read_text(encoding="utf-8"))
    names = {r["image_id"]: FOLDER / r["file"] for r in reviewed}
    paths = [names.get(r["image_id"], LANDMARKS / r["image_id"]) for r in others]
    vectors = dict(zip([r["image_id"] for r in others], encode(model, paths), strict=True))
    with np.load(EXPERIMENTS / "streetclip_retrieval/test_flat_embeddings.npz") as test:
        for field in ("image_ids", "sequence_ids"):
            if np.intersect1d(test[field], index[field]).size or np.intersect1d(test[field], val_copy(field)).size:
                raise ValueError(f"Test overlaps in {field}")
        vectors.update(zip(test["image_ids"], test["embeddings"], strict=True))
    prediction, support, margins = regional_scores(index, np.array([vectors[r["image_id"]] for r in rows]))
    counts = {name: dict(images=0, old_country=0, old_city=0, country=0, city=0, promoted=0, wrong_promotions=0)
              for name in ("all", "international", "belarus")}
    for row, city, score, gap in zip(rows, prediction, support, margins, strict=True):
        accepted = bool(score >= settings["similarity"] and gap >= settings["margin"] and row["verified"] == "False")
        correct = row["expected_country"] == "Belarus"
        old_country, old_city = row["country"] == "True", row["city"] == "True"
        for group in ("all", "belarus" if correct else "international"):
            sample = counts[group]
            sample["images"] += 1
            sample["old_country"] += old_country
            sample["old_city"] += old_city
            sample["country"] += correct if accepted else old_country
            sample["city"] += int(correct and row["expected_city"] == city) if accepted else old_city
            sample["promoted"] += accepted
            sample["wrong_promotions"] += int(accepted and (not correct or row["expected_city"] != city))
    result = dict(policy="force_regional_country", settings=settings, calibration_negatives=len(negatives), test=counts)
    (REPORT / "test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result, flush=True)


def val_copy(field):
    with np.load(EXPERIMENTS / "streetclip_retrieval/val_flat_embeddings.npz") as val:
        return val[field]


if __name__ == "__main__":
    main("--reuse-calibration" in sys.argv[1:])
