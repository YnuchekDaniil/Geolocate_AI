"""Check if a full view and a center-crop view improve the existing ranking."""
import json

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn.functional import normalize

from evaluation.benchmark_streetclip_context import baseline, correct, top3
from evaluation.global_street_samples import samples
from models.streetclip_full_frame import consensus, full_frame
from utils import ROOT, StreetGeolocator

OUTPUT = ROOT / "output/streetclip_full_frame"


@torch.inference_mode()
def encode(model, paths):
    images = []
    for path in paths:
        with Image.open(path) as source:
            images.append(full_frame(ImageOps.exif_transpose(source)))
    output = model.model.get_image_features(**model.processor(images=images, return_tensors="pt"))
    return normalize(getattr(output, "pooler_output", output), dim=-1).numpy()


def main():
    model = StreetGeolocator()
    data = list(samples())
    cache = OUTPUT / "embeddings"
    cache.mkdir(parents=True, exist_ok=True)
    pending = [(row["image_id"], path) for row, path, _ in data if not (cache / f"{row['image_id']}.npy").is_file()]
    for start in range(0, len(pending), 6):
        batch = pending[start:start + 6]
        for (key, _), vector in zip(batch, encode(model, [path for _, path in batch]), strict=True):
            target = cache / f"{key}.npy"
            temp = target.with_suffix(".tmp.npy")
            np.save(temp, vector)
            temp.replace(target)
        if start % 24 == 0:
            print(f"StreetCLIP full frame: {start + len(batch)}/{len(pending)}", flush=True)

    rows = []
    for row, _, vector in data:
        old = baseline(model, vector)
        gold = row["expected"]
        padded = np.load(cache / f"{row['image_id']}.npy")
        pooled = normalize(torch.from_numpy((padded + vector).astype(np.float32))[None], dim=-1).numpy()[0]
        a = model.rank_query(torch.from_numpy(padded.astype(np.float32))[None])
        b = model.rank_query(torch.from_numpy(pooled)[None])
        selected = consensus(old, a, b)
        rows.append(dict(image_id=row["image_id"], dataset=row["dataset"], expected=gold,
                         previous=[old.city, old.country], full_frame=[a.city, a.country],
                         new=[selected.city, selected.country],
                         before=correct(old, gold), after=correct(selected, gold),
                         previous_top3=top3(old, gold), new_top3=top3(selected, gold)))
    metrics = {}
    for group in ("all", "commons", "new_streets", "belarus"):
        subset = [r for r in rows if group == "all" or r["dataset"] == group]
        metrics[group] = dict(images=len(subset),
                              before=dict(country=sum(r["before"][0] for r in subset), city=sum(r["before"][1] for r in subset),
                                          top3=sum(r["previous_top3"] for r in subset)),
                              after=dict(country=sum(r["after"][0] for r in subset), city=sum(r["after"][1] for r in subset),
                                         top3=sum(r["new_top3"] for r in subset)))
    overall = metrics["all"]
    approved = (overall["after"]["city"] > overall["before"]["city"]
                and overall["after"]["country"] >= overall["before"]["country"]
                and overall["after"]["top3"] >= overall["before"]["top3"]
                and all(metrics[group]["after"]["city"] >= metrics[group]["before"]["city"] for group in
                        ("commons", "new_streets", "belarus")))
    report = dict(metrics=metrics, published=False, passes_comparison=approved, predictions=rows)
    (OUTPUT / "test.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "predictions"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
