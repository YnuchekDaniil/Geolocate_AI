"""Check whether place text supported by StreetCLIP helps on independent streets."""
import json
from dataclasses import replace

import torch
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from evaluation.benchmark_streetclip_country_ranking import saved_vectors
from evaluation.benchmark_world_small_cities import correct, fresh, prepare
from evaluation.city_coverage import read_rows
from evaluation.collect_world_small_cities import CALIBRATION, TEST
from evaluation.collect_world_streets_holdout import MANIFEST as FROZEN
from models.streetclip_ocr import OCRPlaceLookup, ocr_lines
from utils import ROOT, StreetGeolocator

OUTPUT = ROOT / "output/streetclip_ocr_fusion"


def guarded(lookup, lines, base):
    if base.method or base.geometrically_verified or base.regional_retrieval:
        return base
    names = {p.city: (p, line) for p, line, _, unique in lookup.evidence(lines)
             if unique and p.country == base.country}
    if len(names) != 1:
        return base
    place, line = next(iter(names.values()))
    label = f"{place.city}, {place.country}"
    if place.city == base.city or label not in base.alternatives:
        return base
    alternatives = tuple(option for option in dict.fromkeys((f"{base.city}, {base.country}", *base.alternatives))
                         if option != label)[:2]
    return replace(place, alternatives=alternatives, text_evidence=line,
                   reference_alternatives=tuple(option for option in alternatives
                                                if option in base.reference_alternatives))


def test(lookup, prepared):
    result = []
    for row, base, _ in prepared:
        with Image.open(ROOT / row["path"]) as photo:
            lines = ocr_lines(ImageOps.exif_transpose(photo), zoom=True)
        candidate = guarded(lookup, lines, base)
        old_ocr = lookup.rank(lines, base) if not base.method else base
        result.append(dict(image_id=row["image_id"], expected=[row["city"], row["country"]],
                           lines=lines, streetclip=base.city, ocr=old_ocr.city, fused=candidate.city,
                           correct=correct(row, base), old_correct=correct(row, old_ocr),
                           fused_correct=correct(row, candidate), changed=base.city != candidate.city))
    summary = dict(photos=len(result), readable=sum(bool(r["lines"]) for r in result),
                   streetclip=sum(r["correct"] for r in result), existing_ocr=sum(r["old_correct"] for r in result),
                   fused=sum(r["fused_correct"] for r in result), changed=sum(r["changed"] for r in result),
                   rescued=sum(r["fused_correct"] and not r["correct"] for r in result),
                   lost=sum(r["correct"] and not r["fused_correct"] for r in result))
    return dict(summary=summary, predictions=result)


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    model = StreetGeolocator()
    lookup = OCRPlaceLookup(model.catalog)
    results = {}
    for title, path in (("calibration", CALIBRATION), ("small_holdout", TEST), ("frozen_world", FROZEN)):
        rows = read_rows(path)
        vectors = saved_vectors("holdout", rows) if path == FROZEN else fresh(
            model, rows, "calibration" if path == CALIBRATION else "holdout")
        results[title] = test(lookup, prepare(model, rows, vectors, fresh=path != FROZEN))
        print(title, results[title]["summary"], flush=True)
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "test.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
