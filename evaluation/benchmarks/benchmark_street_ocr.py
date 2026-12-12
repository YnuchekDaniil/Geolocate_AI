"""Replay OCR evidence over the current global ranking on real photos."""
import json
import sys

from PIL import Image, ImageOps

from evaluation.city_coverage import read_rows
from evaluation.collect_global_streets import WORK
from evaluation.compare_global_search import city_key
from evaluation.global_course_dataset import FOLDER
from evaluation.global_examples import FOLDER as LANDMARKS
from models.streetclip_ocr import OCRPlaceLookup, ocr_lines
from utils import ROOT, load_city_catalog, reference_path

OUTPUT = ROOT / "output/street_ocr"


def main(zoom=False):
    catalog = load_city_catalog()
    lookup = OCRPlaceLookup(catalog)
    test = json.loads((ROOT / "output/global_street_references/balanced_policy_test.json").read_text(encoding="utf-8"))
    street = {r["image_id"]: ROOT / r["path"] for r in read_rows(WORK / "manifest.csv")}
    commons = {r["image_id"]: FOLDER / r["file"]
               for r in json.loads((FOLDER / "reviewed.json").read_text(encoding="utf-8"))}
    rows = []
    for i, row in enumerate(test["predictions"], 1):
        image_id = row["image_id"]
        city, country = row["new"]
        gold, expected = row["expected"]
        source = street.get(image_id) or commons.get(image_id)
        if source is None:
            source = LANDMARKS / image_id if row["dataset"] == "commons" else reference_path(
                "Grodno" if gold == "Hrodna" else gold, image_id)
        with Image.open(source) as image:
            lines = ocr_lines(ImageOps.exif_transpose(image), zoom=zoom)
        baseline = catalog[country][city]
        result = lookup.rank(lines, baseline)
        rows.append(dict(image_id=image_id, expected=row["expected"], previous=row["new"],
                         new=[result.city, result.country], evidence=result.text_evidence, lines=lines,
                         correct_before=country == expected and city_key(city) == city_key(gold),
                         correct_after=result.country == expected and city_key(result.city) == city_key(gold),
                         proposed_correct=any(candidate == f"{gold}, {expected}" for candidate in result.alternatives)))
        if i % 25 == 0:
            print(f"OCR: {i}/{len(test['predictions'])}", flush=True)
    metrics = dict(images=len(rows), with_readable_text=sum(bool(r["lines"]) for r in rows),
                   used_place_evidence=sum(bool(r["evidence"]) for r in rows),
                   correct_before=sum(r["correct_before"] for r in rows),
                   correct_after=sum(r["correct_after"] for r in rows),
                   rescued=sum(r["correct_after"] and not r["correct_before"] for r in rows),
                   regressed=sum(r["correct_before"] and not r["correct_after"] for r in rows),
                   correct_alternative_when_primary_wrong=sum(r["proposed_correct"] and not r["correct_after"] for r in rows))
    OUTPUT.mkdir(exist_ok=True)
    name = "zoom_test.json" if zoom else "test.json"
    (OUTPUT / name).write_text(json.dumps(dict(metrics=metrics, predictions=rows), indent=2, ensure_ascii=False),
                               encoding="utf-8")
    print(metrics, flush=True)


if __name__ == "__main__":
    main("--zoom" in sys.argv[1:])
