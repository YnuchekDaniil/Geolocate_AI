"""Check international geometric confirmations without changing StreetCLIP weights."""
import json

import cv2
from PIL import Image, ImageOps

from evaluation.benchmark_streetclip_context import correct
from evaluation.global_street_samples import samples
from models.streetclip_foreign_geometry import ForeignGeometry, RELEASE
from utils import ROOT, load_city_catalog


def main():
    cv2.setNumThreads(1)
    catalog = load_city_catalog()
    geometry = ForeignGeometry()
    rows = []
    for row, path, vector in samples():
        city, country = row["new"]
        initial = catalog[country][city]
        with Image.open(path) as source:
            result = geometry.locate(ImageOps.exif_transpose(source).convert("RGB"), vector, initial, catalog)
        rows.append(dict(image_id=row["image_id"], dataset=row["dataset"], expected=row["expected"],
                         previous=row["new"], new=[result.city, result.country], confirmed=bool(result.method),
                         before=correct(initial, row["expected"]), after=correct(result, row["expected"])))
        if len(rows) % 25 == 0:
            print(f"Geometric verification: {len(rows)} photographs", flush=True)
    metrics = dict(images=len(rows), confirmed=sum(r["confirmed"] for r in rows),
                   confirmed_correct=sum(r["confirmed"] and r["after"][1] for r in rows),
                   before_country=sum(r["before"][0] for r in rows), after_country=sum(r["after"][0] for r in rows),
                   before_city=sum(r["before"][1] for r in rows), after_city=sum(r["after"][1] for r in rows),
                   city_regressions=sum(r["before"][1] and not r["after"][1] for r in rows))
    publish = (metrics["confirmed"] > 0 and metrics["confirmed_correct"] == metrics["confirmed"]
               and metrics["city_regressions"] == 0)
    output = ROOT / "output/streetclip_foreign_geometry"
    output.mkdir(exist_ok=True)
    (output / "test.json").write_text(json.dumps(dict(metrics=metrics, published=publish, predictions=rows), indent=2,
                                                  ensure_ascii=False), encoding="utf-8")
    if publish:
        RELEASE.parent.mkdir(exist_ok=True)
        RELEASE.write_text(json.dumps({"enabled": True}), encoding="utf-8")
    print(metrics, flush=True)


if __name__ == "__main__":
    main()
