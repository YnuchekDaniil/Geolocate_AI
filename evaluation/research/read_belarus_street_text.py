"""Cache OCR from the local validation and previously sealed street photos."""
import json
from pathlib import Path

from PIL import Image, ImageFile, ImageOps

from evaluation.city_coverage import read_rows
from models.streetclip_ocr import ocr_lines
from utils import DATASET, ROOT

OUT = ROOT / "output/belarus_street_text"
DISTRICT_HOLDOUT = DATASET / "belarus_district_holdout_v1/manifest.csv"


def scan(split, rows):
    file = OUT / f"{split}_ocr.json"
    notes = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {}
    pending = [row for row in rows if row["image_id"] not in notes]
    for i, row in enumerate(pending, 1):
        with Image.open(ROOT / row["path"]) as photo:
            lines = ocr_lines(ImageOps.exif_transpose(photo), zoom=True)
        notes[row["image_id"]] = list(lines)
        if i % 12 == 0 or i == len(pending):
            temporary = file.with_suffix(".tmp")
            temporary.write_text(json.dumps(notes, ensure_ascii=False), encoding="utf-8")
            temporary.replace(file)
            print(f"{split}: {len(notes)}/{len(rows)}", flush=True)


def main():
    import numpy as np

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    OUT.mkdir(exist_ok=True)
    with np.load(DATASET / "belarus_patch_consensus_v1" / "val.npz", allow_pickle=False) as val:
        rows = [dict(image_id=str(i), path=Path(p).as_posix()) for i, p in zip(val["image_ids"], val["query_paths"], strict=True)]
    scan("validation", rows)
    scan("district_holdout", read_rows(DISTRICT_HOLDOUT))


if __name__ == "__main__":
    main()
