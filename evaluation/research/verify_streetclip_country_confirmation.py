"""Replay both app policies with the real photo and the geometry check enabled."""
import json

import numpy as np
import torch
from PIL import Image, ImageOps

from evaluation.benchmark_streetclip_city_calibration import metrics, supplementary_test
from evaluation.benchmark_streetclip_context import correct, top3
from evaluation.benchmark_streetclip_country_confirmation import OUTPUT
from evaluation.global_street_samples import samples
from utils import StreetGeolocator, reference_path


@torch.inference_mode()
def main():
    model = StreetGeolocator()
    fixed = [(str(r["image_id"]), r["dataset"], r["expected"], v, p) for r, p, v in samples()]
    heldout = supplementary_test({key for key, *_ in fixed})
    extra = [(key, group, gold, vector,
              reference_path("Grodno" if gold[0] == "Hrodna" else gold[0], key))
             for key, group, gold, vector in heldout]
    rows = []
    for key, group, gold, vector, path in fixed + extra:
        query = torch.from_numpy(vector.astype(np.float32))[None]
        text = model.rank_query(query)
        with Image.open(path) as raw:
            photo = ImageOps.exif_transpose(raw).convert("RGB")
        previous = model.verify_image(photo, vector, text, mask_overlay=False)
        updated = model.verify_image(photo, vector, text)
        if not previous.method:
            previous = model.multinational_location(vector, model.regional_location(vector, previous))
        if not updated.method:
            updated = model.multinational_location(vector, model.regional_location(vector, updated))
            updated = model.confirm_reference_country(vector, text, updated)
        rows.append(dict(image_id=key, group=group, expected=gold, previous=[previous.city, previous.country],
                         new=[updated.city, updated.country],
                         geometry_before=bool(previous.method), geometry_after=bool(updated.method),
                         before=(*correct(previous, gold), top3(previous, gold)),
                         after=(*correct(updated, gold), top3(updated, gold))))
        if len(rows) % 20 == 0:
            print(f"Verified pipeline: {len(rows)}/{len(fixed) + len(extra)}", flush=True)
    result = metrics(rows)
    (OUTPUT / "pipeline_overlay_test.json").write_text(
        json.dumps(dict(metrics=result, predictions=rows), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
