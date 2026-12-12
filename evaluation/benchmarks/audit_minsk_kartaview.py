"""Verify the independently indexed KartaView references for Minsk audit points."""
from base64 import urlsafe_b64encode
import json
from io import BytesIO
from urllib.parse import urlsplit

import cv2
import numpy as np
import requests
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from evaluation.audit_minsk_panorama_views import MATCH_THRESHOLD, OUTPUT, best_view, extract, save
from evaluation.patch_consensus_belarus import saved
from evaluation.train_belarus import distances
from models.belarus_geometry import geometric_evidence
from utils import DATASET, ROOT

PHOTOS = DATASET / "minsk_kartaview_audit_v1/photos"


def get_photo(entry):
    photo_id = str(entry["id"])
    if not photo_id.isdigit():
        return None
    path = PHOTOS / f"{photo_id}.jpg"
    if path.is_file():
        return path
    try:
        metadata = requests.get(f"https://api.kartaview.org/2.0/photo/{photo_id}", timeout=8)
        detail = metadata.json().get("result", {}).get("data", {}) if metadata.ok else {}
    except (ValueError, requests.RequestException):
        detail = {}
    if detail and str(detail.get("id")) != photo_id:
        return None
    template = entry.get("fileurl", "").replace("{{sizeprefix}}", "th").replace("[[sizeprefix]]", "th")
    for url in dict.fromkeys((detail.get("fileurlProc"), detail.get("fileurlTh"), template)):
        host = urlsplit(url or "")
        if host.scheme != "https" or not host.hostname or not host.hostname.endswith(".openstreetcam.org"):
            continue
        encoded = urlsafe_b64encode(url.encode()).decode().rstrip("=")
        proxy = f"https://cdn.kartaview.org/pr:sharp/rs:fit:1280:0/{encoded}"
        for address in (proxy, url):
            try:
                response = requests.get(address, timeout=8)
                if response.ok:
                    with Image.open(BytesIO(response.content), formats=["JPEG", "PNG"]) as image:
                        image.verify()
                    temporary = path.with_suffix(".part")
                    temporary.write_bytes(response.content)
                    temporary.replace(path)
                    return path
            except (OSError, requests.RequestException):
                continue
    return None


def main():
    cv2.setNumThreads(1)
    PHOTOS.mkdir(parents=True, exist_ok=True)
    plan = saved("val")
    rows = json.loads((OUTPUT / "plan.json").read_text(encoding="utf-8"))
    catalog = json.loads((OUTPUT / "kartaview_catalog.json").read_text(encoding="utf-8"))
    by_id = {r["query_id"]: r for r in rows}
    checks = []
    for item in catalog:
        query = by_id[item["query_id"]]
        for marker in item.get("rows", []):
            point = np.asarray([[float(marker["lat"]), float(marker.get("lng", marker.get("lon")))]])
            distance = float(distances(plan["truth"][query["anchor"]][None], point)[0])
            if distance > 150:
                continue
            info = dict(query_id=item["query_id"], image_id=marker["id"], query=query["query"], meters=distance)
            try:
                path = get_photo(marker)
            except (OSError, ValueError, requests.RequestException) as error:
                checks.append(dict(**info, status=type(error).__name__))
                continue
            if not path:
                checks.append(dict(**info, status="photo_unavailable"))
                continue
            with Image.open(path) as source:
                photo = ImageOps.exif_transpose(source)
                is_panorama = 1.90 <= photo.width / photo.height <= 2.10
            query_features = extract(ROOT / query["query"])
            if is_panorama:
                view = best_view(query_features, path)
                score = view["score"] if view else 0.
            else:
                view = None
                score = geometric_evidence(query_features, extract(path), include_weak=False, use_blas=True)[0]
            checks.append(dict(**info, status="scored", path=path.relative_to(ROOT).as_posix(), sift=float(score),
                               view=view, confirmed=score >= MATCH_THRESHOLD))
    result = dict(nearby=len(checks), usable=sum(row["status"] == "scored" for row in checks),
                  confirmed=sum(row.get("confirmed", False) for row in checks), observations=checks)
    save("kartaview_test.json", result)
    print({k: v for k, v in result.items() if k != "observations"}, flush=True)


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
