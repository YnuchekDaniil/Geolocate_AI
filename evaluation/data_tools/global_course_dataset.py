"""Build a fixed international street sample from public Commons street categories."""
import json
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor

import requests
from PIL import Image, ImageOps
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from utils import DATASET

FOLDER = DATASET / "global_course_v1"
PLACES = (
    ("Streets in Paris", "Paris", "France"),
    ("Streets in Berlin", "Berlin", "Germany"),
    ("Streets in Helsinki", "Helsinki", "Finland"),
    ("Streets in Amsterdam", "Amsterdam", "Netherlands"),
    ("Streets in Lisbon", "Lisbon", "Portugal"),
    ("Streets in Prague", "Prague", "Czechia"),
    ("Streets in Rome", "Rome", "Italy"),
    ("Streets in Madrid", "Madrid", "Spain"),
    ("Streets in Warsaw", "Warsaw", "Poland"),
    ("Streets in Vienna", "Vienna", "Austria"),
)


def collect_place(place):
    category, city, country = place
    with requests.Session() as session:
        session.headers["User-Agent"] = "GeoLocateAI-CourseEvaluation/1.0"
        session.mount("https://", HTTPAdapter(max_retries=Retry(total=2, backoff_factor=2, status_forcelist=(429, 503))))
        params = dict(action="query", format="json", gcmtitle=f"Category:{category}", generator="categorymembers",
                      gcmtype="file", gcmnamespace=6, gcmlimit=40, prop="imageinfo",
                      iiprop="url|mime", iiurlwidth=500)
        response = session.get("https://commons.wikimedia.org/w/api.php", params=params, timeout=30)
        response.raise_for_status()
        pages = response.json().get("query", {}).get("pages", {})
        records = []
        for page in sorted(pages.values(), key=lambda page: page["pageid"]):
            info = page["imageinfo"][0]
            if info.get("mime") != "image/jpeg" or "thumburl" not in info:
                continue
            name = f"commons_{page['pageid']}.jpg"
            destination = FOLDER / name
            try:
                if not destination.exists():
                    photo = session.get(info["thumburl"], timeout=25)
                    photo.raise_for_status()
                    with Image.open(BytesIO(photo.content)) as source:
                        ImageOps.exif_transpose(source).convert("RGB").save(destination, quality=91)
            except (OSError, requests.RequestException) as error:
                print(f"{city}: {page['title']}: {error}", flush=True)
                continue
            records.append(dict(image_id=str(page["pageid"]), file=name, city=city, country=country,
                                title=page["title"], source=info["descriptionurl"], category=category))
            if len(records) == 10:
                break
        print(f"{city}: {len(records)}", flush=True)
        return records


if __name__ == "__main__":
    FOLDER.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        records = [row for city in pool.map(collect_place, PLACES) for row in city]
    (FOLDER / "candidates.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
