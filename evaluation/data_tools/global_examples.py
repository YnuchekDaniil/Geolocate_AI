"""Collect a small, fixed, landmark-heavy international smoke test from Wikipedia."""
import json
import time
from pathlib import Path
from urllib.parse import unquote

import requests
from PIL import Image
from io import BytesIO

from utils import DATASET

FOLDER = DATASET / "global_examples_v1"
PLACES = (
    ("Gare de Lyon", "Paris", "France"), ("Berlin Hauptbahnhof", "Berlin", "Germany"),
    ("Tower Bridge", "London", "United Kingdom"), ("Shibuya Crossing", "Tokyo", "Japan"),
    ("Brooklyn Bridge", "New York", "United States"), ("Flinders Street railway station", "Melbourne", "Australia"),
    ("Ponte Sant'Angelo", "Rome", "Italy"), ("Palacio de Bellas Artes", "Mexico City", "Mexico"),
    ("Howrah Bridge", "Kolkata", "India"), ("Galata Tower", "Istanbul", "Turkey"),
    ("Puerta de Alcalá", "Madrid", "Spain"), ("Dom Luís I Bridge", "Porto", "Portugal"),
    ("Sydney Opera House", "Sydney", "Australia"), ("Alexanderplatz", "Berlin", "Germany"),
    ("Piazza del Duomo, Milan", "Milan", "Italy"), ("Osaka Castle", "Osaka", "Japan"),
    ("Arc de Triomphe", "Paris", "France"), ("Helsinki Central Station", "Helsinki", "Finland"),
    ("Stockholm City Hall", "Stockholm", "Sweden"), ("Amsterdam Centraal station", "Amsterdam", "Netherlands"),
    ("Space Needle", "Seattle", "United States"), ("Belem Tower", "Lisbon", "Portugal"),
    ("Cathedral-Basilica of Our Lady of the Pillar", "Zaragoza", "Spain"), ("Charles Bridge", "Prague", "Czechia"),
)


def collect():
    FOLDER.mkdir(exist_ok=True)
    session = requests.Session()
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    session.mount("https://", HTTPAdapter(max_retries=Retry(total=2, backoff_factor=2, status_forcelist=(429, 503))))
    session.headers["User-Agent"] = "GeoLocateAI-CourseEvaluation/1.0"
    manifest = FOLDER / "manifest.json"
    records = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else []
    for i, (title, city, country) in enumerate(PLACES):
        if any(r["title"] == title and (FOLDER / r["file"]).is_file() for r in records):
            continue
        response = session.get("https://en.wikipedia.org/w/api.php", params=dict(action="query", format="json",
                               prop="pageimages", pithumbsize=500, pilicense="free", titles=title, redirects=1), timeout=30)
        response.raise_for_status()
        page = next(iter(response.json()["query"]["pages"].values()))
        url = page["thumbnail"]["source"]
        response = session.get(url, timeout=30)
        response.raise_for_status()
        filename = f"{i:02}.jpg"
        with Image.open(BytesIO(response.content)) as photo:
            photo.convert("RGB").save(FOLDER / filename)
        records = [r for r in records if r["title"] != title]
        records.append(dict(title=title, city=city, country=country, file=filename, source=url,
                            image_page="https://commons.wikimedia.org/wiki/File:" + unquote(page["pageimage"])))
        manifest.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        time.sleep(0.5)


if __name__ == "__main__":
    collect()
