"""Fetch names and geometry of local streets and public transport stops."""
import json

import requests
from shapely.geometry import shape

from evaluation.read_belarus_street_text import OUT
from utils import ROOT

ENDPOINTS = ("https://overpass.private.coffee/api/interpreter", "https://overpass-api.de/api/interpreter",
             "https://maps.vk.com/osm/tools/overpass/api/interpreter")


def fetch(city):
    source = ROOT / f"data/boundaries/{city.lower()}.geojson"
    labels = json.loads(source.read_text(encoding="utf-8"))["features"]
    bounds = [shape(item["geometry"]).bounds for item in labels]
    west = min(b[0] for b in bounds)
    south = min(b[1] for b in bounds)
    east = max(b[2] for b in bounds)
    north = max(b[3] for b in bounds)
    area = f"({south:.5f},{west:.5f},{north:.5f},{east:.5f})"
    query = (f"[out:json][timeout:35];(way[highway][name]{area};"
             f"node[highway=bus_stop][name]{area};node[railway~\"tram_stop|station\"][name]{area};"
             f"node[public_transport=platform][name]{area};);out tags geom;")
    destination = OUT / f"{city.lower()}_osm.json"
    if destination.is_file():
        return
    status = []
    for endpoint in ENDPOINTS:
        try:
            response = requests.get(endpoint, params={"data": query}, timeout=55,
                                    headers={"User-Agent": "GeoLocate AI local street-name benchmark"})
            status.append(f"{endpoint}: {response.status_code}")
            if not response.ok:
                continue
            data = response.json()
            elements = data.get("elements", [])
            if len(elements) < 30:
                continue
            report = dict(source="OpenStreetMap contributors", endpoint=endpoint, city=city, query=query,
                          osm_timestamp=data.get("osm3s", {}).get("timestamp_osm_base"), elements=elements)
            path = destination.with_suffix(".tmp")
            path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
            path.replace(destination)
            print(f"{city}: {len(elements)} named roads or stops", flush=True)
            return
        except (ValueError, requests.RequestException) as error:
            status.append(f"{endpoint}: {type(error).__name__}")
    raise RuntimeError(f"No usable map extract for {city} ({', '.join(status)})")


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor

    OUT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        tuple(pool.map(fetch, ("Minsk", "Grodno")))
