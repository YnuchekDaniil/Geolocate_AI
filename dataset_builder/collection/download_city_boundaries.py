
import json
import time
from pathlib import Path

import requests

from dataset_builder.config import PROJECT_ROOT


# ==========================================
# CONFIGURATION
# ==========================================

BOUNDARIES_DIR = PROJECT_ROOT / "data" / "boundaries"
BOUNDARIES_DIR.mkdir(parents=True, exist_ok=True)

NOMINATIM_URL = (
    "https://nominatim.openstreetmap.org/search"
)

HEADERS = {
    "User-Agent": (
        "GeolocateAI-Belarus-Coursework/2.0 "
        "(https://github.com/YnuchekDaniil/Geolocate_AI)"
    ),
    "Accept-Language": "en"
}

CITIES = {
    "Minsk": "Minsk, Belarus",
    "Grodno": "Grodno, Belarus"
}


# ==========================================
# SEARCH CITY BOUNDARIES
# ==========================================

def search_boundaries(city_name, query):

    print("\n" + "=" * 60)
    print(f"SEARCHING BOUNDARY: {city_name}")
    print("=" * 60)

    params = {
        "q": query,
        "format": "jsonv2",
        "polygon_geojson": 1,
        "polygon_threshold": 0.0001,
        "addressdetails": 1,
        "extratags": 1,
        "limit": 10
    }

    response = requests.get(
        NOMINATIM_URL,
        params=params,
        headers=HEADERS,
        timeout=60
    )

    response.raise_for_status()

    results = response.json()

    # We need actual polygon geometry,
    # not just a city center point.

    candidates = []

    for item in results:

        geometry = item.get("geojson", {})
        geometry_type = geometry.get("type")

        if geometry_type not in (
            "Polygon",
            "MultiPolygon"
        ):
            continue

        address = item.get("address", {})

        country_code = address.get(
            "country_code"
        )

        if country_code != "by":
            continue

        candidates.append(item)

    if not candidates:

        print(
            "[ERROR] No Belarusian city polygons found."
        )

        return None

    print(
        f"\nPolygon candidates found: {len(candidates)}"
    )

    for index, item in enumerate(candidates):

        print(f"\n[{index}]")

        print(
            "Name:",
            item.get("name")
        )

        print(
            "Display name:",
            item.get("display_name")
        )

        print(
            "Category:",
            item.get("category")
        )

        print(
            "Type:",
            item.get("type")
        )

        print(
            "Address type:",
            item.get("addresstype")
        )

        extra_tags = item.get("extratags", {})

        print(
            "Admin level:",
            extra_tags.get("admin_level")
        )

    return candidates


# ==========================================
# SAVE SELECTED BOUNDARY
# ==========================================

def save_boundary(city_name, candidate):

    feature = {
        "type": "Feature",

        "geometry": candidate["geojson"],

        "properties": {
            "city": city_name,

            "display_name": candidate.get(
                "display_name"
            ),

            "osm_type": candidate.get(
                "osm_type"
            ),

            "osm_id": candidate.get(
                "osm_id"
            ),

            "category": candidate.get(
                "category"
            ),

            "type": candidate.get(
                "type"
            ),

            "addresstype": candidate.get(
                "addresstype"
            ),

            "source": "OpenStreetMap / Nominatim",

            "attribution": (
                "© OpenStreetMap contributors"
            )
        }
    }

    geojson = {
        "type": "FeatureCollection",
        "features": [feature]
    }

    output_file = BOUNDARIES_DIR / (
        f"{city_name.lower()}.geojson"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            geojson,
            file,
            ensure_ascii=False,
            indent=2
        )

    print(
        f"\n[SUCCESS] Saved: {output_file}"
    )


# ==========================================
# MAIN
# ==========================================

def main():

    for city_name, query in CITIES.items():

        candidates = search_boundaries(
            city_name,
            query
        )

        if not candidates:
            print(
                f"[SKIP] Cannot process {city_name}"
            )
            continue

        print(
            "\nSelect the polygon corresponding "
            "to the actual city administrative territory."
        )

        while True:

            value = input(
                f"Enter candidate number for {city_name}: "
            ).strip()

            try:
                index = int(value)

                if 0 <= index < len(candidates):
                    break

            except ValueError:
                pass

            print("[ERROR] Invalid selection. Try again.")

        selected = candidates[index]

        print(
            "\nSelected:",
            selected.get("display_name")
        )

        confirmation = input(
            "Save this boundary? (yes/no): "
        ).strip().lower()

        if confirmation == "yes":

            save_boundary(
                city_name,
                selected
            )

        else:

            print("[SKIP] Boundary not saved.")

        # Nominatim public service:
        # maximum one request per second.
        time.sleep(1.2)

    print("\nBOUNDARY DOWNLOAD FINISHED")


if __name__ == "__main__":
    main()
