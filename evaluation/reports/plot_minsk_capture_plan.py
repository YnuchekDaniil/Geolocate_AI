"""Export an interactive capture map for the nine reviewed validation views."""
import base64
import csv
import json
from html import escape
from io import BytesIO

import folium
from PIL import Image, ImageOps

from evaluation.audit_minsk_panorama_views import OUTPUT
from evaluation.patch_consensus_belarus import saved
from utils import DATASET, ROOT


def heading(row):
    for field in ("computed_compass_angle", "api_compass_angle", "compass_angle"):
        try:
            value = float(row.get(field, ""))
        except ValueError:
            continue
        if 0 <= value <= 360:
            return f"{value % 360:.0f}°"
    return "нет данных"


def thumbnail(path):
    with Image.open(ROOT / path) as opened:
        image = ImageOps.contain(ImageOps.exif_transpose(opened).convert("RGB"), (360, 230))
        target = BytesIO()
        image.save(target, format="JPEG", quality=78)
    return base64.b64encode(target.getvalue()).decode("ascii")


def main():
    rows = json.loads((OUTPUT / "plan.json").read_text(encoding="utf-8"))
    plan = saved("val")
    keys = {row["query_id"] for row in rows}
    with (DATASET / "metadata/images.csv").open(newline="", encoding="utf-8-sig") as source:
        metadata = {row["image_id"]: row for row in csv.DictReader(source) if row["image_id"] in keys}
    locations = [(float(plan["truth"][r["anchor"], 0]), float(plan["truth"][r["anchor"], 1])) for r in rows]
    center = tuple(sum(position[i] for position in locations) / len(locations) for i in range(2))
    view = folium.Map(location=center, zoom_start=12, control_scale=True, tiles="OpenStreetMap")
    for i, (row, (lat, lon)) in enumerate(zip(rows, locations, strict=True), 1):
        direction = heading(metadata.get(row["query_id"], {}))
        photo = thumbnail(row["query"])
        text = (
            '<div style="width:360px;font:14px Arial,sans-serif">'
            f'<h3 style="margin:0 0 8px">Точка {i}</h3>'
            f'<p>{lat:.5f}°, {lon:.5f}° · Направление по метаданным {escape(direction)}</p>'
            f'<img alt="Исходный кадр" style="max-width:100%" src="data:image/jpeg;base64,{photo}">'
            '<p>Снимите улицу в том же направлении и отдельным кадром захватите видимые фасады,'
            ' перекрёсток или другие постоянные ориентиры.</p>'
            f'<a href="https://www.openstreetmap.org/?mlat={lat:.6f}&amp;mlon={lon:.6f}#map=19/{lat:.6f}/{lon:.6f}" '
            'target="_blank" rel="noopener noreferrer">Открыть в OpenStreetMap</a></div>'
        )
        folium.Marker((lat, lon), tooltip=f"Точка {i}", popup=folium.Popup(text, max_width=405),
                      icon=folium.Icon(color="darkblue", icon="camera")).add_to(view)
    view.fit_bounds(locations, padding=(45, 45))
    view.save(OUTPUT / "capture_plan.html")


if __name__ == "__main__":
    main()
