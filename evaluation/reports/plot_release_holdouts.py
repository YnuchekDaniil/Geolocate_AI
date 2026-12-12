"""Export presentation charts from the recorded holdout results."""
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from utils import ROOT

REPORTS = ROOT / "output"
NAVY, TEAL, BLUE, GRID = "#142e44", "#087467", "#41698e", "#dce6ec"
FONTS = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"


def load(name):
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def label(draw, point, value, size=22, *, bold=False, fill=NAVY):
    font = ImageFont.truetype(str(FONTS / ("arialbd.ttf" if bold else "arial.ttf")), size)
    draw.text(point, value, font=font, fill=fill, anchor="lt")


def chart(title, subtitle, note, rows, path):
    image = Image.new("RGB", (1320, 250 + 83 * len(rows)), "#ffffff")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 1320, 140), fill=NAVY)
    label(draw, (54, 25), title, 36, bold=True, fill="white")
    label(draw, (54, 86), subtitle, 22, fill="#ccdee6")
    start, width = 412, 660
    for pct in range(0, 101, 25):
        x = start + width * pct // 100
        draw.line((x, 186, x, 203 + 83 * len(rows)), fill=GRID, width=2)
        label(draw, (x, 157), f"{pct}%", 17)
    for i, (name, hits, total, color, extra) in enumerate(rows):
        y = 200 + i * 83
        label(draw, (54, y), name, 25, bold=True)
        if extra:
            label(draw, (54, y + 34), extra, 19, fill=BLUE)
        draw.rounded_rectangle((start, y + 2, start + max(2, round(width * hits / total)), y + 31), 10,
                               fill=color)
        label(draw, (1096, y + 4), f"{hits}/{total} · {hits / total:.0%}", 22, bold=True)
    label(draw, (54, image.height - 38), note, 18)
    image.save(path)


def main():
    local_folder = REPORTS / "belarus_expanded_salad"
    local = load("belarus_expanded_salad/fresh_holdout.json")["summary"]
    rows = []
    for key, name, color in (("all", "Минск и Гродно", BLUE), ("Minsk", "Минск", TEAL), ("Grodno", "Гродно", TEAL)):
        values = local[key]["automatic"]
        rows.append((name, values["within_1km"], values["photos"], color,
                     f"Медиана {values['median_m'] / 1000:.2f} км"))
    chart("Беларусь  ·  доля прогнозов в пределах 1 км",
          "60 новых серий съёмки, по одному снимку из каждой серии",
          "Расстояние измерено от прогноза до GPS-точки снимка.", rows, local_folder / "fresh_holdout.png")
    world_folder = REPORTS / "streetclip_small_cities"
    if not (world_folder / "test.json").is_file():
        return
    world = load("streetclip_small_cities/test.json")["results"]
    rows = []
    for key, title, color in (("small_holdout", "6 средних городов", TEAL), ("frozen_world", "Прежний мировой тест", BLUE)):
        scores = world[key]["summary"]["current"]
        for metric, caption in (("country", "страна"), ("city", "первый город"), ("top3", "город в тройке")):
            rows.append((caption.capitalize(), scores[metric], scores["photos"], color, title))
    chart("StreetCLIP  ·  точность по странам и городам",
          "24 снимка из новых для теста городов и 60 снимков прежнего контроля",
          "График показывает выпущенный алгоритм на каждой из двух выборок.", rows, world_folder / "holdouts.png")


if __name__ == "__main__":
    main()
