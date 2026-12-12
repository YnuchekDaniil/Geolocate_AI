import json
import os
from collections import Counter
from pathlib import Path

import shapely
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import box

from evaluation.city_coverage import CITIES, REPORT, projected_boundary, read_rows

NAVY, MUTED, PALE = "#132c42", "#4a6274", "#eff5f4"
PALETTE = {"0": "#e9ded8", "1–9": "#e5ae76", "10–14": "#9ed0c1", "15+": "#087466"}
CITY_LABELS = {"Minsk": "Минск", "Grodno": "Гродно"}
FONTS = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"


def group(count):
    if count == 0:
        return "0"
    if count < 10:
        return "1–9"
    if count < 15:
        return "10–14"
    return "15+"


def count_cells(rows, field):
    counts = Counter(group(int(row[field])) for row in rows)
    return {label: counts[label] for label in PALETTE}


def coverage_summary(rows):
    return {
        city: {
            "total_cells": len(city_rows),
            "reference_photos": sum(int(row["downloaded_reference_images"]) for row in city_rows),
            "downloaded_photos": sum(int(row["all_downloaded_images"]) for row in city_rows),
            "reference_cell_counts": count_cells(city_rows, "downloaded_reference_images"),
            "downloaded_cell_counts": count_cells(city_rows, "all_downloaded_images"),
        }
        for city in CITIES if (city_rows := [row for row in rows if row["city"] == city])
    }


def label(draw, xy, text, size, color=NAVY, bold=False, anchor="lt"):
    font = ImageFont.truetype(str(FONTS / ("arialbd.ttf" if bold else "arial.ttf")), size)
    draw.text(xy, text, font=font, fill=color, anchor=anchor)


def title(draw, heading, subtitle):
    draw.rectangle((0, 0, 1600, 170), fill=NAVY)
    label(draw, (60, 38), "GEOLOCATE AI  /  МИНСК И ГРОДНО", 20, "#a9ebcd", True)
    label(draw, (60, 77), heading, 42, "#ffffff", True)
    label(draw, (60, 132), subtitle, 21, "#e0eef1")


def draw_grid(draw, boundary, origin_x, rows):
    x0, y0, x1, y1 = boundary.bounds
    w, h = 686, 500
    scale = min(w / (x1 - x0), h / (y1 - y0))

    def project(seq):
        return [(origin_x + w / 2 + (x - (x0 + x1) * .5) * scale,
                 330 + h / 2 - (y - (y0 + y1) * .5) * scale) for x, y in seq]

    for row in rows:
        x, y = map(int, row["grid_cell_1km"].split("_"))
        region = boundary.intersection(box(x * 1000, y * 1000, (x + 1) * 1000, (y + 1) * 1000))
        color = PALETTE[group(int(row["downloaded_reference_images"]))]
        for piece in shapely.get_parts(region):
            if piece.geom_type == "Polygon" and piece.area > 0:
                draw.polygon(project(piece.exterior.coords), fill=color, outline="#ffffff")
                for hole in piece.interiors:
                    draw.polygon(project(hole.coords), fill="#ffffff")


def plot_coverage(rows, summary):
    image = Image.new("RGB", (1600, 900), "#ffffff")
    draw = ImageDraw.Draw(image)
    title(draw, "Покрытие уличными фотографиями", "Сетка 1 × 1 км в административных границах городов")
    for i, (group_name, color) in enumerate(PALETTE.items()):
        x = 62 + i * 256
        draw.rounded_rectangle((x, 204, x + 30, 224), radius=5, fill=color)
        label(draw, (x + 41, 203), f"{group_name} фото в ячейке", 20)
    for i, city in enumerate(CITIES):
        x = 60 + 770 * i
        stats = summary[city]
        counts = stats["reference_cell_counts"]
        at_least_10 = counts["10–14"] + counts["15+"]
        label(draw, (x, 255), CITY_LABELS[city], 29, NAVY, True)
        label(draw, (x, 296), f"{at_least_10} из {stats['total_cells']} ячеек содержат 10+ кадров", 20, MUTED)
        boundary, _ = projected_boundary(city)
        draw_grid(draw, boundary, x, [row for row in rows if row["city"] == city])
    label(draw, (60, 861), "В подсчёте для индекса исключены целые серии, зарезервированные для валидации и теста.", 18, MUTED)
    image.save(REPORT / "coverage_map.png")


def plot_test():
    path = REPORT / "test_metrics.json"
    if not path.is_file():
        return
    metrics = json.loads(path.read_text(encoding="utf-8"))
    cold = json.loads((REPORT / "test_cold_areas_metrics.json").read_text(encoding="utf-8"))
    overall = metrics["overall"]
    image = Image.new("RGB", (1600, 900), "#ffffff")
    draw = ImageDraw.Draw(image)
    title(draw, "Локализация после расширения покрытия",
          f"{overall['images']} тестовых снимков Mapillary из серий, исключённых из индекса")
    names = [("Прежний индекс v2", "#6e869b", overall["v2_baseline_errors"]),
             ("Новый индекс · все районы", "#087466", overall["errors"]),
             ("Новый индекс · районы исключены", "#a45336", cold["overall"]["errors"])]
    for i, (name, color, data) in enumerate(names):
        x = 60 + i * 500
        draw.rounded_rectangle((x, 215, x + 480, 390), radius=17, fill=PALE)
        label(draw, (x + 23, 240), name, 20, NAVY, True)
        km = f"{data['median_m'] / 1000:.2f}".replace(".", ",")
        label(draw, (x + 23, 284), f"{km} км", 42, color, True)
        label(draw, (x + 23, 345), "Медианная ошибка", 21, MUTED)
    for j, (limit, caption) in enumerate((("1000", "До 1 км"), ("5000", "До 5 км"))):
        x = 60 + j * 770
        label(draw, (x, 450), caption, 30, NAVY, True)
        for i, (_, color, data) in enumerate(names):
            count = data["within"][limit]
            y = 510 + i * 58
            end = x + 620 * count / overall["images"]
            if count:
                draw.rounded_rectangle((x, y, end, y + 31), radius=5, fill=color)
            label(draw, (end + 10, y + 4), f"{count} из {overall['images']}", 20, color, True)
    label(draw, (60, 750), "Покрытый район может содержать кадры других серий. В отдельной проверке весь тестовый район убран из индекса.", 20, MUTED)
    label(draw, (60, 791), "Ошибка измеряется от предсказанной точки до координат снимка в Mapillary.", 20, MUTED)
    image.save(REPORT / "test_comparison.png")


if __name__ == "__main__":
    rows = read_rows(REPORT / "coverage_by_cell.csv")
    summary = coverage_summary(rows)
    (REPORT / "coverage_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_coverage(rows, summary)
    plot_test()
