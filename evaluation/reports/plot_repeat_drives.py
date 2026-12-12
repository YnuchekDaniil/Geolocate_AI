import json

import numpy as np
import shapely
from PIL import Image, ImageDraw

from evaluation.build_repeat_drives import NEW_PAIRS, downloaded
from evaluation.city_coverage import projected_boundary
from evaluation.plot_city_coverage import CITY_LABELS, MUTED, NAVY, PALE, label, title
from evaluation.repeat_drives import REPORT

TEAL, BLUE = "#087466", "#68849b"
PURPLE = "#6a558b"


def map_plot(dataset, rows=None, pairs=NEW_PAIRS, report=REPORT, street_gaps=False):
    if rows is None:
        rows = downloaded()
    with np.load(pairs, allow_pickle=False) as data:
        confirmed = set(data["ids"][np.unique(data["edges"])])
    image = Image.new("RGB", (1600, 900), "white")
    draw = ImageDraw.Draw(image)
    heading = "Покрытие улиц Минска и Гродно" if street_gaps else "Новые ракурсы Минска и Гродно"
    subtitle = ("Новые кадры для участков с малым числом эталонов" if street_gaps
                else "Повторные проезды по районам с недостатком визуальных совпадений")
    title(draw, heading, subtitle)
    for x, color, wording in ((62, BLUE, "Скачанный кадр"), (405, TEAL, "Кадр с подтверждённым совпадением сцены")):
        draw.ellipse((x, 201, x + 13, 214), fill=color)
        label(draw, (x + 25, 199), wording, 21, MUTED)
    for i, (city, info) in enumerate(dataset["by_city"].items()):
        left = 60 + 770 * i
        boundary, converter = projected_boundary(city)
        x0, y0, x1, y1 = boundary.bounds
        zoom = min(680 / (x1 - x0), 480 / (y1 - y0))

        def project(east, north):
            return left + 340 + (east - (x0 + x1) / 2) * zoom, 560 - (north - (y0 + y1) / 2) * zoom

        label(draw, (left, 257), CITY_LABELS[city], 30, NAVY, True)
        label(draw, (left, 297), f"{info['downloaded']} новых кадров из {info['series']} серий", 21, MUTED)
        for polygon in shapely.get_parts(boundary):
            if polygon.geom_type != "Polygon":
                continue
            draw.polygon([project(e, n) for e, n in polygon.exterior.coords], fill=PALE, outline="#adc2cb")
            for hole in polygon.interiors:
                draw.polygon([project(e, n) for e, n in hole.coords], fill="white")
        city_rows = [row for row in rows if row["city"] == city]
        city_rows.sort(key=lambda r: r["image_id"] in confirmed)
        for row in city_rows:
            xy = converter.transform(float(row["longitude"]), float(row["latitude"]))
            x, y = project(*xy)
            matched = row["image_id"] in confirmed
            radius = 3 if matched else 2
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=TEAL if matched else BLUE)
        label(draw, (left, 814), f"Новых подтверждённых пар   {info['verified_pairs']}", 24, TEAL, True)
    image.save(report / ("street_gaps_map.png" if street_gaps else "repeat_drives_map.png"))


def test_plot(dataset):
    result = json.loads((REPORT / "test.json").read_text(encoding="utf-8"))
    image = Image.new("RGB", (1600, 900), "white")
    draw = ImageDraw.Draw(image)
    title(draw, "Точность после добавления повторных проездов",
          f"{result['images']} контрольных фото  •  {dataset['downloaded']} новых эталонов  •  {dataset['new_verified_pairs']} новых пар")
    variants = (("Исходная модель", result["before"], BLUE),
                ("Новые эталоны", result["variants"]["gallery_only"]["errors"], TEAL),
                ("Дообучение", result["variants"]["trained"]["errors"], PURPLE))
    for i, (heading, stats, color) in enumerate(variants):
        x = 60 + i * 245
        draw.rounded_rectangle((x, 214, x + 223, 348), radius=14, fill=PALE)
        label(draw, (x + 17, 233), heading, 20, NAVY, True)
        middle = f"{stats['median_m'] / 1000:.2f}".replace(".", ",")
        label(draw, (x + 20, 270), f"{middle} км", 34, color, True)
        label(draw, (x + 20, 312), "Медианная ошибка", 17, MUTED)
    for i, (threshold, text) in enumerate((("100", "До 100 м"), ("500", "До 500 м"), ("1000", "До 1 км"), ("2000", "До 2 км"))):
        y = 401 + i * 97
        label(draw, (60, y), text, 22, NAVY, True)
        for j, (_, stats, color) in enumerate(variants):
            cnt = stats["within"][threshold]
            end = 228 + 550 * cnt / result["images"]
            top = y + j * 19
            draw.rounded_rectangle((228, top, end, top + 14), radius=4, fill=color)
            label(draw, (end + 8, top), str(cnt), 17, color, True)
    draw.rounded_rectangle((840, 214, 1540, 700), radius=18, fill=PALE)
    label(draw, (879, 250), "Попадания в радиусе 1 км", 29, NAVY, True)
    for i, (city, summary) in enumerate(result["by_city"].items()):
        y = 340 + i * 91
        before = summary["before"]["within"]["1000"]
        gallery, trained = (result["variants"][key]["by_city"][city]["within"]["1000"]
                            for key in ("gallery_only", "trained"))
        label(draw, (879, y), CITY_LABELS[city], 24, NAVY, True)
        label(draw, (1500, y), f"{before} → {gallery} → {trained} из {summary['images']}", 24, NAVY, True, anchor="rt")
    changed = result["variants"]["trained"]
    label(draw, (879, 555), "После дообучения", 20, PURPLE, True)
    label(draw, (879, 595), f"Исправлено {changed['rescued']} промахов   ·   Потеряно {changed['regressed']} попаданий",
          21, MUTED, True)
    label(draw, (60, 847), "Контрольные серии исключены из сбора и обучения. Параметры выбраны на валидации.", 19, MUTED)
    image.save(REPORT / "test_comparison.png")


if __name__ == "__main__":
    data = json.loads((REPORT / "dataset.json").read_text(encoding="utf-8"))
    map_plot(data)
    if (REPORT / "test.json").is_file():
        test_plot(data)
