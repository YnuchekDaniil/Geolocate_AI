import csv
import json
import math
import os
from pathlib import Path

from reportlab.lib.colors import HexColor, white
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

from utils import ROOT
OUTPUT = ROOT / "output"
DATA = OUTPUT / "belarus_test"
REPORT = OUTPUT / "pdf" / "belarus_test_report.pdf"

WIDTH, HEIGHT = 960, 540
NAVY = HexColor("#142B40")
MUTED = HexColor("#4B6170")
TEAL = HexColor("#087466")
VIOLET = HexColor("#7449AA")
ORANGE = HexColor("#A64A31")
GRID = HexColor("#D7E4E8")
PALE = HexColor("#F1F7F6")
CITIES = {"Minsk": "Минск", "Grodno": "Гродно"}


def text(page, x, y, content, size=12, color=NAVY, bold=False, align="left"):
    page.setFillColor(color)
    page.setFont("ArialBold" if bold else "Arial", size)
    draw = {"left": page.drawString, "right": page.drawRightString, "center": page.drawCentredString}[align]
    draw(x, HEIGHT - y, str(content))


def line(page, x1, y1, x2, y2, color=GRID, width=1):
    page.setStrokeColor(color)
    page.setLineWidth(width)
    page.line(x1, HEIGHT - y1, x2, HEIGHT - y2)


def box(page, x, y, width, height, color=PALE, radius=10):
    page.setFillColor(color)
    page.roundRect(x, HEIGHT - y - height, width, height, radius, stroke=0, fill=1)


def dot(page, x, y, color, radius=4, outline=False):
    page.setFillColor(white if outline else color)
    page.setStrokeColor(color)
    page.setLineWidth(1)
    page.circle(x, HEIGHT - y, radius, stroke=int(outline), fill=1)


def percent(numerator, denominator):
    return f"{100 * numerator / denominator:.1f}%".replace(".", ",")


def km(meters):
    return f"{meters / 1000:.2f} км".replace(".", ",")


def page_shell(page, number, title, subtitle):
    box(page, 0, 0, WIDTH, 112, NAVY, 0)
    text(page, 48, 30, "GEOLOCATE AI  /  ПРОВЕРКА ЛОКАЛЬНОГО ПОИСКА", 11, HexColor("#A9EBCD"), True)
    text(page, 48, 67, title, 29, white, True)
    text(page, 48, 92, subtitle, 12, HexColor("#D7E8EC"))
    line(page, 48, 504, 912, 504)
    text(page, 48, 523, "DINOv2 Small + VLAD (32 кластера)  /  Отложенная выборка spatial_splits_v2", 10, MUTED)
    text(page, 912, 523, f"{number} / 3", 10, MUTED, align="right")


def overview(page, summary):
    total = summary["overall"]
    n = total["images"]
    page_shell(page, 1, "Насколько точно приложение находит место",
               f"{n} обычных снимков Mapillary из {total['sequences']} серий и {total['blocks']} тестовых блоков")
    cards = [
        (percent(total["city_correct"], n), f"Выбран верный город · {total['city_correct']} из {n}"),
        (km(total["errors"]["median_m"]), "Медианная ошибка координат"),
        (percent(total["errors"]["within"]["1000"], n), "Снимки с ошибкой до 1 км"),
    ]
    for i, (value, label) in enumerate(cards):
        x = 48 + i * 292
        box(page, x, 135, 280, 83)
        text(page, x + 15, 175, value, 27, TEAL, True)
        text(page, x + 15, 198, label, 12)

    text(page, 48, 254, "Как часто модель путает города", 17, NAVY, True)
    text(page, 237, 281, "Предсказанный город", 10, MUTED, align="center")
    for col, city in enumerate(CITIES):
        text(page, 180 + 114 * col, 300, CITIES[city], 11, NAVY, True, "center")
    for row, actual in enumerate(CITIES):
        y = 308 + 50 * row
        text(page, 48, y + 31, CITIES[actual], 12, NAVY, True)
        for col, predicted in enumerate(CITIES):
            x = 128 + col * 114
            count = summary["confusion"][actual][predicted]
            correct = actual == predicted
            box(page, x, y, 104, 43, PALE if correct else HexColor("#FBEFEA"), 6)
            text(page, x + 52, y + 29, count, 18, TEAL if correct else ORANGE, True, "center")
    text(page, 48, 429, "Строки показывают город из датасета.", 11, MUTED)

    text(page, 420, 254, "Точность по городам", 17, NAVY, True)
    headers = [(420, "Город"), (577, "Фото"), (699, "Верный город"), (810, "Медиана"), (912, "P90")]
    for i, (x, label) in enumerate(headers):
        text(page, x, 297, label, 10, MUTED, True, "left" if i == 0 else "right")
    for i, (city, label) in enumerate(CITIES.items()):
        y = 324 + i * 39
        group = summary["by_city"][city]
        group_n = group["images"]
        line(page, 420, y - 15, 912, y - 15)
        text(page, 420, y + 7, label, 12, NAVY, True)
        for x, value in (
            (577, group_n),
            (699, percent(group["city_correct"], group_n)),
            (810, km(group["errors"]["median_m"])),
            (912, km(group["errors"]["p90_m"])),
        ):
            text(page, x, y + 7, value, 12, align="right")
    text(page, 420, 410, "P90: у 90% снимков ошибка не превышает это значение.", 11, MUTED)
    text(page, 48, 475,
         f"Оценка включает ошибки выбора города. Исключено {summary['excluded_panoramas']} панорам, поскольку индекс построен на обычных фото.",
         11, MUTED)
    page.showPage()


def distance_chart(page, summary):
    total = summary["overall"]
    n = total["images"]
    correct = total["city_correct"]
    page_shell(page, 2, "Сколько снимков укладывается в заданный радиус",
               "Расстояние по поверхности Земли от оценки приложения до координат в датасете Mapillary")
    x0, x1, y0, y1 = 92, 662, 409, 179
    thresholds = tuple(total["errors"]["within"])
    xs = [x0 + i * (x1 - x0) / (len(thresholds) - 1) for i in range(len(thresholds))]
    for tick in range(0, 101, 20):
        y = y0 - (y0 - y1) * tick / 100
        line(page, x0, y, x1, y)
        text(page, x0 - 9, y + 4, f"{tick}%", 10, MUTED, align="right")
    for x, label in zip(xs, ("100 м", "500 м", "1 км", "2 км", "5 км", "10 км")):
        text(page, x, 429, label, 10, MUTED, align="center")
    series = (
        ("Приложение · все фото", total["errors"], n, TEAL),
        ("Центр города · все фото", total["center_baseline_errors"], n, ORANGE),
        ("Приложение · верный город", total["correct_city_errors"], correct, VIOLET),
    )
    for i, (label, group, denominator, color) in enumerate(series):
        points = [(x, y0 - (y0 - y1) * group["within"][key] / denominator)
                  for x, key in zip(xs, thresholds)]
        for first, second in zip(points, points[1:]):
            line(page, *first, *second, color, 2)
        for x, y in points:
            dot(page, x, y, color, 3.5, outline=True)
        x = 93 + i * 192
        dot(page, x, 153, color, 4)
        text(page, x + 9, 157, label, 10, color)

    box(page, 693, 178, 219, 229)
    text(page, 708, 207, "Медианная ошибка", 15, NAVY, True)
    text(page, 708, 236, "Все снимки", 11, MUTED, True)
    text(page, 708, 254, f"Приложение  {km(total['errors']['median_m'])}", 11, TEAL, True)
    text(page, 708, 271, f"Центр города  {km(total['center_baseline_errors']['median_m'])}", 11, ORANGE)
    line(page, 708, 290, 897, 290)
    text(page, 708, 313, f"Верный город · {correct} фото", 11, MUTED, True)
    text(page, 708, 334, f"Приложение  {km(total['correct_city_errors']['median_m'])}", 11, TEAL, True)
    text(page, 708, 351,
         f"Центр города  {km(total['center_baseline_correct_city_errors']['median_m'])}", 11, ORANGE)
    text(page, 48, 463, "Сравнение использует тот же предсказанный город. Центр рассчитан по координатам кадров его обучающей выборки.", 11, MUTED)
    text(page, 48, 480, "Пороговые расстояния по оси X расположены через равные интервалы для сравнения долей.", 10, MUTED)
    page.showPage()


def coordinate_chart(page, x, rows, city):
    correct = [row for row in rows if row["predicted_city"] == city]
    text(page, x, 166, CITIES[city], 16, NAVY, True)
    text(page, x + 420, 166, f"{len(correct)} из {len(rows)} с верным городом", 11, MUTED, align="right")

    list_lat = [float(row["true_latitude"]) for row in rows]
    list_lon = [float(row["true_longitude"]) for row in rows]
    origin_lat = sum(list_lat) / len(rows)
    origin_lon = sum(list_lon) / len(rows)

    def project(lat, lon):
        return ((float(lon) - origin_lon) * 111.196 * math.cos(math.radians(origin_lat)),
                (float(lat) - origin_lat) * 111.196)

    pairs = [
        (project(row["true_latitude"], row["true_longitude"]),
         project(row["predicted_latitude"], row["predicted_longitude"]))
        for row in correct
    ]
    points = [point for pair in pairs for point in pair]
    east_min = min(point[0] for point in points)
    east_max = max(point[0] for point in points)
    north_min = min(point[1] for point in points)
    north_max = max(point[1] for point in points)
    x0, y0, width, height = x + 31, 187, 380, 215
    scale = min((width - 26) / max(1, east_max - east_min), (height - 24) / max(1, north_max - north_min))
    x_middle = (east_min + east_max) / 2
    y_middle = (north_min + north_max) / 2

    def plot(east, north):
        return (x0 + width / 2 + scale * (east - x_middle),
                y0 + height / 2 - scale * (north - y_middle))

    step = next(step for step in (1, 2, 3, 4, 5, 10, 20, 50, 100) if step * scale >= 34)
    box(page, x0, y0, width, height, HexColor("#F7FAFA"), 0)
    for axis, middle, span in ((0, x_middle, width), (1, y_middle, height)):
        lower = math.ceil((middle - span / (2 * scale)) / step)
        upper = math.floor((middle + span / (2 * scale)) / step)
        for tick in range(lower, upper + 1):
            value = tick * step
            if axis == 0:
                xx, _ = plot(value, y_middle)
                line(page, xx, y0, xx, y0 + height)
                text(page, xx, y0 + height + 14, value, 9, MUTED, align="center")
            else:
                _, yy = plot(x_middle, value)
                line(page, x0, yy, x0 + width, yy)
                text(page, x0 - 6, yy + 3, value, 9, MUTED, align="right")

    for actual, predicted in pairs:
        line(page, *plot(*actual), *plot(*predicted), HexColor("#A9B8C7"), 0.45)
    for actual, predicted in pairs:
        dot(page, *plot(*actual), TEAL, 2.1)
        dot(page, *plot(*predicted), VIOLET, 2.4, outline=True)
    text(page, x0, 435, "Север ↑   Восток →   Расстояния в км", 10, MUTED)


def coordinates(page, summary, rows):
    page_shell(page, 3, "Где модель выбирает точку относительно снимка",
               "На схемах показаны кадры с верно выбранным городом. Линия соединяет координаты одного снимка.")
    for i, (label, color, outline) in enumerate((
        ("Координаты Mapillary", TEAL, False), ("Оценка приложения", VIOLET, True)
    )):
        x = 617 + i * 148
        dot(page, x, 134, color, 3.5, outline)
        text(page, x + 9, 138, label, 10, MUTED)
    for i, city in enumerate(CITIES):
        coordinate_chart(page, 48 + i * 444, [row for row in rows if row["true_city"] == city], city)
    total = summary["overall"]
    text(page, 48, 461,
         f"Вне схемы {total['images'] - total['city_correct']} снимков с ошибкой выбора города. Они учтены в общих метриках на страницах 1 и 2.",
         10, MUTED)
    text(page, 48, 478, "Между тестом, обучением и валидацией нет общих фото, серий, ячеек 1 км и тестовых блоков 5 км.", 10, MUTED)
    page.showPage()


def main():
    fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    pdfmetrics.registerFont(TTFont("Arial", str(fonts / "arial.ttf")))
    pdfmetrics.registerFont(TTFont("ArialBold", str(fonts / "arialbd.ttf")))
    summary = json.loads((DATA / "metrics.json").read_text(encoding="utf-8"))
    with (DATA / "predictions.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != summary["overall"]["images"]:
        raise ValueError("Prediction and summary counts differ")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    page = canvas.Canvas(str(REPORT), pagesize=(WIDTH, HEIGHT))
    page.setTitle("GeoLocate AI - Проверка локальной геолокации")
    overview(page, summary)
    distance_chart(page, summary)
    coordinates(page, summary, rows)
    page.save()


if __name__ == "__main__":
    main()
