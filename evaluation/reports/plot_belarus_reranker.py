import argparse
import json
import math

import numpy as np
from PIL import Image, ImageDraw

from evaluation.belarus_rerank_evidence import REPORT
from evaluation.city_coverage import read_rows
from evaluation.plot_city_coverage import CITY_LABELS, MUTED, NAVY, PALE, label, title

COLORS = ("#657f95", "#087466")
GAIN_REPORT = REPORT.with_name("belarus_reranker_gain")


def plot(report):
    data = json.loads((report / "test.json").read_text(encoding="utf-8"))
    val = json.loads((report / "validation.json").read_text(encoding="utf-8"))
    old, new = data["before"], data["after"]
    n = data["images"]
    image = Image.new("RGB", (1600, 900), "#ffffff")
    draw = ImageDraw.Draw(image)
    title(draw, "Что изменило переранжирование кандидатов",
          f"Те же {n} тестовых снимков • {val['training_queries']} обучающих запросов • {val['validation_queries']} на валидации")
    colors = COLORS
    for i, (name, metrics) in enumerate((("Предыдущий поиск", old), ("После переранжирования", new))):
        x = 55 + 470 * i
        draw.rounded_rectangle((x, 212, x + 446, 371), 16, fill=PALE)
        label(draw, (x + 22, 234), name, 21, NAVY, True)
        km = f"{metrics['median_m'] / 1000:.2f}".replace(".", ",")
        label(draw, (x + 21, 276), f"{km} км", 41, colors[i], True)
        label(draw, (x + 22, 332), "Медианная ошибка", 19, MUTED)
    label(draw, (55, 426), "Попадания в заданный радиус", 28, NAVY, True)
    for i, (name, threshold) in enumerate((("До 500 м", "500"), ("До 1 км", "1000"), ("До 5 км", "5000"))):
        y = 491 + i * 93
        label(draw, (55, y), name, 19, NAVY, True)
        for j, metrics in enumerate((old, new)):
            count = metrics["within"][threshold]
            top = y + 28 + j * 23
            x1 = 220 + 570 * count / n
            draw.rounded_rectangle((220, top, 790, top + 17), 4, fill=PALE)
            if count:
                draw.rounded_rectangle((220, top, x1, top + 17), 4, fill=colors[j])
            label(draw, (x1 + 9, top), str(count), 18, colors[j], True)
    x = 1000
    label(draw, (x, 219), "Что изменилось в радиусе 1 км", 25, NAVY, True)
    for i, (name, count, color) in enumerate((
        ("Точка стала ближе километра", data["rescued"], colors[1]),
        ("Точка вышла за пределы километра", data["regressed"], "#a64a31"),
    )):
        y = 286 + i * 151
        label(draw, (x, y), name, 20, NAVY, True)
        label(draw, (x, y + 39), str(count), 49, color, True)
    label(draw, (x, 604), "Переранжирование уточняет точку", 20, MUTED)
    label(draw, (x, 637), "в пределах города, выбранного приложением.", 20, MUTED)
    label(draw, (55, 824), "Тестовые серии отделены от обучения. Параметры выбраны на валидационной выборке.", 19, MUTED)
    image.save(report / "reranking.png")
    plot_by_city(report, data)


def plot_by_city(report, data):
    rows = read_rows(report / "test_predictions.csv")
    image = Image.new("RGB", (1600, 900), "#ffffff")
    draw = ImageDraw.Draw(image)
    title(draw, "Распределение ошибки по городам",
          "Высота линии показывает долю снимков, для которых ошибка укладывается в заданное расстояние")
    radii = np.geomspace(50, 30000, 400)
    thresholds = ((50, "50 м"), (100, "100 м"), (500, "500 м"), (1000, "1 км"),
                  (5000, "5 км"), (10000, "10 км"), (30000, "30 км"))
    for offset, (city, city_name) in zip((62, 830), CITY_LABELS.items(), strict=True):
        info = data["by_city"][city]
        city_rows = [row for row in rows if row["city"] == city]
        left, right = offset + 62, offset + 670
        top, bottom = 295, 695

        def x(radius):
            return left + (right - left) * math.log(radius / radii[0]) / math.log(radii[-1] / radii[0])

        label(draw, (offset, 223), f"{city_name}  ·  {info['images']} снимков", 25, NAVY, True)
        for percent in (0, 25, 50, 75, 100):
            y = bottom - (bottom - top) * percent / 100
            draw.line((left, y, right, y), fill=PALE, width=2)
            label(draw, (left - 11, y), f"{percent}%", 16, MUTED, anchor="rm")
        for radius, name in thresholds:
            px = x(radius)
            draw.line((px, top, px, bottom), fill=PALE if radius != 1000 else "#a6bcb8", width=2)
            label(draw, (px, bottom + 17), name, 16, MUTED, anchor="mt")
        for field, color in zip(("baseline_error_m", "final_error_m"), COLORS, strict=True):
            errors = np.sort([float(row[field]) for row in city_rows])
            fraction = np.searchsorted(errors, radii, side="right") / len(errors)
            draw.line([(x(radius), bottom - (bottom - top) * value)
                       for radius, value in zip(radii, fraction, strict=True)], fill=color, width=4)
        before, after = (info[version]["within"]["1000"] for version in ("before", "after"))
        label(draw, (offset, 757), f"В пределах 1 км  ·  {before} → {after} из {info['images']}", 22, NAVY, True)
    for start, caption, color in zip((65, 340), ("Предыдущий поиск", "После переранжирования"), COLORS, strict=True):
        draw.line((start, 847, start + 28, 847), fill=color, width=4)
        label(draw, (start + 39, 847), caption, 19, MUTED, anchor="lm")
    label(draw, (1535, 847), "Расстояние по горизонтали показано в логарифмической шкале.", 17, MUTED, anchor="rm")
    image.save(report / "by_city.png")


def plot_comparison():
    ranking = json.loads((REPORT / "test.json").read_text(encoding="utf-8"))
    gain = json.loads((GAIN_REPORT / "test.json").read_text(encoding="utf-8"))
    n = ranking["images"]
    image = Image.new("RGB", (1600, 900), "#ffffff")
    draw = ImageDraw.Draw(image)
    title(draw, "Точность геолокации после дообучения",
          f"{n} контрольных фото из {n} отдельных серий • 300 снимков Минска и 300 снимков Гродно")
    variants = (("Текущая версия", ranking["before"], "#087466"),
                ("Переранжирование", ranking["after"], "#657f95"),
                ("Коррекция точки", gain["after"], "#69568d"))
    for i, (name, _, color) in enumerate(variants):
        x = 62 + i * 375
        draw.rounded_rectangle((x, 214, x + 15, 230), 3, fill=color)
        label(draw, (x + 28, 211), name, 21, NAVY, True)
    for i, (radius, caption) in enumerate((("100", "До 100 м"), ("500", "До 500 м"),
                                           ("1000", "До 1 км"), ("2000", "До 2 км"))):
        top = 267 + i * 116
        label(draw, (63, top + 11), caption, 22, NAVY, True)
        for j, (_, summary, color) in enumerate(variants):
            count = summary["within"][radius]
            x0, y = 250, top + j * 26
            x1 = x0 + 860 * count / n
            draw.rounded_rectangle((x0, y, x1, y + 17), 4, fill=color)
            label(draw, (x1 + 11, y), str(count), 18, color, True)
    x = 900
    label(draw, (x, 272), "Попадания в радиусе 1 км", 27, NAVY, True)
    for i, (name, result) in enumerate((("Переранжирование", ranking), ("Коррекция точки", gain))):
        top = 341 + i * 130
        draw.rounded_rectangle((x, top, 1529, top + 111), 12, fill=PALE)
        label(draw, (x + 20, top + 18), name, 21, NAVY, True)
        label(draw, (x + 20, top + 58),
              f"Исправлено {result['rescued']} промахов   ·   Потеряно {result['regressed']} попаданий", 20, MUTED)
    label(draw, (x, 668), "Медианная ошибка", 23, NAVY, True)
    for i, (_, summary, color) in enumerate(variants):
        km = f"{summary['median_m'] / 1000:.3f}".replace(".", ",")
        label(draw, (x + i * 209, 709), f"{km} км", 27, color, True)
    label(draw, (63, 830), "Значения на полосах — число снимков. Параметры подобраны на отдельной выборке из 294 кадров.", 20, MUTED)
    image.save(REPORT / "comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--gain", action="store_true")
    modes.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if args.compare:
        plot_comparison()
    else:
        plot(GAIN_REPORT if args.gain else REPORT)
