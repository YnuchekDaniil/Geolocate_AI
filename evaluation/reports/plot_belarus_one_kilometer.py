import json

import numpy as np
from PIL import Image, ImageDraw

from evaluation.city_coverage import read_rows
from evaluation.plot_city_coverage import MUTED, NAVY, PALE, label, title
from utils import ROOT

OUTPUT = ROOT / "output"


def plot():
    series = []
    for folder, name, color in (("belarus_spatial_fusion", "Текущий поиск", "#4c6980"),
                                ("belarus_multiview", "Три области фото", "#ad622b"),
                                ("belarus_salad", "Поиск с SALAD", "#087466"),
                                ("belarus_salad_ranker", "Ранжирование трёх моделей", "#6646a3")):
        path = OUTPUT / folder
        if not (path / "test.json").is_file():
            continue
        stats = json.loads((path / "test.json").read_text(encoding="utf-8"))["after"]
        errors = np.sort([float(row["final_error_m"]) for row in read_rows(path / "predictions.csv")])
        series.append((name, color, stats, errors))
    if len(series) < 2:
        raise ValueError("Need at least one result in addition to the baseline")

    image = Image.new("RGB", (1600, 900), "white")
    draw = ImageDraw.Draw(image)
    title(draw, "Цель — медианная ошибка до 1 км", f"{len(series[0][-1])} контрольных фото Минска и Гродно  •  Один и тот же набор")
    label(draw, (65, 211), "Доля снимков в пределах заданной ошибки", 25, NAVY, True)
    x0, x1, y0, y1 = 123, 954, 712, 285
    maximum = max(70, round(10 * max(np.mean(errors <= 3000) for *_, errors in series) + 0.5) * 10)
    for level in range(0, maximum + 1, 10):
        y = y0 - (y0 - y1) * level / maximum
        draw.line((x0, y, x1, y), fill="#8399a6" if level == 50 else "#dbe4e8", width=2)
        label(draw, (x0 - 15, y), f"{level}%", 17, MUTED, anchor="rm")
    for km in range(4):
        x = x0 + (x1 - x0) * km / 3
        label(draw, (x, y0 + 18), f"{km} км", 17, MUTED, anchor="mt")
        if km == 1:
            draw.line((x, y0, x, y1), fill="#8399a6", width=2)
    limits = np.linspace(0, 3000, 301)
    draw.rounded_rectangle((1012, 221, 1535, 770), radius=17, fill=PALE)
    label(draw, (1048, 250), "Итоги на 600 фото", 25, NAVY, True)
    for j, (name, color, info, errors) in enumerate(series):
        curve = np.searchsorted(errors, limits, side="right") / len(errors)
        draw.line(list(zip(x0 + (x1 - x0) * limits / 3000, y0 - (y0 - y1) * curve * 100 / maximum, strict=True)),
                  fill=color, width=4)
        y = 323 + 126 * j
        label(draw, (1048, y), name, 23, color, True)
        median = f"{info['median_m'] / 1000:.2f}".replace(".", ",")
        hit = info["within"]["1000"]
        label(draw, (1048, y + 45), f"Медиана {median} км   ·   До 1 км: {hit}", 20, MUTED)
    label(draw, (65, 835), "Пересечение линий 1 км и 50% отмечает целевую точку.", 20, MUTED)
    folder = OUTPUT / "belarus_one_kilometer"
    folder.mkdir(exist_ok=True)
    image.save(folder / "comparison.png")


if __name__ == "__main__":
    plot()
