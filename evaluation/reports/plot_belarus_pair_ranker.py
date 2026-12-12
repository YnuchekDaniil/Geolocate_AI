import json

import numpy as np
from PIL import Image, ImageDraw

from evaluation.city_coverage import read_rows
from evaluation.plot_city_coverage import CITY_LABELS, MUTED, NAVY, PALE, label, title
from evaluation.train_belarus_pair_ranker import REPORT


def plot():
    test = json.loads((REPORT / "test.json").read_text(encoding="utf-8"))
    validation = json.loads((REPORT / "validation.json").read_text(encoding="utf-8"))
    rows = read_rows(REPORT / "predictions.csv")
    image = Image.new("RGB", (1600, 900), "white")
    draw = ImageDraw.Draw(image)
    title(draw, "Обучаемое ранжирование геолокации",
          f"{validation['training_queries']} фото для обучения  •  {validation['queries']} для настройки  •  {test['images']} для проверки")
    base, learned = "#58758f", "#087466"
    label(draw, (67, 212), "Доля фотографий в пределах заданной ошибки", 25, NAVY, True)
    x0, x1, y0, y1 = 130, 945, 685, 285
    for percent in range(0, 81, 20):
        y = y0 - (y0 - y1) * percent / 80
        draw.line((x0, y, x1, y), fill="#dbe4e8", width=2)
        label(draw, (x0 - 14, y), f"{percent}%", 17, MUTED, anchor="rm")
    for km in range(6):
        x = x0 + (x1 - x0) * km / 5
        label(draw, (x, y0 + 21), f"{km} км", 17, MUTED, anchor="mt")
    limits = np.linspace(0, 5000, 251)
    for i, (key, name, color) in enumerate((("baseline_error_m", "Эпоха 120", base),
                                            ("final_error_m", "После ранжирования", learned))):
        error = np.sort([float(row[key]) for row in rows])
        curve = np.searchsorted(error, limits, side="right") / len(error)
        points = list(zip(x0 + (x1 - x0) * limits / 5000, y0 - (y0 - y1) * curve / 0.80, strict=True))
        draw.line(points, fill=color, width=5 if i == 0 else 3)
        x = 130 + 230 * i
        draw.line((x, 755, x + 35, 755), fill=color, width=5)
        label(draw, (x + 45, 755), name, 19, NAVY, anchor="lm")
    draw.rounded_rectangle((1000, 212, 1535, 759), radius=17, fill=PALE)
    label(draw, (1034, 245), "Попадания в пределах 1 км", 24, NAVY, True)
    for i, (name, part) in enumerate([("Оба города", test), *[(CITY_LABELS[c], p) for c, p in test["by_city"].items()]]):
        y = 309 + i * 61
        old, new = (part[key]["within"]["1000"] for key in ("before", "after"))
        label(draw, (1034, y), name, 21, NAVY, True)
        label(draw, (1500, y), f"{old} → {new}", 21, NAVY, True, anchor="rt")
    for i, (name, number) in enumerate((("Изменено прогнозов", test['changed']), ("Исправлено промахов", test['rescued']),
                                       ("Потеряно попаданий", test['regressed']))):
        y = 535 + i * 55
        label(draw, (1034, y), name, 20, MUTED)
        label(draw, (1500, y), str(number), 20, NAVY, True, anchor="rt")
    label(draw, (66, 841), "Сравнение на одних и тех же снимках. Серии обучения исключены из контрольной выборки.", 20, MUTED)
    image.save(REPORT / "comparison.png")


if __name__ == "__main__":
    plot()
