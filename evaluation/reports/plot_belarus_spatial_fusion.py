import json

from PIL import Image, ImageDraw

from evaluation.benchmark_belarus_spatial_fusion import REPORT
from evaluation.plot_city_coverage import CITY_LABELS, MUTED, NAVY, PALE, label, title


def plot():
    data = json.loads((REPORT / "test.json").read_text(encoding="utf-8"))
    image = Image.new("RGB", (1600, 900), "white")
    draw = ImageDraw.Draw(image)
    title(draw, "Совместный поиск DINOv2 и EigenPlaces",
          f"{data['images']} контрольных фото Минска и Гродно  •  Координаты сверены с GPS")
    base, new = "#58758f", "#087466"
    for x, key, name, color in ((65, "before", "Эпоха 120", base), (440, "after", "Совместный поиск", new)):
        draw.rounded_rectangle((x, 211, x + 351, 349), radius=14, fill=PALE)
        label(draw, (x + 19, 231), name, 21, NAVY, True)
        median = f"{data[key]['median_m'] / 1000:.2f}".replace(".", ",")
        label(draw, (x + 19, 270), f"{median} км", 36, color, True)
        label(draw, (x + 19, 317), "Медианная ошибка", 17, MUTED)
    for i, (limit, name) in enumerate((("100", "До 100 м"), ("500", "До 500 м"), ("1000", "До 1 км"), ("2000", "До 2 км"))):
        y = 405 + i * 84
        label(draw, (65, y), name, 22, NAVY, True)
        for row, (key, color) in enumerate((("before", base), ("after", new))):
            count = data[key]['within'][limit]
            x = 251 + count * 1.48
            yy = y + row * 22
            draw.rounded_rectangle((251, yy, x, yy + 15), 4, fill=color)
            label(draw, (x + 9, yy), str(count), 17, color, True)
    draw.rounded_rectangle((861, 211, 1535, 745), radius=17, fill=PALE)
    label(draw, (896, 246), "Попадания в пределах 1 км", 28, NAVY, True)
    for i, (city, part) in enumerate(data["by_city"].items()):
        y = 330 + i * 67
        old, better = (part[k]["within"]["1000"] for k in ("before", "after"))
        label(draw, (896, y), CITY_LABELS[city], 22, NAVY, True)
        label(draw, (1500, y), f"{old} → {better}", 22, NAVY, True, anchor="rt")
    for i, (name, key) in enumerate((("Исправлено промахов", "rescued"), ("Потеряно попаданий", "regressed"))):
        y = 544 + i * 57
        label(draw, (896, y), name, 21, MUTED)
        label(draw, (1500, y), str(data[key]), 22, NAVY, True, anchor="rt")
    label(draw, (65, 844), "Параметры выбраны на 294 валидационных фото. Геометрически подтверждённые точки сохранены.", 20, MUTED)
    image.save(REPORT / "comparison.png")


if __name__ == "__main__":
    plot()
