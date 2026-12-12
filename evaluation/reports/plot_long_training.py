import json

from PIL import Image, ImageDraw

from evaluation.benchmark_long_training import CHECKED, REPORT
from evaluation.plot_city_coverage import MUTED, NAVY, PALE, label, title

TEAL, BLUE, PURPLE = "#087466", "#52718b", "#69568d"


def curve(draw, box, values, color, formatter, dots=True):
    left, top, right, bottom = box
    numbers = [y for _, y in values]
    low, high = min(numbers), max(numbers)
    spread = max(high - low, abs(high) * .025, .001)
    low, high = max(0, low - .10 * spread), high + .14 * spread
    start, end = 40, 120
    for fraction in (0, .5, 1):
        y = top + fraction * (bottom - top)
        draw.line((left, y, right, y), fill="#dce6ed", width=1)
        label(draw, (left - 12, y - 9), formatter(high - (high - low) * fraction), 15, MUTED, anchor="rt")
    for epoch in (40, 60, 80, 100, 120):
        x = left + (right - left) * (epoch - start) / (end - start)
        label(draw, (x, bottom + 10), str(epoch), 15, MUTED, anchor="mt")
    path = [(left + (right - left) * (epoch - start) / (end - start),
             bottom - (bottom - top) * (value - low) / (high - low)) for epoch, value in values]
    draw.line(path, fill=color, width=4)
    if dots:
        for x, y in path:
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)


def plot():
    val = json.loads(CHECKED.read_text(encoding="utf-8"))
    test = json.loads((REPORT / "test.json").read_text(encoding="utf-8"))
    history = json.loads((REPORT / "training.json").read_text(encoding="utf-8"))
    image = Image.new("RGB", (1600, 1000), "white")
    draw = ImageDraw.Draw(image)
    title(draw, "Геолокация от 40-й до 120-й эпохи",
          f"{val['images']} фото на валидации  •  {test['images']} на контроле  •  Один каталог для всех чекпойнтов")
    label(draw, (62, 216), "Обучающая ошибка", 24, NAVY, True)
    label(draw, (833, 216), "Попадания координат в радиус 1 км", 24, NAVY, True)
    loss = [(history["start_epoch"] + r["offset"], r["loss"]) for r in history["history"]]
    hits = [(r["epoch"], r["fixed"]["within"]["1000"]) for r in val["trajectory"]]
    retrieval = [(r["epoch"], r["diagnosis"]["top20_within_1km"]) for r in val["trajectory"]]
    curve(draw, (132, 265, 730, 440), loss, PURPLE, lambda value: f"{value:.2f}", dots=False)
    curve(draw, (895, 265, 1495, 440), hits, TEAL, lambda value: f"{value:.0f}")
    label(draw, (62, 522), "Близкий эталон среди первых 20", 24, NAVY, True)
    curve(draw, (132, 570, 730, 725), retrieval, BLUE, lambda value: f"{value:.0f}")
    labels = [
        ("Эпоха 40", "epoch40"), ("Прежний короткий цикл", "previous_short"),
        (f"Выбрана эпоха {test['selection']['epoch']}", "selected"), ("Эпоха 120", "epoch120"),
    ]
    label(draw, (833, 522), "Контроль на 600 фото", 24, NAVY, True)
    for i, (caption, key) in enumerate(labels):
        y = 566 + 60 * i
        value = test["results"][key]["errors"]
        draw.rounded_rectangle((833, y, 1536, y + 47), radius=8, fill=PALE)
        label(draw, (851, y + 11), caption, 20, NAVY, True)
        label(draw, (1515, y + 11), f"{value['within']['1000']} до 1 км  ·  {value['within']['500']} до 500 м",
              20, TEAL if key == "selected" else BLUE, True, anchor="rt")
    rho = val["spearman"]["epoch_vs_hits_1km"]
    if rho is not None:
        value = f"{rho:+.2f}".replace(".", ",")
        label(draw, (62, 831), f"Эпохи и попадания до 1 км  ·  ρ Спирмена {value}", 22, NAVY, True)
    label(draw, (62, 887), "Кривые точности используют одну и ту же конфигурацию поиска. Чекпойнт выбран по валидации.",
          19, MUTED)
    label(draw, (62, 928), "Эпохи 41–120 начинаются с прежних весов эпохи 40 и нового состояния оптимизатора.", 19, MUTED)
    image.save(REPORT / "epoch_analysis.png")


if __name__ == "__main__":
    plot()
