import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from utils import ROOT
OLD = ROOT / "output" / "belarus_test" / "metrics.json"
NEW = ROOT / "output" / "belarus_v2" / "test_metrics.json"
FONT_DIR = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"

NAVY, MUTED, TEAL, BLUE = "#142b40", "#4c6476", "#087466", "#6e869b"
PALE, GRID, WHITE = "#eef6f4", "#d3e0e8", "#ffffff"


def compare():
    old = json.loads(OLD.read_text(encoding="utf-8"))
    new = json.loads(NEW.read_text(encoding="utf-8"))
    n = new["overall"]["images"]
    if old["overall"]["images"] != n:
        raise ValueError("Models were evaluated on different sample sizes")

    canvas = Image.new("RGB", (1600, 900), WHITE)
    draw = ImageDraw.Draw(canvas)

    def label(x, y, text, size=22, color=NAVY, bold=False, anchor="lt"):
        font = ImageFont.truetype(str(FONT_DIR / ("arialbd.ttf" if bold else "arial.ttf")), size)
        draw.text((x, y), text, font=font, fill=color, anchor=anchor)

    def fmt(value, suffix=""):
        return f"{value:.1f}".replace(".", ",") + suffix

    draw.rectangle((0, 0, 1600, 190), fill=NAVY)
    label(70, 41, "GEOLOCATE AI  /  ЛОКАЛЬНЫЙ ПОИСК", 20, "#a9ebcd", True)
    label(70, 80, "Что изменилось после расширения индекса", 45, WHITE, True)
    label(70, 143, f"{n} тех же тестовых фото  •  Индекс увеличен с {old['train_images']} до {new['train_images']} кадров",
          23, "#d7e8ec")

    for x, color, text in ((71, BLUE, "Исходный VLAD"), (303, TEAL, "Расширенный индекс и обученные модели")):
        draw.rounded_rectangle((x, 223, x + 22, 245), radius=5, fill=color)
        label(x + 34, 223, text, 20)

    def bars(x, width, y, categories, values, maximum, suffix):
        for i, (name, pair) in enumerate(zip(categories, values)):
            row = y + i * 111
            label(x, row, name, 20, NAVY, True)
            for k, (value, color) in enumerate(zip(pair, (BLUE, TEAL))):
                top = row + 31 + k * 28
                end = x + width * value / maximum
                if end > x:
                    draw.rounded_rectangle((x, top, end, top + 20), radius=5, fill=color)
                label(end + 9, top, fmt(value, suffix), 19, color)

    label(70, 295, "Снимки с верно выбранным городом", 29, NAVY, True)
    groups = [("Все фото", "overall"), ("Минск", "Minsk"), ("Гродно", "Grodno")]

    def accuracy(entry, group):
        data = entry[group] if group == "overall" else entry["by_city"][group]
        return 100 * data["city_correct"] / data["images"]

    bars(70, 580, 350, [name for name, _ in groups],
         [[accuracy(entry, group) for entry in (old, new)] for _, group in groups], 100, "%")

    label(830, 295, "Медианная ошибка координат", 29, NAVY, True)
    keys = ["errors", "correct_city_errors"]
    medians = [[entry["overall"][key]["median_m"] / 1000 for entry in (old, new)] for key in keys]
    bars(830, 580, 350, ["Все фото", "Только фото с верно выбранным городом"], medians,
         max(value for pair in medians for value in pair) * 1.03, " км")

    draw.rounded_rectangle((70, 712, 1530, 821), radius=17, fill=PALE)
    before = old["overall"]["errors"]["within"]
    after = new["overall"]["errors"]["within"]
    label(93, 733, f"В радиусе 1 км    {before['1000']} → {after['1000']} из {n}", 25, TEAL, True)
    label(650, 733, f"В радиусе 5 км    {before['5000']} → {after['5000']} из {n}", 25, TEAL, True)
    label(93, 783, "Ошибка измерялась относительно координат Mapillary. Тестовые районы и серии исключены из индекса.",
          20, MUTED)
    draw.line((70, 851, 1530, 851), fill=GRID, width=2)
    label(70, 866, "DINOv2 Small + VLAD  /  Пространственно отложенная выборка v2", 17, MUTED)
    canvas.save(NEW.with_name("comparison.png"))


if __name__ == "__main__":
    compare()
