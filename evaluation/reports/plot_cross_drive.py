"""Export a paired Minsk holdout comparison."""
import argparse

from PIL import Image, ImageDraw

from evaluation.plot_release_holdouts import BLUE, GRID, NAVY, TEAL, label, load
from utils import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", choices=("training", "mirror"), default="training")
    args = parser.parse_args()
    if args.comparison == "mirror":
        folder, heading, candidate = "belarus_mirror", "Минск  ·  проверка зеркального кадра", "С зеркальным кадром"
    else:
        folder, heading, candidate = "belarus_cross_drive", "Минск  ·  проверка дообучения DINOv2 + VLAD", "Кандидат после обучения"
    visual = Image.new("RGB", (1320, 665), "#ffffff")
    draw = ImageDraw.Draw(visual)
    draw.rectangle((0, 0, 1320, 140), fill=NAVY)
    label(draw, (54, 25), heading, 36, bold=True, fill="white")
    label(draw, (54, 86), "Медианная ошибка на двух независимых выборках", fill="#ccdee6")
    x0, width, end = 395, 720, 3.5
    for kilometre in (0, 1, 2, 3):
        x = round(x0 + width * kilometre / end)
        draw.line((x, 193, x, 537), fill=GRID if kilometre != 1 else "#bb7e54", width=2)
        label(draw, (x, 163), f"{kilometre} км", 18)
    for i, (filename, name, size) in enumerate((
        ("test.json", "Прежний тест", 300), ("fresh.json", "Новые серии", 30)
    )):
        report = load(f"{folder}/{filename}")
        values = report.get("test", report)["by_city"]["Minsk"]
        row = 211 + 168 * i
        label(draw, (54, row), name, 25, bold=True)
        counts = " → ".join(str(values[key]["within"]["1000"]) for key in ("before", "after"))
        label(draw, (54, row + 42), f"В 1 км   {counts} из {size}", 20, fill=BLUE)
        for j, (key, color) in enumerate((("before", BLUE), ("after", TEAL))):
            kilometres = values[key]["median_m"] / 1000
            y = row + 51 * j
            x = round(x0 + width * kilometres / end)
            draw.rounded_rectangle((x0, y, x, y + 34), radius=9, fill=color)
            label(draw, (x + 15, y + 5), f"{kilometres:.2f} км".replace(".", ","), 21, bold=True)
    for x, color, title in ((54, BLUE, "Текущий поиск"), (300, TEAL, candidate)):
        draw.rounded_rectangle((x, 564, x + 26, 583), radius=4, fill=color)
        label(draw, (x + 39, 562), title, 20)
    label(draw, (54, 615), "Вертикальная линия показывает целевую ошибку 1 км. Кандидат проверен отдельно от приложения.", 18)
    visual.save(ROOT / "output" / folder / "minsk_comparison.png")


if __name__ == "__main__":
    main()
