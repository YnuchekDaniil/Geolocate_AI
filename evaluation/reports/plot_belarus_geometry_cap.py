"""Export the five live cases affected by the distance cap."""
from PIL import Image, ImageDraw

from evaluation.plot_release_holdouts import BLUE, GRID, NAVY, TEAL, label, load
from utils import ROOT


def main():
    cases = load("belarus_geometry_cap/recovered_live_cases.json")
    image = Image.new("RGB", (1320, 265 + 100 * len(cases)), "#ffffff")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 1320, 140), fill=NAVY)
    label(draw, (54, 25), "Минск  ·  геометрически подтверждённые точки", 35, bold=True, fill="white")
    label(draw, (54, 86), "Живой повтор пяти случаев, где срабатывало ограничение на сдвиг", fill="#ccdee6")
    start, width, max_m = 286, 760, 13000
    for metres in (0, 1000, 3000, 6000, 9000, 12000):
        x = round(start + width * metres / max_m)
        draw.line((x, 183, x, 178 + 100 * len(cases)), fill="#b97c51" if metres == 1000 else GRID, width=2)
        label(draw, (x, 155), f"{metres // 1000} км", 18)
    for i, row in enumerate(cases):
        y = 201 + i * 100
        group = "Валидация" if row["split"] == "val" else "Контроль"
        label(draw, (54, y), f"{group} · кадр {i + 1}", 21, bold=True)
        for j, (field, color) in enumerate((("before_m", BLUE), ("after_m", TEAL))):
            metres = row[field]
            x = start + max(3, round(width * metres / max_m))
            line = y + 34 * j
            draw.rounded_rectangle((start, line, x, line + 19), radius=7, fill=color)
            label(draw, (x + 13, line), f"{metres:,.0f} м".replace(",", " "), 20, bold=True)
    legend_y = image.height - 65
    for x, color, text in ((54, BLUE, "До исправления"), (310, TEAL, "С сохранением геометрической точки")):
        draw.rounded_rectangle((x, legend_y + 3, x + 24, legend_y + 21), radius=4, fill=color)
        label(draw, (x + 36, legend_y), text, 20)
    image.save(ROOT / "output/belarus_geometry_cap/live_comparison.png")


if __name__ == "__main__":
    main()
