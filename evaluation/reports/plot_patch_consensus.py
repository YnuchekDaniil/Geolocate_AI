import json

from PIL import Image, ImageDraw

from evaluation.patch_consensus_belarus import REPORT
from evaluation.plot_city_coverage import CITY_LABELS, MUTED, NAVY, PALE, label, title


def plot():
    validation = json.loads((REPORT / "validation.json").read_text(encoding="utf-8"))
    data = json.loads((REPORT / "test.json").read_text(encoding="utf-8"))
    image = Image.new("RGB", (1600, 900), "white")
    draw = ImageDraw.Draw(image)
    title(draw, "Проверка кандидатов по локальным признакам DINOv2",
          f"{validation['queries']} фото на валидации  •  {data['images']} контрольных фото  •  До 20 кандидатов на снимок")
    for offset, key, header, color in ((65, "before", "Эпоха 120", "#58758f"), (445, "after", "С локальной проверкой", "#087466")):
        draw.rounded_rectangle((offset, 220, offset + 352, 357), radius=14, fill=PALE)
        label(draw, (offset + 15, 240), header, 20, NAVY, True)
        median = f"{data[key]['median_m'] / 1000:.2f}".replace(".", ",")
        label(draw, (offset + 15, 278), f"{median} км", 36, color, True)
        label(draw, (offset + 15, 326), "Медианная ошибка", 17, MUTED)
    for i, (limit, description) in enumerate((("100", "До 100 м"), ("500", "До 500 м"), ("1000", "До 1 км"), ("2000", "До 2 км"))):
        y = 407 + i * 88
        label(draw, (65, y), description, 22, NAVY, True)
        for j, (part, color) in enumerate((("before", "#58758f"), ("after", "#087466"))):
            count = data[part]["within"][limit]
            x = 260 + 565 * count / data["images"]
            draw.rounded_rectangle((260, y + j * 21, x, y + j * 21 + 14), 4, fill=color)
            label(draw, (x + 10, y + j * 21), str(count), 17, color, True)
    draw.rounded_rectangle((870, 220, 1535, 737), radius=17, fill=PALE)
    label(draw, (904, 254), "Попадания в радиусе 1 км", 27, NAVY, True)
    for i, (city, entry) in enumerate(data["by_city"].items()):
        y = 347 + i * 75
        before, after = (entry[k]["within"]["1000"] for k in ("before", "after"))
        label(draw, (904, y), CITY_LABELS[city], 23, NAVY, True)
        label(draw, (1497, y), f"{before} → {after}", 23, NAVY, True, anchor="rt")
    label(draw, (904, 566), f"Изменено точек   {data['changed']}", 23, NAVY, True)
    label(draw, (904, 625), f"Исправлено промахов   {data['rescued']}   ·   Потеряно попаданий   {data['regressed']}",
          20, MUTED)
    label(draw, (65, 845), "Новая точка требует согласия кадров из двух независимых серий. Пороги настроены на валидации.",
          20, MUTED)
    image.save(REPORT / "test_comparison.png")


if __name__ == "__main__":
    plot()
