import argparse
import json

from PIL import Image, ImageDraw

from evaluation.plot_city_coverage import CITY_LABELS, MUTED, NAVY, PALE, label, title
from evaluation.train_spatial_belarus import REPORT

COLORS = ("#657f95", "#087466")


def plot(use_patch=False):
    validation_file = "query_patch_validation.json" if use_patch else "validation.json"
    test_file = "patch_test.json" if use_patch else "test.json"
    validation = json.loads((REPORT / validation_file).read_text(encoding="utf-8"))
    test = json.loads((REPORT / test_file).read_text(encoding="utf-8"))
    image = Image.new("RGB", (1600, 900), "white")
    draw = ImageDraw.Draw(image)
    if use_patch:
        heading = "Дообучение на визуальных фрагментах DINOv2"
        subtitle = (f"{validation['training_photos']} обучающих кадров  •  "
                    f"{validation['reference_photos']:,} эталонов  •  {test['images']} отложенных снимков")
        validation_size = validation["images"]
    else:
        heading = "Пространственное дообучение дескриптора"
        subtitle = (f"{validation['training_images']:,} обучающих кадров  •  "
                    f"{validation['spatial_classes']} пространственных классов  •  {test['images']} отложенных снимков")
        validation_size = validation["validation_images"]
    title(draw, heading, subtitle.replace(",", " "))
    old, new = test["before"], test["after"]
    for i, heading in enumerate(("Текущая модель", "После дообучения")):
        x = 60 + i * 290
        draw.rounded_rectangle((x, 219, x + 16, 235), 3, fill=COLORS[i])
        label(draw, (x + 27, 216), heading, 20, NAVY, True)
    for i, (limit, heading) in enumerate((("100", "До 100 м"), ("500", "До 500 м"), ("1000", "До 1 км"), ("2000", "До 2 км"))):
        y = 286 + i * 110
        label(draw, (60, y), heading, 23, NAVY, True)
        for j, entry in enumerate((old, new)):
            count = entry["within"][limit]
            x = 232 + 572 * (count / test["images"])
            draw.rounded_rectangle((232, y + 25 * j, x, y + 25 * j + 17), 4, fill=COLORS[j])
            label(draw, (x + 10, y + j * 25), str(count), 18, COLORS[j], True)
    draw.rounded_rectangle((870, 219, 1528, 655), 18, fill=PALE)
    label(draw, (900, 251), "Снимки с ошибкой до 1 км", 28, NAVY, True)
    for i, (city, entry) in enumerate(test["by_city"].items()):
        y = 330 + 79 * i
        label(draw, (902, y), CITY_LABELS[city], 25, NAVY, True)
        before, after = (entry[key]["within"]["1000"] for key in ("before", "after"))
        label(draw, (1488, y), f"{before} → {after} из {entry['images']}", 25, NAVY, True, anchor="rt")
    label(draw, (900, 538), f"Исправлено промахов  {test['rescued']}", 23, COLORS[1], True)
    label(draw, (900, 589), f"Потеряно попаданий  {test['regressed']}", 23, "#a64a31", True)
    median = " → ".join(f"{entry['median_m'] / 1000:.2f}".replace(".", ",") for entry in (old, new))
    label(draw, (60, 759), f"Медианная ошибка   {median} км", 27, NAVY, True)
    label(draw, (60, 832), f"Контрольная точка выбрана на {validation_size} валидационных кадрах из отдельных серий.",
          20, MUTED)
    image.save(REPORT / ("patch_training.png" if use_patch else "spatial_training.png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--patch", action="store_true")
    args = parser.parse_args()
    plot(args.patch)
