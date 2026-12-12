import json

import numpy as np
from PIL import Image, ImageDraw

from evaluation.build_repeat_drives import downloaded
from evaluation.finetune_belarus import coordinates_in_meters
from evaluation.mine_geometric_pairs import DENSE
from evaluation.plot_city_coverage import CITY_LABELS, MUTED, NAVY, PALE, label, title
from evaluation.plot_repeat_drives import map_plot
from evaluation.street_gaps import PLAN, REPORT
from evaluation.train_street_gaps import GALLERY, MATCHED
from models.repeat_drives import GALLERY as REPEAT_GALLERY


def dataset_report():
    dataset = json.loads((REPORT / "dataset.json").read_text(encoding="utf-8"))
    rows = downloaded(PLAN)
    map_plot(dataset, rows, MATCHED, REPORT, street_gaps=True)
    parts = []
    for path in (DENSE, REPEAT_GALLERY, GALLERY):
        with np.load(path, allow_pickle=False) as data:
            parts.append({key: data[key] for key in ("latitudes", "longitudes", "cities")})
    first = sum(len(part["cities"]) for part in parts[:-1])
    index = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    patch = np.floor(coordinates_in_meters(index) / 125).astype(int)
    before = np.arange(len(patch)) < first
    coverage = {}
    for city in ("Minsk", "Grodno"):
        local = index["cities"] == city
        old = len(np.unique(patch[before & local], axis=0))
        new = len(np.unique(patch[local], axis=0))
        coverage[city] = dict(cells_before=old, cells_after=new, cells_added=new - old,
                              downloaded=dataset["by_city"][city]["downloaded"],
                              verified_pairs=dataset["by_city"][city]["verified_pairs"])
    (REPORT / "coverage.json").write_text(json.dumps(coverage, indent=2), encoding="utf-8")
    return coverage


def test_plot(coverage):
    report = json.loads((REPORT / "test.json").read_text(encoding="utf-8"))
    result = report["results"]
    image = Image.new("RGB", (1600, 900), "white")
    draw = ImageDraw.Draw(image)
    title(draw, "Что дало расширение покрытия улиц",
          f"{report['gallery_before']} → {report['gallery_after']} эталонов  •  {report['images']} контрольных снимков")
    x_positions = (68, 620, 815, 1000, 1192)
    for x, caption in zip(x_positions, ("Конфигурация", "До 100 м", "До 500 м", "До 1 км", "Медианная ошибка"), strict=True):
        label(draw, (x, 223), caption, 23, NAVY, True)
    names = {
        "incumbent": ("Эпоха 40, предыдущий каталог", "#657f95"),
        "geometry_only": ("Новые эталоны в геометрии", "#087466"),
        "new_catalog": ("Эпоха 40, новый каталог", "#39748e"),
        "trained": ("Дополнительное дообучение", "#68578b"),
    }
    for i, (name, output) in enumerate(result.items()):
        caption, color = names[name]
        y = 283 + i * 81
        draw.rounded_rectangle((57, y, 1543, y + 75), radius=14, fill=PALE)
        stats = output["errors"]
        median = f"{stats['median_m']/1000:.2f}".replace(".", ",") + " км"
        numbers = [stats["within"][key] for key in ("100", "500", "1000")]
        for x, text in zip(x_positions, (caption, *(str(n) for n in numbers), median), strict=True):
            label(draw, (x, y + 23), text, 25, color, True)
    for i, (city, values) in enumerate(coverage.items()):
        left = 65 + i * 772
        label(draw, (left, 643), CITY_LABELS[city], 28, NAVY, True)
        label(draw, (left, 694), f"+{values['cells_added']} ячеек 125 × 125 м с эталонами", 23, MUTED)
        label(draw, (left, 738), f"{values['verified_pairs']} новых подтверждённых пар", 23, MUTED)
    step = report["selection"]["step"]
    if step:
        chosen = f"Выбрано после {step} дополнительных эпох."
    elif report["selection"].get("policy") == "geometry_only":
        chosen = "На валидации выбран поиск подтверждённых совпадений с новыми кадрами."
    else:
        chosen = "На валидации выбраны веса эпохи 40 с новым каталогом."
    label(draw, (65, 836), chosen + " Контрольные серии исключены из сбора и обучения.", 20, MUTED)
    image.save(REPORT / "test_comparison.png")


if __name__ == "__main__":
    summary = dataset_report()
    if (REPORT / "test.json").is_file():
        test_plot(summary)
