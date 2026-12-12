import json

from PIL import Image, ImageDraw

from evaluation.finetune_belarus import REPORT
from evaluation.plot_city_coverage import MUTED, NAVY, PALE, label, title


def comparison():
    metrics = json.loads((REPORT / "test_metrics.json").read_text(encoding="utf-8"))
    total = metrics["test_images"]
    image = Image.new("RGB", (1600, 900), "#ffffff")
    draw = ImageDraw.Draw(image)
    title(draw, "Что дало дообучение на снимках Минска и Гродно",
          f"{total} тестовых кадров из серий, исключённых из обучающего набора")
    versions = (
        ("Прежний плотный индекс", "baseline", "#67829a"),
        ("Обученный дескриптор", "neural_only", "#6d4aac"),
        ("Геометрия без дообучения", "geometry_with_frozen_descriptors", "#a45336"),
        ("Дескриптор с геометрией", "final", "#087466"),
    )
    for step, (caption, key, color) in enumerate(versions):
        x = 55 + 380 * step
        draw.rounded_rectangle((x, 212, x + 355, 375), radius=16, fill=PALE)
        label(draw, (x + 21, 236), caption, 19, NAVY, True)
        error = f"{metrics[key]['median_m'] / 1000:.2f}".replace(".", ",")
        label(draw, (x + 21, 276), f"{error} км", 41, color, True)
        label(draw, (x + 21, 329), "Медианная ошибка", 19, MUTED)
    for column, (limit, caption) in enumerate((("100", "До 100 м"), ("500", "До 500 м"), ("1000", "До 1 км"))):
        x = 55 + 500 * column
        label(draw, (x, 444), caption, 29, NAVY, True)
        for row, (_, key, color) in enumerate(versions):
            y = 505 + 55 * row
            count = metrics[key]["within"][limit]
            width = 385 * count / total
            draw.rounded_rectangle((x, y, x + 385, y + 24), radius=5, fill=PALE)
            if count:
                draw.rounded_rectangle((x, y, x + width, y + 24), radius=5, fill=color)
            label(draw, (max(x + width + 8, x + 12), y + 33), f"{count} из {total}", 18, color, True)
    label(draw, (55, 759), "Параметры выбраны на отдельной валидационной выборке. В индекс входят кадры других серий из тех же районов.", 20, MUTED)
    label(draw, (55, 798), "Ошибка измерена по координатам Mapillary. Геометрическая проверка сопоставляет локальные детали двух кадров.", 20, MUTED)
    image.save(REPORT / "comparison.png")


def training():
    history = json.loads((REPORT / "training_history.json").read_text(encoding="utf-8"))
    validation = json.loads((REPORT / "checkpoint_validation.json").read_text(encoding="utf-8"))
    image = Image.new("RGB", (1600, 900), "#ffffff")
    draw = ImageDraw.Draw(image)
    title(draw, "Обучение и выбор контрольной точки",
          f"{history['training_images']} опорных кадров • {history['eligible_anchors']} кадров с положительной парой")
    left, right, top, bottom = 120, 830, 300, 687
    colors = ("#087466", "#6d4aac")
    for x, caption in ((left - 64, "Ошибка обучения"), (right - 20, "Качество на валидации")):
        label(draw, (x, 234), caption, 28, NAVY, True)

    def grid(x0, x1, low, high, steps):
        for tick in steps:
            y = bottom - (bottom - top) * (tick - low) / (high - low)
            draw.line((x0, y, x1, y), fill="#dce7eb", width=2)
            label(draw, (x0 - 12, y), f"{tick:g}".replace(".", ","), 18, MUTED, anchor="rm")
        for epoch in (1, 8, 16, 24, 32):
            x = x0 + (x1 - x0) * (epoch - 1) / 31
            label(draw, (x, bottom + 24), str(epoch), 18, MUTED, anchor="mt")
        label(draw, (x1, bottom + 53), "Эпоха", 17, MUTED, anchor="rt")
        return lambda epoch, value: (x0 + (x1 - x0) * (epoch - 1) / 31,
                                     bottom - (bottom - top) * (value - low) / (high - low))

    train_axis = grid(left, 712, 0, 5, (0, 1, 2, 3, 4, 5))
    val_axis = grid(right, 1530, 0.42, 0.48, (0.42, 0.43, 0.44, 0.45, 0.46, 0.47, 0.48))
    train_points = [train_axis(row["epoch"], row["loss"]) for row in history["epochs"]]
    draw.line(train_points, fill=colors[0], width=5)
    checkpoints = [val_axis(row["epoch"], row["score"]) for row in validation["checkpoints"]]
    draw.line(checkpoints, fill=colors[1], width=4)
    for x, y in checkpoints:
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=colors[1])
    x, y = val_axis(32, validation["baseline"])
    draw.line((right, y, x, y), fill="#7891a3", width=3)
    label(draw, (x - 10, y + 8), "Прежний индекс", 17, MUTED, anchor="rt")
    label(draw, (55, 791), "При выборе контрольной точки больший вес получили попадания в радиусах 500 м и 1 км.", 20, MUTED)
    label(draw, (55, 827), "Ошибка обучения показывает ход оптимизации. Для сравнения точности использована отдельная валидация.", 20, MUTED)
    image.save(REPORT / "training.png")


if __name__ == "__main__":
    comparison()
    training()
