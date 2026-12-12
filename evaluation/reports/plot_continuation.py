import json

from PIL import Image, ImageDraw

from evaluation.city_coverage import read_rows
from evaluation.continue_belarus import REPORT
from evaluation.plot_city_coverage import MUTED, NAVY, PALE, label, title
from utils import ROOT

OUT = ROOT / "output"
TEAL, BLUE, PURPLE = "#087466", "#657f95", "#69568d"


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def history():
    stages = [
        ("Первый DINOv2 + VLAD", "belarus_test/metrics.json", "belarus_test/predictions.csv", "overall"),
        ("Классификатор и регрессия v2", "belarus_v2/test_metrics.json", "belarus_v2/test_predictions.csv", "overall"),
        ("Плотный каталог", "city_coverage/test_metrics.json", "city_coverage/test_predictions.csv", "overall"),
        ("Дообучение до эпохи 32", "belarus_finetuning/test_metrics.json", "belarus_finetuning/test_predictions.csv", "final"),
    ]
    reference = None
    summary = []
    for label_, path, predictions, key in stages:
        ids = {row["image_id"] for row in read_rows(OUT / predictions)}
        if reference is None:
            reference = ids
        if ids != reference or len(ids) != 236:
            raise ValueError("Historical reports use different evaluation photographs")
        metrics = read(path)
        chosen = metrics[key]
        entry = dict(stage=label_, report=path, accuracy=chosen.get("errors", chosen),
                     cities=chosen.get("city_correct", metrics.get("city_correct")))
        summary.append(entry)
    cold = read("city_coverage/test_cold_areas_metrics.json")["overall"]["errors"]
    old_curve = read("belarus_finetuning/checkpoint_validation.json")
    fresh = read("belarus_fresh_test/metrics.json")["overall"]["estimates"]
    REPORT.mkdir(parents=True, exist_ok=True)
    evidence = dict(images=236, stages=summary, dense_excluding_test_blocks=cold, original_checkpoints=old_curve,
                    fresh_600={key: value["errors"] for key, value in fresh.items()})
    (REPORT / "history.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    image = Image.new("RGB", (1600, 900), "white")
    draw = ImageDraw.Draw(image)
    title(draw, "Когда выросла точность геолокации", "Одинаковые 236 контрольных фото на всех этапах")
    columns = (70, 690, 905, 1157)
    for x, h in zip(columns, ("Этап", "До 1 км", "Медиана", "Город определён"), strict=True):
        label(draw, (x, 224), h, 23, NAVY, True)
    for i, item in enumerate(summary):
        y = 291 + i * 99
        draw.rounded_rectangle((56, y - 18, 1544, y + 55), 10, fill=PALE if i % 2 == 0 else "#f7fafb")
        stats = item["accuracy"]
        for x, value in zip(columns, (item["stage"], str(stats["within"]["1000"]),
                                       f"{stats['median_m'] / 1000:.2f}".replace(".", ",") + " км",
                                       f"{item['cities']} из 236"), strict=True):
            label(draw, (x, y + 4), value, 24, TEAL if i == 2 else NAVY, True)
    label(draw, (70, 722), "Плотный каталог дал +35 попаданий, обучение дескриптора добавило ещё +21.", 23, TEAL, True)
    label(draw, (70, 777), "После исключения целых тестовых районов у плотного каталога осталось 4 попадания до 1 км.",
          20, MUTED)
    label(draw, (70, 824), "Серии контрольных снимков исключались на всех этапах.", 19, MUTED)
    image.save(REPORT / "historical_progress.png")


def continuation():
    validation = json.loads((REPORT / "selected.json").read_text(encoding="utf-8"))
    test = json.loads((REPORT / "test.json").read_text(encoding="utf-8"))
    image = Image.new("RGB", (1600, 900), "white")
    draw = ImageDraw.Draw(image)
    title(draw, "Что изменилось после 32-й эпохи", "Две ветки обучения с одинаковым числом шагов оптимизатора в эпохе")
    x, y = 65, 222
    label(draw, (x, y), "Подбор на 294 валидационных фото", 25, NAVY, True)
    for i, (arm, name, color) in enumerate((("same", "Прежний каталог", BLUE), ("expanded", "Повторные проезды", TEAL))):
        data = [r for r in validation["checkpoints"] if r["arm"] == arm]
        top = 290 + 213 * i
        draw.rounded_rectangle((x, top, 883, top + 172), radius=15, fill=PALE)
        label(draw, (x + 19, top + 22), name, 22, color, True)
        for j, row in enumerate(data):
            left = x + 21 + j * 132
            label(draw, (left, top + 69), f"Эпоха {row['epoch']}", 17, MUTED)
            label(draw, (left, top + 103), str(row["metrics"]["within"]["1000"]), 30, color, True)
    label(draw, (931, 222), f"Проверка на {test['images']} фото", 25, NAVY, True)
    control_catalog = "расширенный каталог" if test["selection"]["arm"] == "expanded" else "прежний каталог"
    choices = (("Действующая модель", test["baseline"], BLUE),
               (f"Эпоха 32, {control_catalog}", test["alternatives"]["same_gallery_epoch32"]["errors"], TEAL),
               (f"Эпоха {test['selection']['epoch']}, продолжение", test["alternatives"]["selected"]["errors"], PURPLE))
    for i, (name, stats, color) in enumerate(choices):
        top = 290 + i * 132
        draw.rounded_rectangle((931, top, 1537, top + 107), radius=14, fill=PALE)
        label(draw, (951, top + 16), name, 21, NAVY, True)
        label(draw, (951, top + 53), f"{stats['within']['1000']} до 1 км  ·  {stats['within']['500']} до 500 м", 24, color, True)
    second = REPORT / "second_holdout.json"
    if second.is_file():
        check = json.loads(second.read_text(encoding="utf-8"))
        old, new = (check[variant]["within"]["1000"] for variant in ("before", "after"))
        label(draw, (931, 690), f"Вторая проверка, {check['images']} фото  ·  {old} → {new} до 1 км", 20, NAVY, True)
    label(draw, (65, 749), "Слева показаны попадания до 1 км. При выборе учтены также другие пороги, медиана и точность города.",
          20, MUTED)
    label(draw, (65, 806), "Для продолжения загружены веса эпохи 32. Оптимизатор и расписание обучения запущены заново.", 20, MUTED)
    image.save(REPORT / "extra_epochs.png")


if __name__ == "__main__":
    history()
    if (REPORT / "test.json").is_file():
        continuation()
