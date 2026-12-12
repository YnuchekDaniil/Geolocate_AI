import json

from PIL import Image, ImageDraw

from evaluation.mine_geometric_pairs import REPORT
from evaluation.plot_city_coverage import MUTED, NAVY, PALE, label, title


def plot():
    matches = json.loads((REPORT / "pairs.json").read_text(encoding="utf-8"))
    variants = [
        ("Адаптер дескриптора", "test.json", "#657f95"),
        ("Веса кластеров VLAD", "channel_test.json", "#69568d"),
        ("Согласие ракурсов", "consensus_test.json", "#506f8b"),
    ]
    if (REPORT / "eigen_test.json").is_file():
        variants.append(("DINOv2 + EigenPlaces", "eigen_test.json", "#087466"))
    rows = [(label_, json.loads((REPORT / path).read_text(encoding="utf-8")), color)
            for label_, path, color in variants]
    n = rows[0][1]["images"]
    original = rows[0][1]["before"]
    image = Image.new("RGB", (1600, 900), "white")
    draw = ImageDraw.Draw(image)
    title(draw, "Геолокация с подтверждением сцены",
          f"{matches['confirmed_pairs']} обучающие пары из разных серий  •  {n} контрольных снимков")

    headers = ("Модель", "До 500 м", "До 1 км", "Медиана", "Исправлено", "Потеряно")
    columns = (72, 490, 673, 858, 1078, 1333)
    for x, heading in zip(columns, headers, strict=True):
        label(draw, (x, 232), heading, 23, NAVY, True)
    all_rows = [("Текущая модель", {"after": original}, "#183750"), *rows]
    for i, (name, result, color) in enumerate(all_rows):
        y = 296 + 88 * i
        draw.rounded_rectangle((56, y - 16, 1544, y + 60), 12, fill=PALE if i % 2 == 0 else "#f8fafb")
        summary = result["after"]
        text = (
            name, str(summary["within"]["500"]), str(summary["within"]["1000"]),
            f"{summary['median_m'] / 1000:.2f}".replace(".", ",") + " км",
            str(result.get("rescued", "—")), str(result.get("regressed", "—")),
        )
        for k, (x, value) in enumerate(zip(columns, text, strict=True)):
            label(draw, (x, y + 5), value, 24, color if k < 4 else MUTED, True)
    label(draw, (70, 750), "Исправления и потери учитываются на пороге 1 км.", 23, NAVY, True)
    label(draw, (70, 804), "Параметры зафиксированы на валидации. В контрольной выборке по 300 снимков каждого города.",
          20, MUTED)
    image.save(REPORT / "comparison.png")


if __name__ == "__main__":
    plot()
