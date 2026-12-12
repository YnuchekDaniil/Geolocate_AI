"""Plot global search quality and remaining local matching errors."""
import json

from PIL import Image, ImageDraw

from evaluation.plot_city_coverage import MUTED, NAVY, label, title
from utils import ROOT


def main():
    folder = ROOT / "output/global_course"
    global_report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))["metrics"]
    local = json.loads((ROOT / "output/belarus_salad_consensus/comparison.json").read_text(encoding="utf-8"))["test"]
    image = Image.new("RGB", (1480, 670), "white")
    draw = ImageDraw.Draw(image)
    title(draw, "Проверка GeoLocate AI", "110 снимков для глобального режима  •  600 кадров Минска и Гродно для проверки SALAD")
    label(draw, (62, 186), "Глобальный поиск", 27, NAVY, True)
    label(draw, (790, 186), "Разбор промахов SALAD", 27, NAVY, True)
    for i, (metric, heading) in enumerate(zip(("country", "region", "city", "city_top3"),
                                             ("Страна", "Регион", "Город", "Город в топ-3"))):
        y = 229 + i * 87
        label(draw, (62, y), heading, 21, NAVY, True)
        for j, (key, color) in enumerate((("landmark", "#28517b"), ("street_commons", "#428f86"),
                                          ("street_belarus", "#b27446"))):
            group = global_report[key]
            amount, size = group[metric], group["photos"]
            x = 225 + round(402 * amount / size)
            top = y + 23 * j
            draw.rectangle((225, top, 627, top + 14), fill="#edf1f4")
            draw.rectangle((225, top, x, top + 14), fill=color)
            label(draw, (640, top - 4), f"{amount}/{size}", 16, MUTED)
    for i, (name, color) in enumerate((("Ориентиры", "#28517b"), ("Улицы Commons", "#428f86"),
                                       ("Улицы Беларуси", "#b27446"))):
        x = 62 + i * 220
        draw.rectangle((x, 600, x + 17, 617), fill=color)
        label(draw, (x + 25, 596), name, 18, MUTED)
    for i, (key, heading, color) in enumerate((
        ("missed_unverified", "Промахи свыше 1 км без подтверждения", "#28517b"),
        ("nearby_in_shortlist", "Есть эталон в радиусе 1 км в топ-16", "#428f86"),
        ("nearby_in_shortlist_with_sift", "У близкого эталона есть поддержка SIFT", "#b27446"),
    )):
        y = 235 + i * 112
        value = local[key]
        label(draw, (790, y), heading, 21, NAVY)
        x = 790 + round(515 * value / local["missed_unverified"])
        draw.rectangle((790, y + 35, x, y + 68), fill=color)
        label(draw, (x + 12, y + 37), str(value), 21, NAVY, True)
    image.save(folder / "search_results.png")


if __name__ == "__main__":
    main()
