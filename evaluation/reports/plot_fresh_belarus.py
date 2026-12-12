import json

from PIL import Image, ImageDraw

from evaluation.fresh_belarus_sample import REPORT
from evaluation.plot_city_coverage import MUTED, NAVY, PALE, label, title


def main():
    data = json.loads((REPORT / "metrics.json").read_text(encoding="utf-8"))
    total = data["overall"]["images"]
    variants = data["overall"]["estimates"]
    image = Image.new("RGB", (1600, 900), "#ffffff")
    draw = ImageDraw.Draw(image)
    title(draw, "Новая проверка точности геолокации",
          f"{total} новых снимков из разных серий • {data['grid_cells']} ячеек • {data['blocks']} районов сетки")
    dense, final = "#687f95", "#087466"
    label(draw, (55, 218), "Как изменилась точность", 29, NAVY, True)
    for x, name, color in ((55, "Прежний индекс", dense), (320, "Дообученная версия", final)):
        draw.rounded_rectangle((x, 270, x + 24, 292), radius=5, fill=color)
        label(draw, (x + 35, 269), name, 19, color)
    for i, (code, name) in enumerate((("100", "До 100 м"), ("500", "До 500 м"), ("1000", "До 1 км"),
                                     ("5000", "До 5 км"))):
        top = 330 + i * 110
        label(draw, (55, top), name, 21, NAVY, True)
        for j, (variant, color) in enumerate((("dense", dense), ("final", final))):
            count = variants[variant]["errors"]["within"][code]
            y = top + 33 + j * 25
            to = 55 + 550 * count / total
            draw.rounded_rectangle((55, y, 605, y + 15), radius=4, fill=PALE)
            if count:
                draw.rounded_rectangle((55, y, to, y + 15), radius=4, fill=color)
            label(draw, (to + 10, y - 1), f"{count} из {total}", 16, color)

    label(draw, (785, 218), "Где возникает ошибка", 29, NAVY, True)
    reasons = (
        ("В радиусе 1 км", "within_1km", final),
        ("Выбран другой город", "wrong_city", "#a65037"),
        ("В индексе нет кадра в радиусе 1 км", "no_reference_within_1km", "#b06c43"),
        ("Близкий кадр не попал в кандидаты", "near_reference_missed_by_retrieval", "#6d4aac"),
        ("Близкий кадр найден, выбрана другая точка", "near_reference_found_but_wrong_point", "#507e9c"),
    )
    for i, (name, key, color) in enumerate(reasons):
        n = data["failure_stages"].get(key, 0)
        y = 305 + i * 86
        label(draw, (785, y), name, 20, NAVY, True)
        end = 785 + 640 * n / total
        draw.rounded_rectangle((785, y + 32, 1425, y + 49), radius=4, fill=PALE)
        if n:
            draw.rounded_rectangle((785, y + 32, end, y + 49), radius=4, fill=color)
        label(draw, (end + 12, y + 31), str(n), 18, color, True)

    label(draw, (55, 810), "В выборке поровну снимков Минска и Гродно. Для каждой серии взят один кадр.", 19, MUTED)
    label(draw, (55, 842), "Обе версии проверены на одинаковых снимках. Тестовые серии исключены из индекса и обучения.", 19, MUTED)
    image.save(REPORT / "fresh_test.png")


if __name__ == "__main__":
    main()
