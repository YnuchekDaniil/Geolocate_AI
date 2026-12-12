"""Plot paired city-comparison results for a new single-photo holdout."""

from collections import Counter
import argparse

from evaluation.plot_release_holdouts import BLUE, REPORTS, TEAL, chart, load


def main(geometry=False, release=False):
    folder = "belarus_release_check" if release else "belarus_dual_city"
    report = load(f"{folder}/{'clean_geometry_replay' if geometry else 'fresh'}.json")
    sizes = Counter(row["city"] for row in report["cases" if geometry else "predictions"])
    groups = (("Оба города", report, report["photos"]),
              ("Минск", report["by_city"]["Minsk"], sizes["Minsk"]),
              ("Гродно", report["by_city"]["Grodno"], sizes["Grodno"]))
    near, far = [], []
    candidate = "новая проверка" if release else "без наложений" if geometry else "сравнение городов"
    for label, group, size in groups:
        for i, (key, name, color) in enumerate((("before", "обычный поиск", BLUE),
                                               ("after", candidate, TEAL))):
            data = group[key]
            median = f"{data['median_m'] / 1000:.3f}".replace(".", ",")
            near.append((label, data["within"]["1000"], size, color, f"{name}, медиана {median} км"))
            far.append((label, group["over_200km"][i], size, color, name))
    note = "Одинаковые фотографии для обоих вариантов, один кадр из каждой серии."
    subtitle = "Повторная проверка в Минске и Гродно" if geometry else "Независимые серии съёмки Минска и Гродно"
    prefix = "clean_" if geometry else ""
    chart("Попадания в пределах 1 км", subtitle, note, near, REPORTS / folder / f"{prefix}within_1km.png")
    chart("Ошибки свыше 200 км", subtitle, note, far, REPORTS / folder / f"{prefix}over_200km.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--geometry", action="store_true", help="Plot the camera-overlay regression suite")
    source.add_argument("--release", action="store_true", help="Plot the final independent release check")
    args = parser.parse_args()
    main(args.geometry, args.release)
