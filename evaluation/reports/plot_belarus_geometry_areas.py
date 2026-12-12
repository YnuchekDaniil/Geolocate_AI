"""Plot the reach of the main point and the optional verification areas."""

from collections import Counter

from evaluation.plot_release_holdouts import BLUE, REPORTS, TEAL, chart, load


def main():
    folder = "belarus_geometry_areas"
    report = load(f"{folder}/independent_replay.json")
    sizes = Counter(row["city"] for row in report["predictions"])
    count = len(report["predictions"])
    rows = [("Основная точка", report["main"]["before"]["within"]["1000"], count, BLUE, "Оба города")]
    for key, name, size in (("all", "Оба города", count), ("Minsk", "Минск", sizes["Minsk"]),
                            ("Grodno", "Гродно", sizes["Grodno"])):
        before, after = report["area_counts"][key]
        rows.extend(((name, before, size, BLUE, "Прежние зоны"), (name, after, size, TEAL, "Зоны с геометрией")))
    chart("Попадание в пределах 1 км",
          "Повторная проверка на 80 независимых сериях",
          "Для зон засчитывается близость основной точки или центра одной из альтернатив.",
          rows, REPORTS / folder / "areas_comparison.png")


if __name__ == "__main__":
    main()
