"""Plot the primary and alternate-area checks on new street series."""

from collections import Counter

from evaluation.plot_release_holdouts import BLUE, REPORTS, TEAL, chart, load


def main():
    folder = "belarus_fragment_search"
    report = load(f"{folder}/fresh.json")
    sizes = Counter(row["city"] for row in report["predictions"])
    count = report["photos"]
    rows = []
    for key, name, size in (("all", "Оба города", count), ("Minsk", "Минск", sizes["Minsk"]),
                            ("Grodno", "Гродно", sizes["Grodno"])):
        summary = report if key == "all" else report["by_city"][key]
        for step, title, color in (("before", "обычный поиск", BLUE), ("after", "поиск фрагментов", TEAL)):
            data = summary[step]
            median = f"{data['median_m'] / 1000:.3f}".replace(".", ",")
            rows.append((name, data["within"]["1000"], size, color, f"{title}, медиана {median} км"))
    chart("Первая точка в пределах 1 км", "Один снимок из каждой новой независимой серии",
          "Прежний и новый поиск проверены на одинаковых снимках.", rows,
          REPORTS / folder / "fresh_comparison.png")
    area_rows = []
    for key, name, size in (("all", "Оба города", count), ("Minsk", "Минск", sizes["Minsk"]),
                            ("Grodno", "Гродно", sizes["Grodno"])):
        old, _, new, _, combined = report["area_counts"][key]
        area_rows.extend(((name, old, size, BLUE, "Прежние зоны"),
                          (name, new, size, TEAL, "Зоны с поиском по фрагментам"),
                          (name, combined, size, "#86602d", "Прежние + до двух новых зон")))
    chart("Ближайшая из зон в пределах 1 км", "Независимые серии съёмки, по одному снимку на прогноз",
          "Наличие зоны рядом с GPS измеряет полноту поиска кандидатов.", area_rows,
          REPORTS / folder / "fresh_areas.png")


if __name__ == "__main__":
    main()
