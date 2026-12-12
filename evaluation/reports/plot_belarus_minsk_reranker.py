"""Plot the paired results of the Minsk neighborhood reranker."""

from collections import Counter

from evaluation.plot_release_holdouts import BLUE, REPORTS, TEAL, chart, load


def main():
    folder = "belarus_minsk_reranker"
    fresh = load(f"{folder}/fresh.json")
    counts = Counter(row["city"] for row in fresh["predictions"])
    rows = []
    groups = (("Оба города", fresh, fresh["photos"]), ("Минск", fresh["by_city"]["Minsk"], counts["Minsk"]),
              ("Гродно", fresh["by_city"]["Grodno"], counts["Grodno"]))
    for label, group, count in groups:
        for key, name, color in (("before", "обычный поиск", BLUE), ("after", "переранжирование", TEAL)):
            metric = group[key]
            median = f"{metric['median_m'] / 1000:.3f}".replace(".", ",")
            rows.append((label, metric["within"]["1000"], count, color, f"{name}, медиана {median} км"))
    chart("Переранжирование районов Минска",
          "Доля прогнозов в пределах 1 км на новых сериях, один снимок на прогноз",
          "Прежний и новый поиск проверены на одних и тех же фотографиях.",
          rows, REPORTS / folder / "fresh_comparison.png")


if __name__ == "__main__":
    main()
