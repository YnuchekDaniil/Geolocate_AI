"""Plot the frozen single-photo results grouped by city."""

from collections import Counter

from evaluation.plot_release_holdouts import BLUE, REPORTS, TEAL, chart, load


def main():
    folder = "belarus_extended_words"
    report = load(f"{folder}/fresh_revision.json")
    counts = Counter(row["city"] for row in report["predictions"])
    rows = []
    groups = (
        ("Минск и Гродно", report["after"], report["photos"], BLUE),
        ("Минск", report["by_city"]["Minsk"]["after"], counts["Minsk"], TEAL),
        ("Гродно", report["by_city"]["Grodno"]["after"], counts["Grodno"], TEAL),
    )
    for name, result, count, color in groups:
        median = f"{result['median_m'] / 1000:.3f}".replace(".", ",")
        rows.append((name, result["within"]["1000"], count, color, f"Медиана {median} км"))
    chart(
        "Беларусь  ·  доля прогнозов в пределах 1 км",
        "Новые серии съёмки, по одному снимку на прогноз",
        "Ошибка измерена по расстоянию между прогнозом и GPS-точкой снимка.",
        rows,
        REPORTS / folder / "fresh_revision.png",
    )


if __name__ == "__main__":
    main()
