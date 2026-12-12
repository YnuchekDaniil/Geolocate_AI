"""Export the old and new district holdout results for presentation."""
from evaluation.plot_release_holdouts import BLUE, TEAL, chart, load
from utils import ROOT


def main():
    frozen = load("belarus_districts/test.json")["test"]
    fresh = load("belarus_districts/new_holdout.json")
    rows = []
    for report, name, size in ((frozen, "Прежний тест", 600), (fresh, "Новые серии", 60)):
        rows.extend((name, report[stage]["within"]["1000"], size, color, label) for stage, color, label in
                    (("before", BLUE, "Текущий поиск"), ("after", TEAL, "Поиск через районы")))
    chart("Беларусь  ·  точность первой точки", "Сравнение на прежнем тесте и 60 новых сериях",
          "Показана доля прогнозов, попавших в радиус 1 км от GPS-координат снимка.",
          rows, ROOT / "output/belarus_districts/first_point.png")


if __name__ == "__main__":
    main()
