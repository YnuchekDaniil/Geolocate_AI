"""Export the independent checks of learned district selection."""
from evaluation.plot_release_holdouts import BLUE, TEAL, chart, load
from utils import ROOT


def main():
    frozen = load("belarus_district_pairwise/test.json")["test"]
    fresh = load("belarus_district_pairwise/new_holdout.json")
    rows = []
    for data, title, size in ((frozen, "Прежний тест", 600), (fresh, "Новые серии", 60)):
        rows.extend((title, data[stage]["within"]["1000"], size, color, label) for stage, color, label in
                    (("before", BLUE, "Текущий поиск"), ("after", TEAL, "Обученный выбор района")))
    chart("Беларусь  ·  обученный выбор района", "Точность первой точки на двух контрольных выборках",
          "Показана доля прогнозов, попавших в радиус 1 км от GPS-координат снимка.",
          rows, ROOT / "output/belarus_district_pairwise/first_point.png")


if __name__ == "__main__":
    main()
