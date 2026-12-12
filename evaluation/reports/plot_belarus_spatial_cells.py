"""Export paired validation and fresh-test results for presentation."""

from evaluation.plot_release_holdouts import BLUE, TEAL, chart, load, REPORTS


def main():
    folder = "belarus_spatial_cells"
    report = load(f"{folder}/fresh.json")
    rows = []
    for label, count, group in (("Оба города", 80, report),
                                ("Минск", 40, report["by_city"]["Minsk"]),
                                ("Гродно", 40, report["by_city"]["Grodno"])):
        for key, mode, color in (("before", "прежний поиск", BLUE), ("after", "новый отбор", TEAL)):
            metrics = group[key]
            median = f"{metrics['median_m'] / 1000:.3f}".replace(".", ",")
            rows.append((label, metrics["within"]["1000"], count, color, f"{mode}, медиана {median} км"))
    chart("Результаты в пределах 1 км",
          "По одному снимку из 80 новых серий съёмки",
          "Ошибка измерена по расстоянию между прогнозом и GPS-точкой снимка.",
          rows, REPORTS / folder / "fresh_comparison.png")

    samples = load(f"{folder}/archived.json")["test"]["diagnostic"]
    rows = []
    for label, descriptor in (("DINOv2 + VLAD", "dino"), ("SALAD", "salad"), ("Расширенная галерея", "coverage")):
        for key, mode, color in (("live", "Прежний список, 40 кадров", BLUE),
                                 ("spatial_70", "До 70 участков", TEAL)):
            hits = sum(row[descriptor][key] <= 1000 for row in samples)
            rows.append((label, hits, len(samples), color, mode))
    chart("Эталоны в пределах 1 км в списках кандидатов",
          "140 минских промахов из контрольного прогона",
          "Засчитывается наличие хотя бы одного эталона рядом с GPS-точкой.",
          rows, REPORTS / folder / "candidate_coverage.png")


if __name__ == "__main__":
    main()
