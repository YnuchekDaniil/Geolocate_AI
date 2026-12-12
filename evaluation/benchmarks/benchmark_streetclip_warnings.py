"""Verify that weak StreetCLIP margins identify error-prone answers."""
import json
from itertools import product

from evaluation.benchmark_streetclip_support import NAMES, OUTPUT as SUPPORT
from models.streetclip_support import classify
from utils import ROOT

OUTPUT = ROOT / "output/streetclip_warnings"


def metrics(rows, level, threshold):
    index = NAMES.index(level)
    warning = [r for r in rows if not classify(r["margins"], {level: threshold})[level]]
    errors = sum(not r["correct"][index] for r in rows)
    caught = sum(not r["correct"][index] for r in warning)
    return dict(images=len(rows), errors=errors, warnings=len(warning), errors_flagged=caught,
                warning_error_rate=caught / len(warning) if warning else 0.,
                overall_error_rate=errors / len(rows))


def choose_city(rows):
    best, choice = (0, 0.), None
    for candidate in product((.15, .4, .7, 1.1, 1.6), (.1, .25, .5, .8, 1.3, 2.)):
        scores = metrics(rows, "city", candidate)
        coverage = scores["warnings"] / scores["images"]
        if not .2 <= coverage <= .65 or scores["warning_error_rate"] < scores["overall_error_rate"] + .12:
            continue
        metric = scores["errors_flagged"], scores["warning_error_rate"]
        if metric > best:
            best, choice = metric, candidate
    return choice


def main():
    source = json.loads((SUPPORT / "test.json").read_text(encoding="utf-8"))
    datasets = source["predictions"]
    for rows in datasets.values():
        for row in rows:
            row["margins"] = tuple(-float("inf") if x is None else x for x in row["margins"])
    settings = {}
    if "country" in source["settings"]:
        settings["country"] = source["settings"]["country"]
    city = choose_city(datasets["validation"])
    if city is not None:
        settings["city"] = city
    scores = {group: {level: metrics(rows, level, cfg) for level, cfg in settings.items()}
              for group, rows in datasets.items()}
    passed = {level: all(scores[group][level]["warnings"] >= 10
                         and scores[group][level]["warnings"] / scores[group][level]["images"] <= .75
                         and scores[group][level]["warning_error_rate"] >= scores[group][level]["overall_error_rate"] + .08
                         for group in ("world", "earlier_world")) for level in settings}
    report = dict(settings=settings, passes_comparison=passed, metrics=scores)
    OUTPUT.mkdir(exist_ok=True)
    for rows in datasets.values():
        for row in rows:
            row["warnings"] = {level: not supported for level, supported in classify(row["margins"], settings).items()}
            row.pop("margins")
    (OUTPUT / "test.json").write_text(json.dumps(dict(**report, predictions=datasets), indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
