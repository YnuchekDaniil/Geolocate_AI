"""Check prompt ensembles with StreetCLIP only, using saved image embeddings."""
import json
from itertools import product

import numpy as np
import torch

from evaluation.city_coverage import read_rows
from evaluation.collect_global_streets import WORK
from evaluation.compare_global_search import city_key
from evaluation.global_street_samples import samples
from models.streetclip_context import ContextualStreetCLIP
from utils import EXPERIMENTS, ROOT, StreetGeolocator

OUTPUT = ROOT / "output/streetclip_context"


def correct(location, gold):
    return location.country == gold[1], location.country == gold[1] and city_key(location.city) == city_key(gold[0])


def baseline(model, vector):
    base = model.rank_query(torch.from_numpy(vector.astype(np.float32))[None])
    return model.multinational_location(vector, model.regional_location(vector, base))


def calibration():
    # Text scoring uses only embeddings here. The calibration drives are disjoint from the test drives.
    for row in read_rows(WORK / "manifest.csv"):
        filename = WORK / "embeddings" / f"{row['image_id']}.npy"
        if row["split"] == "gallery" and filename.is_file():
            yield (row["city"], row["country"]), np.load(filename)
    with np.load(EXPERIMENTS / "streetclip_retrieval/val_flat_embeddings.npz", allow_pickle=False) as archive:
        yield from ((("Hrodna" if city == "Grodno" else city, "Belarus"), vector)
                    for city, vector in zip(archive["cities"], archive["embeddings"], strict=True))


def scores(model, pack):
    return model.country_scores(torch.from_numpy(np.stack([vector for _, vector in pack]).astype(np.float32)))


def main():
    model = StreetGeolocator()
    reranker = ContextualStreetCLIP(model)
    validation = list(calibration())
    queries = [torch.from_numpy(vector.astype(np.float32))[None] for _, vector in validation]
    # Leave all image retrieval out of calibration because gallery images are reused here.
    baselines = [model.rank_query(query) for query in queries]
    plain, context = scores(reranker, validation)
    # Maximize the average improvement across countries instead of letting Belarus dominate.
    countries = [str(gold[1]) for gold, _ in validation]
    weights = np.array([1 / countries.count(country) for country in countries])
    original = np.array([correct(loc, pair[0]) for loc, pair in zip(baselines, validation, strict=True)])
    best, params = (0., 0.), None
    for p, q, m in product((.35, .65, 1.), (0, .35, .65), (.0, .55, 1.1)):
        config = dict(country_weight=p, city_weight=q, margin=m)
        updated = np.array([correct(reranker.rank(query, loc, config, (a, b)), pair[0])
                            for query, loc, pair, a, b in zip(queries, baselines, validation, plain, context, strict=True)])
        gain = weights @ (updated.astype(float) - original)
        if gain[0] >= 0 and (gain[1], gain[0]) > best:
            best, params = (gain[1], gain[0]), config
    print("Selected on validation:", params, "country/city weighted gain:", best[::-1], flush=True)
    test = list(samples())
    plain, context = scores(reranker, [(r["expected"], vector) for r, _, vector in test])
    rows = []
    for (row, _, vector), a, b in zip(test, plain, context, strict=True):
        old = baseline(model, vector)
        if [old.city, old.country] != row["new"]:
            raise ValueError(f"{row['image_id']}: baseline mismatch")
        query = torch.from_numpy(vector.astype(np.float32))[None]
        new = reranker.rank(query, old, params, (a, b)) if params else old
        gold = row["expected"]
        rows.append(dict(image_id=row["image_id"], dataset=row["dataset"], previous=[old.city, old.country],
                         new=[new.city, new.country], expected=gold, before=correct(old, gold), after=correct(new, gold),
                         previous_top3=top3(old, gold), new_top3=top3(new, gold)))
    details = {}
    for group in ("all", "commons", "new_streets", "belarus"):
        chosen = [r for r in rows if group == "all" or r["dataset"] == group]
        values = {name: dict(country=sum(r[name][0] for r in chosen), city=sum(r[name][1] for r in chosen))
                  for name in ("before", "after")}
        details[group] = dict(images=len(chosen), **values, previous_top3=sum(r["previous_top3"] for r in chosen),
                              new_top3=sum(r["new_top3"] for r in chosen))
    overall = details["all"]
    approved = bool(params and overall["after"]["city"] > overall["before"]["city"]
                    and overall["after"]["country"] >= overall["before"]["country"]
                    and overall["new_top3"] >= overall["previous_top3"]
                    and all(details[g]["after"]["city"] >= details[g]["before"]["city"]
                            for g in ("commons", "new_streets", "belarus")))
    OUTPUT.mkdir(exist_ok=True)
    report = dict(settings=params, validation_images=len(validation), metrics=details, passes_release_criteria=approved,
                  predictions=rows)
    (OUTPUT / "test.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "predictions"}, indent=2), flush=True)


def top3(location, gold):
    wanted = city_key(gold[0]), gold[1]
    choices = [(location.city, location.country)] + [tuple(option.split(", ", 1)) for option in location.alternatives]
    return any((city_key(city), country) == wanted for city, country in choices)


if __name__ == "__main__":
    main()
