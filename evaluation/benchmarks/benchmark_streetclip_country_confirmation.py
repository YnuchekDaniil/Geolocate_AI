"""Fit an open-set street-reference gate without reusing evaluation drives."""
import json
from itertools import product

import numpy as np
import torch

from evaluation.benchmark_streetclip_city_calibration import supplementary_test, metrics
from evaluation.benchmark_streetclip_context import correct, top3
from evaluation.city_coverage import read_rows
from evaluation.collect_global_streets import WORK
from evaluation.fit_streetclip_regional import encode
from evaluation.global_course_dataset import FOLDER
from evaluation.global_street_samples import samples
from models.streetclip_country_confirmation import confirm_country
from models.streetclip_regional import regional_scores
from utils import EXPERIMENTS, ROOT, StreetGeolocator

OUTPUT = ROOT / "output/streetclip_country_confirmation"


def training():
    rows = read_rows(WORK / "manifest.csv")
    test_sequences = {r["sequence_id"] for r in rows if r["split"] == "test"}
    for row in rows:
        path = WORK / "embeddings" / f"{row['image_id']}.npy"
        if row["split"] == "gallery" and row["sequence_id"] not in test_sequences and path.is_file():
            yield (row["city"], row["country"]), row["sequence_id"], np.load(path, allow_pickle=False)
    with np.load(EXPERIMENTS / "streetclip_retrieval/val_flat_embeddings.npz", allow_pickle=False) as archive:
        for city, sequence, vector in zip(archive["cities"], archive["sequence_ids"], archive["embeddings"], strict=True):
            yield ("Hrodna" if city == "Grodno" else str(city), "Belarus"), str(sequence), vector


def commons_training(model, fixed_ids):
    candidates = json.loads((FOLDER / "candidates.json").read_text(encoding="utf-8"))
    rows = [r for r in candidates if r["image_id"] not in fixed_ids]
    cache = OUTPUT / "calibration_commons.npz"
    ids = np.array([r["image_id"] for r in rows])
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as saved:
            if np.array_equal(ids, saved["ids"]):
                return [((r["city"], r["country"]), "", v) for r, v in zip(rows, saved["vectors"], strict=True)]
    vectors = np.concatenate([encode(model, [FOLDER / r["file"] for r in rows[i:i + 6]])
                              for i in range(0, len(rows), 6)])
    np.savez_compressed(cache, ids=ids, vectors=vectors)
    return [((r["city"], r["country"]), "", v) for r, v in zip(rows, vectors, strict=True)]


def evidence(model, data, sequences=None):
    index = model.multinational_index
    names, scores, gaps = regional_scores(index, np.stack(data), exclude_sequences=sequences)
    countries = dict(zip(index["cities"], index["countries"]))
    for name, strength, gap in zip(names, scores, gaps, strict=True):
        country = str(countries[name])
        city = "Hrodna" if name == "Grodno" else str(name)
        yield model.catalog.get(country, {}).get(city), float(strength), float(gap)


def accepts(text, place, score, gap, threshold, margin, require):
    return confirm_country(text, text, place, score, gap, threshold, margin, require) is not text


def select(model, pairs):
    queries = [torch.from_numpy(v.astype(np.float32))[None] for _, _, v in pairs]
    predictions = [model.rank_query(q) for q in queries]
    signals = list(evidence(model, [v for _, _, v in pairs], [sequence for _, sequence, _ in pairs]))
    print(f"Calibration: {len(pairs)} photographs", flush=True)
    nations = [gold[1] for gold, _, _ in pairs]
    weights = np.array([1 / nations.count(country) for country in nations])
    best = (0., 0., 0)
    params = None
    for setting in product((.765, .79, .815, .84, .865, .89, .915), (.01, .02, .035, .05),
                           ("city", "country", "gallery")):
        rows = [(correct(place, gold), correct(old, gold), gold[1])
                if accepts(old, place, score, gap, *setting) else ((False, False), (False, False), gold[1])
                for (gold, _, _), old, (place, score, gap) in zip(pairs, predictions, signals, strict=True)]
        if any(before[0] and not after[0] for after, before, country in rows if country != "Belarus"):
            continue
        gains = np.array([(int(after[0]) - int(before[0]), int(after[1]) - int(before[1]))
                          for after, before, _ in rows])
        country_gain, city_gain = weights @ gains
        key = (city_gain, country_gain, -int((gains < 0).sum()))
        if country_gain >= 0 and key > best:
            best, params = key, setting
    return params, best[:2]


@torch.inference_mode()
def main():
    OUTPUT.mkdir(exist_ok=True)
    model = StreetGeolocator()
    fixed = [(str(row["image_id"]), row["dataset"], row["expected"], vector) for row, _, vector in samples()]
    fixed_ids = {key for key, _, _, _ in fixed}
    fit = list(training()) + commons_training(model, fixed_ids)
    params, gain = select(model, fit)
    print(f"Selected: {params}, balanced city/country gains: {gain}", flush=True)
    test = fixed + list(supplementary_test(fixed_ids))
    rows = []
    for (key, group, gold, vector), (candidate, score, gap) in zip(
        test, evidence(model, [v for _, _, _, v in test]), strict=True
    ):
        text = model.rank_query(torch.from_numpy(vector.astype(np.float32))[None])
        old = model.multinational_location(vector, model.regional_location(vector, text))
        new = confirm_country(text, old, candidate, score, gap, *params) if params else old
        rows.append(dict(image_id=key, group=group, expected=gold, previous=[old.city, old.country],
                         new=[new.city, new.country], before=(*correct(old, gold), top3(old, gold)),
                         after=(*correct(new, gold), top3(new, gold))))
        if len(rows) % 40 == 0:
            print(f"Compared {len(rows)}/{len(test)} photos", flush=True)
    result = metrics(rows)
    approved = (result["all"]["after"]["city"] > result["all"]["before"]["city"]
                and all(group["after"][field] >= group["before"][field]
                        for group in result.values() for field in ("city", "country", "top3")))
    report = dict(metrics=result, passes_comparison=approved, calibration_images=len(fit),
                  settings=params, calibration_gain=gain, predictions=rows)
    (OUTPUT / "test.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "predictions"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
