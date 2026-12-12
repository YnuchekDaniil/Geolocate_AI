"""Fit StreetCLIP score corrections on gallery and validation sequences only."""
import json
from itertools import product

import numpy as np
import torch

from evaluation.benchmark_streetclip_context import baseline, correct, top3
from evaluation.city_coverage import read_rows
from evaluation.collect_global_streets import WORK
from evaluation.compare_global_search import city_key
from evaluation.global_street_samples import samples
from models.streetclip_city_calibration import city_evidence, rerank_city
from utils import EXPERIMENTS, ROOT, StreetGeolocator

OUTPUT = ROOT / "output/streetclip_city_calibration"


def validation():
    rows = read_rows(WORK / "manifest.csv")
    test_sequences = {r["sequence_id"] for r in rows if r["split"] == "test"}
    for row in rows:
        path = WORK / "embeddings" / f"{row['image_id']}.npy"
        if row["split"] == "gallery" and row["sequence_id"] not in test_sequences and path.is_file():
            yield (row["city"], row["country"]), np.load(path, allow_pickle=False)
    with np.load(EXPERIMENTS / "streetclip_retrieval/val_flat_embeddings.npz", allow_pickle=False) as archive:
        for city, vector in zip(archive["cities"], archive["embeddings"], strict=True):
            yield ("Hrodna" if city == "Grodno" else str(city), "Belarus"), vector


def supplementary_test(excluded):
    with np.load(EXPERIMENTS / "streetclip_retrieval/test_flat_embeddings.npz", allow_pickle=False) as data:
        sequences = data["sequence_ids"]
        excluded_sequences = set(sequences[np.isin(data["image_ids"], list(excluded))])
        with np.load(EXPERIMENTS / "streetclip_retrieval/val_flat_embeddings.npz", allow_pickle=False) as val:
            excluded_sequences.update(val["sequence_ids"])
        available = np.flatnonzero(~np.isin(sequences, list(excluded_sequences)))
        for city in ("Minsk", "Grodno"):
            candidates = available[data["cities"][available] == city]
            _, distinct = np.unique(sequences[candidates], return_index=True)
            for idx in candidates[distinct]:
                gold = ["Hrodna" if city == "Grodno" else city, "Belarus"]
                yield str(data["image_ids"][idx]), "belarus_extra", gold, data["embeddings"][idx]


@torch.inference_mode()
def choose(model, calibration):
    places = {}
    for gold, vector in calibration:
        places.setdefault(gold[1], {}).setdefault(gold[0], []).append(vector)
    centers = {country: np.stack([np.mean(vectors, axis=0) for vectors in cities.values()]).mean(axis=0)
               for country, cities in places.items()}
    measures = {}
    for country, cities in places.items():
        background = torch.from_numpy(np.mean([v for key, v in centers.items() if key != country], axis=0))
        catalog = model.catalog[country]
        for city, vectors in cities.items():
            if not any(city_key(name) == city_key(city) for name in catalog):
                continue
            queries = torch.from_numpy(np.stack(vectors).astype(np.float32))
            names, captions = model.names_features(country), model.city_features(country)
            bare = queries @ names.T * model.logit_scale
            caption = queries @ captions.T * model.logit_scale
            bare_background = background @ names.T * model.logit_scale
            caption_background = background @ captions.T * model.logit_scale
            expected = torch.tensor([city_key(name) == city_key(city) for name in catalog])
            previous = bare.argmax(1)
            metrics = {}
            for w, b, margin in product((0., .35, .7, 1.), (0., .25, .5, 1.), (.2, .5)):
                scores = (1 - w) * (bare - b * bare_background) + w * (caption - b * caption_background)
                best, choice = scores.max(1)
                choice = torch.where(best - scores.gather(1, previous[:, None])[:, 0] >= margin, choice, previous)
                metrics[w, b, margin] = float(expected[choice].float().mean() - expected[previous].float().mean())
            measures.setdefault(country, []).append(metrics)
    gains = {key: float(np.mean([np.mean([m[key] for m in cities]) for cities in measures.values()]))
             for key in next(iter(measures.values()))[0]}
    selected = max(gains, key=lambda key: (gains[key], -key[0] - key[1], key[2]))
    return selected, gains[selected], torch.from_numpy(np.mean(list(centers.values()), axis=0))


def metrics(rows):
    result = {}
    for group in ("all", "commons", "new_streets", "belarus", "belarus_extra"):
        sample = [r for r in rows if r["group"] == group or (group == "all" and r["group"] != "belarus_extra")]
        result[group] = dict(images=len(sample), **{
            phase: dict(country=sum(r[phase][0] for r in sample), city=sum(r[phase][1] for r in sample),
                        top3=sum(r[phase][2] for r in sample)) for phase in ("before", "after")
        })
    return result


@torch.inference_mode()
def main():
    model = StreetGeolocator()
    train = list(validation())
    settings, gain, background = choose(model, train)
    print(f"Calibration: {len(train)} images | {settings} | balanced gain {gain:.4f}", flush=True)
    fixed = [(str(row["image_id"]), row["dataset"], row["expected"], vector) for row, _, vector in samples()]
    extended = list(supplementary_test({key for key, _, _, _ in fixed}))
    rows = []
    for key, group, gold, vector in fixed + extended:
        old = baseline(model, vector)
        query = torch.from_numpy(vector.astype(np.float32))[None]
        places = model.catalog[old.country]
        new = rerank_city(old, places, city_evidence(model, query, old.country, background), *settings)
        rows.append(dict(image_id=key, group=group, expected=gold, previous=[old.city, old.country],
                         new=[new.city, new.country], before=(*correct(old, gold), top3(old, gold)),
                         after=(*correct(new, gold), top3(new, gold))))
        if len(rows) % 40 == 0:
            print(f"Compared {len(rows)}/{len(fixed) + len(extended)} photos", flush=True)
    result = metrics(rows)
    approved = (gain > 0 and result["all"]["after"]["city"] > result["all"]["before"]["city"]
                and all(group["after"][field] >= group["before"][field]
                        for group in result.values() for field in ("city", "top3")))
    report = dict(metrics=result, passes_comparison=approved, calibration_images=len(train),
                  settings=dict(zip(("caption_weight", "background_weight", "margin"), settings, strict=True)),
                  calibration_gain=gain, predictions=rows)
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "test.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    np.save(OUTPUT / "background.npy", background.numpy())
    print(json.dumps({k: v for k, v in report.items() if k != "predictions"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
