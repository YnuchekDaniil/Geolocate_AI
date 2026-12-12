"""Build and assess a multinational StreetCLIP reference gallery."""
import json
import sys

import numpy as np
import torch

from evaluation.city_coverage import read_rows
from evaluation.collect_global_streets import WORK
from evaluation.compare_global_search import city_key
from evaluation.fit_streetclip_regional import encode
from models.streetclip_regional import MIN_MARGIN, MIN_SIMILARITY, balanced_references, regional_scores
from utils import EXPERIMENTS, ROOT, StreetGeolocator

REPORT = ROOT / "output/global_street_references"


def describe(model, rows):
    CACHE = WORK / "embeddings"
    CACHE.mkdir(exist_ok=True)
    paths = {r["image_id"]: ROOT / r["path"] for r in rows}
    pending = [key for key in paths if not (CACHE / f"{key}.npy").is_file()]
    for start in range(0, len(pending), 6):
        ids = pending[start:start + 6]
        ids = [key for key in ids if not (CACHE / f"{key}.npy").is_file()]
        if not ids:
            continue
        for key, vector in zip(ids, encode(model, [paths[key] for key in ids]), strict=True):
            temp = CACHE / f"{key}.{id(model)}.tmp.npy"
            np.save(temp, vector)
            temp.replace(CACHE / f"{key}.npy")
        if (start // 6) % 4 == 0:
            print(f"StreetCLIP descriptors: {start + len(ids)}/{len(pending)} newly computed", flush=True)
    return {key: np.load(CACHE / f"{key}.npy", allow_pickle=False) for key in paths}


def main():
    balance = "--balanced" in sys.argv[1:]
    model = StreetGeolocator()
    rows = [r for r in read_rows(WORK / "manifest.csv") if (ROOT / r["path"]).is_file()]
    by_id = describe(model, rows)
    if "--encode-only" in sys.argv[1:]:
        print(f"StreetCLIP descriptors ready: {len(by_id)}", flush=True)
        return
    fields = ("image_ids", "sequence_ids", "cities", "countries", "latitudes", "longitudes")
    keys = ("image_id", "sequence_id", "city", "country", "latitude", "longitude")
    gallery = [r for r in rows if r["split"] == "gallery"]
    heldout = [r for r in rows if r["split"] == "test"]
    if {r["sequence_id"] for r in gallery} & {r["sequence_id"] for r in heldout}:
        raise ValueError("Gallery and holdout use the same capture series")
    foreign = {field: np.array([r[key] for r in gallery], dtype=float if field in ("latitudes", "longitudes") else str)
               for field, key in zip(fields, keys, strict=True)}
    foreign["embeddings"] = np.stack([by_id[r["image_id"]] for r in gallery])
    known = model.visual_index
    domestic = dict(known, countries=np.full(len(known["cities"]), "Belarus"))
    merged = {field: np.concatenate((domestic[field], foreign[field])) for field in (*fields, "embeddings")}
    if balance:
        merged = balanced_references(merged)
    city_country = dict(zip(merged["cities"], merged["countries"]))
    truth = [(r["city"], r["country"], by_id[r["image_id"]], r["image_id"], "new_streets") for r in heldout]
    archived = ROOT / "output/streetclip_semantics/international_embeddings.npz"
    if archived.is_file():
        old_rows = [r for r in read_rows(ROOT / "output/streetclip_regional/baseline_predictions.csv")
                    if r["dataset"] == "Commons"]
        with np.load(archived, allow_pickle=False) as vectors:
            labels = {row["image_id"]: row for row in old_rows}
            truth.extend((labels[q]["expected_city"], labels[q]["expected_country"], vector, q, "commons")
                         for q, vector in zip(vectors["ids"], vectors["embeddings"], strict=True))
    with np.load(EXPERIMENTS / "streetclip_retrieval/test_flat_embeddings.npz", allow_pickle=False) as data:
        if np.intersect1d(data["sequence_ids"], merged["sequence_ids"]).size:
            raise ValueError("Belarus holdout overlaps the merged gallery")
        # A fixed subset drawn from distinct drives, to keep world scoring practical.
        rng = np.random.default_rng(576)
        for city in ("Minsk", "Grodno"):
            candidates = np.flatnonzero(data["cities"] == city)
            _, distinct = np.unique(data["sequence_ids"][candidates], return_index=True)
            for i in rng.permutation(candidates[distinct])[:18]:
                truth.append((city, "Belarus", data["embeddings"][i], str(data["image_ids"][i]), "belarus"))
    candidate, confidence, margin = regional_scores(merged, np.stack([row[2] for row in truth]))
    details = []
    for (city, country, vector, key, dataset), matched, score, gap in zip(truth, candidate, confidence, margin, strict=True):
        text = model.rank_query(torch.from_numpy(vector.astype(np.float32))[None])
        baseline = model.regional_location(vector, text)
        nation = str(city_country[matched])
        recognized = bool(score >= MIN_SIMILARITY and gap >= MIN_MARGIN and (not balance or nation != "Belarus"))
        name = "Hrodna" if matched == "Grodno" else str(matched)
        used = recognized and nation == baseline.country
        # Primary ranking may use a regional match only when the country already agrees.
        answer = name if used else baseline.city
        top = [f"{answer}, {baseline.country}"]
        if recognized:
            top.append(f"{name}, {nation}" if not used else f"{baseline.city}, {baseline.country}")
        top.extend(baseline.alternatives)
        canonical = "Hrodna" if city == "Grodno" else city
        details.append(dict(image_id=key, dataset=dataset, expected=[canonical, country], previous=[baseline.city, baseline.country],
                            new=[answer, baseline.country], reference=[name, nation], reference_score=float(score),
                            reference_margin=float(gap), accepted=recognized,
                            previous_top3=f"{canonical}, {country}" in [f"{baseline.city}, {baseline.country}", *baseline.alternatives],
                            new_top3=f"{canonical}, {country}" in list(dict.fromkeys(top))[:3]))
    scores = {}
    def correct(predicted, expected):
        return predicted[1] == expected[1] and city_key(predicted[0]) == city_key(expected[0])

    for group in ("all", "new_streets", "commons", "belarus"):
        sample = [r for r in details if group == "all" or r["dataset"] == group]
        scores[group] = dict(images=len(sample), country=sum(r["previous"][1] == r["expected"][1] for r in sample),
                             previous_city=sum(correct(r["previous"], r["expected"]) for r in sample),
                             new_city=sum(correct(r["new"], r["expected"]) for r in sample),
                             previous_top3=sum(r["previous_top3"] for r in sample),
                             new_top3=sum(r["new_top3"] for r in sample),
                             accepted=sum(r["accepted"] for r in sample))
    REPORT.mkdir(exist_ok=True)
    report = dict(gallery_images=len(gallery), gallery_cities=sorted(set(foreign["cities"])),
                  metrics=scores, predictions=details)
    name = "balanced_policy_test.json" if balance else "test.json"
    (REPORT / name).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "predictions"}, indent=2), flush=True)
    if (scores["all"]["new_city"] >= scores["all"]["previous_city"] and
            scores["commons"]["new_city"] >= scores["commons"]["previous_city"] and
            scores["new_streets"]["new_top3"] > scores["new_streets"]["previous_top3"]):
        target = WORK / "release.tmp.npz"
        np.savez_compressed(target, balanced=balance, **foreign)
        target.replace(WORK / "release.npz")


if __name__ == "__main__":
    main()
