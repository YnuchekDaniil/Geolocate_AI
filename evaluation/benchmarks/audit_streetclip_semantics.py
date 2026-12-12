"""Compare three textual geolocation paths on identical image vectors."""
import csv
import json

import numpy as np
import torch

from evaluation.compare_global_search import city_key
from evaluation.fit_streetclip_regional import encode
from evaluation.global_course_dataset import FOLDER
from evaluation.global_examples import FOLDER as LANDMARKS
from models.streetclip_semantics import script_country_scores
from utils import EXPERIMENTS, ROOT, SEMANTIC_FEATURES, StreetGeolocator

REPORT = ROOT / "output/streetclip_semantics"
MODES = ("off", "legacy", "script")


@torch.inference_mode()
def predict(model, query):
    names = model.legacy_countries
    features = model.legacy_features
    logits = (query @ features.T)[0] * model.logit_scale
    original = logits.softmax(0)
    previous = original.clone()
    cues = []
    for category, cue_features in model.semantic_features.items():
        scores = ((query @ cue_features.T)[0] * model.logit_scale).softmax(0)
        winner = int(scores.argmax())
        if scores[winner] <= 0.5:
            continue
        label = SEMANTIC_FEATURES[category][winner]
        cues.append(label)
        top = previous.topk(10).indices
        country_prompts = model.scene_features(label, [names[int(i)] for i in top])
        likelihood = ((query @ country_prompts.T)[0] * model.logit_scale).softmax(0)
        previous[top] *= 1 + 0.5 * likelihood
    scripted = script_country_scores(model, query, features, names)
    predictions = {}
    for mode, scores in zip(MODES, (original, previous, scripted), strict=True):
        country = names[int(scores.argmax())]
        cities = tuple(model.catalog[country])
        city = cities[int((query @ model.names_features(country).T).argmax())]
        predictions[mode] = [country, city]
    return predictions, cues


def evaluate(model, split, samples):
    rows = []
    report = {mode: dict(country=0, city=0, country_rescued=0, country_regressed=0,
                         city_rescued=0, city_regressed=0, changed_country=0) for mode in MODES}
    for idx, (key, country, city, vector) in enumerate(samples, 1):
        predictions, cues = predict(model, torch.from_numpy(vector.astype(np.float32))[None])
        rows.append(dict(image_id=str(key), expected=[country, city], predictions=predictions, legacy_cues=cues))
        gold = city_key(city)
        old_country, old_city = predictions["off"]
        old_country_ok = old_country == country
        old_city_ok = old_country_ok and city_key(old_city) == gold
        for mode, (pred_country, pred_city) in predictions.items():
            nation_ok = pred_country == country
            city_ok = nation_ok and city_key(pred_city) == gold
            result = report[mode]
            result["country"] += nation_ok
            result["city"] += city_ok
            result["country_rescued"] += nation_ok and not old_country_ok
            result["country_regressed"] += old_country_ok and not nation_ok
            result["city_rescued"] += city_ok and not old_city_ok
            result["city_regressed"] += old_city_ok and not city_ok
            result["changed_country"] += pred_country != old_country
        if idx % 50 == 0:
            print(f"{split}: {idx} photographs", flush=True)
    summary = dict(images=len(rows), metrics=report)
    (REPORT / f"{split}.json").write_text(json.dumps(dict(**summary, predictions=rows), indent=2), encoding="utf-8")
    print(split, summary, flush=True)


def main():
    REPORT.mkdir(exist_ok=True)
    model = StreetGeolocator()
    for split in ("val", "test"):
        with np.load(EXPERIMENTS / f"streetclip_retrieval/{split}_flat_embeddings.npz") as sample:
            evaluate(model, f"belarus_{split}", zip(sample["image_ids"], ["Belarus"] * len(sample["image_ids"]),
                                                    sample["cities"], sample["embeddings"], strict=True))
    with (ROOT / "output/streetclip_regional/baseline_predictions.csv").open(newline="", encoding="utf-8-sig") as file:
        rows = [r for r in csv.DictReader(file) if r["dataset"] == "Commons"]
    reviewed = json.loads((FOLDER / "reviewed.json").read_text(encoding="utf-8"))
    names = {r["image_id"]: FOLDER / r["file"] for r in reviewed}
    archive = REPORT / "international_embeddings.npz"
    ids = np.array([r["image_id"] for r in rows])
    if archive.is_file():
        with np.load(archive) as source:
            if not np.array_equal(ids, source["ids"]):
                raise ValueError("International archive and manifest differ")
            vectors = source["embeddings"]
    else:
        paths = [names.get(key, LANDMARKS / key) for key in ids]
        vectors = encode(model, paths)
        np.savez_compressed(archive, ids=ids, embeddings=vectors)
    evaluate(model, "international", zip(ids, [r["expected_country"] for r in rows],
                                           [r["expected_city"] for r in rows], vectors, strict=True))


if __name__ == "__main__":
    main()
