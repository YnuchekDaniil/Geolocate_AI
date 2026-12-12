"""Compare the previous and current global searches with the same image vectors."""
import argparse
import csv
import json
import unicodedata

import numpy as np
import torch
from PIL import Image, ImageOps

from evaluation.global_examples import FOLDER
from utils import EXPERIMENTS, ROOT, SEMANTIC_FEATURES, StreetGeolocator, reference_path


def legacy_ranker(model):
    with (ROOT / "data/worldcities.csv").open(encoding="utf-8-sig", newline="") as src:
        eligible = {row["country"] for row in csv.DictReader(src) if float(row["population"] or 0) >= 100000}
    countries = tuple(sorted(eligible))
    country_features = model.encode_text(countries)

    def predict(query):
        def probabilities(features):
            return ((query @ features.T)[0] * model.logit_scale).softmax(dim=0)
        scores = probabilities(country_features)
        for category, features in model.semantic_features.items():
            likelihood = probabilities(features)
            if likelihood.max() > 0.5:
                label = SEMANTIC_FEATURES[category][int(likelihood.argmax())]
                top = scores.topk(10).indices
                features = model.scene_features(label, [countries[i] for i in top])
                scores[top] *= 1 + probabilities(features) * 0.5
        country = countries[int(scores.argmax())]
        names = tuple(model.catalog[country])
        city = names[int(probabilities(model.names_features(country)).argmax())]
        return model.catalog[country][city]
    return predict


def examples(model, split):
    if split == "international":
        for row in json.loads((FOLDER / "manifest.json").read_text(encoding="utf-8")):
            with Image.open(FOLDER / row["file"]) as photo:
                result, features = model.locate(photo, promote_joint=True)
            yield row["title"], row["city"], row["country"], torch.from_numpy(features)[None], result
    else:
        with np.load(EXPERIMENTS / "streetclip_retrieval/test_flat_embeddings.npz") as data:
            for field in ("image_ids", "sequence_ids"):
                if np.intersect1d(data[field], model.visual_index[field]).size:
                    raise ValueError(f"Reference and control share {field}")
            vectors = torch.from_numpy(data["embeddings"].astype("float32"))
            for key, city, vector in zip(data["image_ids"], data["cities"], vectors, strict=True):
                with Image.open(reference_path(str(city), str(key))) as source:
                    photo = ImageOps.exif_transpose(source).convert("RGB")
                result = model.verify_image(photo, vector.numpy(), model.rank_query(vector[None], promote_joint=True))
                yield str(key), str(city), "Belarus", vector[None], result


def city_key(name):
    name = "".join(c for c in unicodedata.normalize("NFKD", name.casefold()) if not unicodedata.combining(c))
    return "grodno" if name == "hrodna" else name


def compare(model, previous, split):
    counts = {method: dict(country=0, city=0) for method in ("previous", "joint", "app")}
    rows = []
    for key, city, country, vector, result in examples(model, split):
        old = previous(vector)
        verified = bool(result.method)
        app = result if verified else old
        rows.append(dict(image=key, expected=[city, country], previous=[old.city, old.country],
                         joint=[result.city, result.country], app=[app.city, app.country],
                         joint_alternatives=result.alternatives, verified=verified))
        for method, loc in (("previous", old), ("joint", result), ("app", app)):
            counts[method]["country"] += int(loc.country == country)
            counts[method]["city"] += int(loc.country == country and city_key(loc.city) == city_key(city))
    report = dict(images=len(rows), scope=split, counts=counts, predictions=rows)
    path = ROOT / "output/global_search"
    path.mkdir(exist_ok=True)
    (path / f"{split}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(split, counts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("splits", choices=("international", "belarus"), nargs="+")
    args = cli.parse_args()
    model = StreetGeolocator()
    previous = legacy_ranker(model)
    for split in args.splits:
        compare(model, previous, split)
