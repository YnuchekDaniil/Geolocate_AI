"""Images and saved StreetCLIP vectors for the fixed 132-photo comparison."""
import json

import numpy as np

from evaluation.city_coverage import read_rows
from evaluation.collect_global_streets import WORK
from evaluation.global_course_dataset import FOLDER
from evaluation.global_examples import FOLDER as LANDMARKS
from utils import EXPERIMENTS, ROOT, reference_path


def samples():
    rows = json.loads((ROOT / "output/global_street_references/balanced_policy_test.json").read_text(
        encoding="utf-8"))["predictions"]
    with np.load(ROOT / "output/streetclip_semantics/international_embeddings.npz", allow_pickle=False) as data:
        commons = dict(zip(data["ids"], data["embeddings"], strict=True))
    with np.load(EXPERIMENTS / "streetclip_retrieval/test_flat_embeddings.npz", allow_pickle=False) as data:
        domestic = dict(zip(data["image_ids"], data["embeddings"], strict=True))
    foreign = {r["image_id"]: ROOT / r["path"] for r in read_rows(WORK / "manifest.csv")}
    photos = {r["image_id"]: FOLDER / r["file"]
              for r in json.loads((FOLDER / "reviewed.json").read_text(encoding="utf-8"))}
    for row in rows:
        key, group = row["image_id"], row["dataset"]
        if group == "commons":
            path, vector = photos.get(key, LANDMARKS / key), commons[key]
        elif group == "belarus":
            city = "Grodno" if row["expected"][0] == "Hrodna" else row["expected"][0]
            path, vector = reference_path(city, key), domestic[key]
        else:
            path = foreign[key]
            vector = np.load(WORK / "embeddings" / f"{key}.npy", allow_pickle=False)
        yield row, path, vector
