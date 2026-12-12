"""Fit spatial candidate selection on held-out blocks of the existing validation set."""
import json
from itertools import product

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from evaluation import encode_belarus_salad as salad
from evaluation.belarus import error_summary
from evaluation.benchmark_belarus_salad import load
from evaluation.benchmark_coverage_25 import apply, candidates, split_inputs
from evaluation.benchmark_fresh_belarus import paired_intervals
from evaluation.benchmark_scene_consensus import sample_data
from evaluation.city_coverage import reserved_sequences
from evaluation.coverage_25 import OUTPUT as COVERAGE
from evaluation.train_belarus import distances
from models.belarus_salad import WORK
from models.belarus_salad_refinement import cache_directory
from models.belarus_spatial_ranking import coordinates, hypotheses, stream
from models.coverage_25 import RELEASE as EXTRA
from models.dense_belarus import RELEASE as DENSE
from models.finetuned_retrieval import RELEASE as APP_BASE
from models.fused_belarus_geolocator import RELEASE, STREET_GALLERY, REPEAT_GALLERY
from models.learned_belarus import GeoDescriptor, encode_index
from utils import ROOT

OUTPUT = ROOT / "output/belarus_spatial_ranking"
RADII = (350, 650, 950)


def gallery_fields():
    fields = ("image_ids", "cities", "sequence_ids", "latitudes", "longitudes", "embeddings", "means", "paths")
    with np.load(DENSE) as dense, np.load(REPEAT_GALLERY) as repeat, np.load(STREET_GALLERY) as street:
        gallery = {key: np.concatenate([data[key] for data in (dense, repeat, street)]) for key in fields}
    with np.load(EXTRA) as data:
        extra = {key: data[key] for key in fields}
        coverage_settings = json.loads(data["settings"].item())
    reserved = reserved_sequences()
    if any(reserved.intersection(index["sequence_ids"]) for index in (gallery, extra)):
        raise ValueError("Gallery contains reserved capture sequences")
    return gallery, extra, coverage_settings


def descriptors(gallery):
    with np.load(RELEASE) as release, np.load(APP_BASE) as learned, np.load(WORK / "adaptation.npz") as adapted:
        if not (np.array_equal(release["ids"], gallery["image_ids"])
                and np.array_equal(adapted["ids"], gallery["image_ids"])):
            raise ValueError("Descriptors do not match the deployed gallery")
        initial, final = GeoDescriptor().eval(), GeoDescriptor().eval()
        initial.load_state_dict({key: torch.from_numpy(learned[f"model.{key}"]) for key in initial.state_dict()})
        final.load_state_dict({key: torch.from_numpy(release[f"epoch120.{key}"]) for key in final.state_dict()})
        configs = json.loads(learned["configuration"].item()), json.loads(release["settings"].item())["continuation"]
        refs = release["original_ref"], release["final_ref"]
        signature = adapted["signature"].item()
    salad.WORK = cache_directory()
    database = salad.encoded("gallery", gallery["image_ids"], signature)
    database /= np.linalg.norm(database, axis=1, keepdims=True)
    return initial, final, configs, refs, signature, database


def baseline_inputs(split, extra, coverage_settings):
    plan, base, extra_scores, guesses = split_inputs(split, extra)
    if split == "val":
        base = apply(base, candidates(plan, base, extra_scores, guesses, extra, coverage_settings[0]),
                     *coverage_settings[1:])
    else:
        with np.load(COVERAGE / "new_reference_points.npz") as snapshot:
            if not np.array_equal(plan["image_ids"], snapshot["ids"]):
                raise ValueError("Test order differs from deployed baseline")
            base = snapshot["points"]
    return plan, base, extra_scores, guesses


def gallery_scores(split, plan, gallery, extra, assets):
    initial, final, (learned, continuation), (initial_ref, final_ref), signature, salad_ref = assets
    ids, queries = sample_data(split)
    if not np.array_equal(ids, plan["image_ids"]):
        raise ValueError("Query gallery and evaluation order differ")
    if set(plan["sequence_ids"]).intersection(gallery["sequence_ids"]) or set(
        plan["sequence_ids"]
    ).intersection(extra["sequence_ids"]):
        raise ValueError("Evaluation drives overlap a gallery")
    original, _ = encode_index(initial, queries)
    adapted, _ = encode_index(final, queries)
    q = salad.encoded(split, ids, signature)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    weight, blend = learned["metric_weight"], continuation["weight"]
    for offset in range(0, len(ids), 40):
        batch = slice(offset, offset + 40)
        raw = .65 * (queries["embeddings"][batch] @ gallery["embeddings"].T) + .35 * (
            queries["means"][batch] @ gallery["means"].T)
        dino = (1 - weight) * raw + (weight - blend) * (original[batch] @ initial_ref.T) + blend * (
            adapted[batch] @ final_ref.T)
        sal = q[batch] @ salad_ref.T
        yield offset, dino, sal


def propose(split, gallery, extra, coverage_settings, assets):
    plan, base, extra_scores, guesses = baseline_inputs(split, extra, coverage_settings)
    coords, xcoords = coordinates(gallery), coordinates(extra)
    rows = {radius: [] for radius in RADII}
    errors = distances(plan["truth"], base)
    for offset, dino, sal in gallery_scores(split, plan, gallery, extra, assets):
        for j, i in enumerate(range(offset, min(offset + 40, len(base)))):
            if plan["paused"][i]:
                for examples in rows.values():
                    examples.append((base[i:i + 1], np.zeros((1, 10)), errors[i:i + 1]))
                continue
            sources = (stream(gallery, coords, dino[j], guesses[i]), stream(gallery, coords, sal[j], guesses[i]),
                       stream(extra, xcoords, extra_scores[i], guesses[i]))
            for radius, examples in rows.items():
                points, features = hypotheses(base[i], sources, radius)
                features = np.column_stack((features, np.arange(len(points)) == 0))
                error = distances(np.broadcast_to(plan["truth"][i], points.shape), points)
                examples.append((points, features, error))
        if (offset // 40) % 4 == 0 or offset + 40 >= len(base):
            print(f"{split}: reviewed {min(offset + 40, len(base))}/{len(base)} candidate sets", flush=True)
    return plan, base, rows


def fit(examples):
    x = np.concatenate([item[1] for item in examples])
    y = np.concatenate([item[2] <= 1000 for item in examples])
    weights = np.concatenate([np.full(len(item[0]), 1. / len(item[0])) for item in examples])
    scaler = StandardScaler().fit(x, sample_weight=weights)
    ranker = LogisticRegression(C=1., max_iter=500).fit(scaler.transform(x), y, sample_weight=weights)
    return scaler, ranker


def predict(examples, model):
    scaler, ranker = model
    lengths = [len(item[0]) for item in examples]
    samples = np.concatenate([item[1] for item in examples])
    values = ranker.predict_proba(scaler.transform(samples))[:, 1]
    return np.split(values, np.cumsum(lengths)[:-1])


def select(example, scores, threshold, max_move):
    points, features, _ = example
    allowed = np.expm1(features[:, -2]) * 300 <= max_move
    allowed[0] = True
    best = int(np.where(allowed, scores, -np.inf).argmax())
    return best if scores[best] - scores[0] > threshold else 0


def quality(errors):
    return int(np.sum(errors <= 1000)), -float(np.median(errors)), int(np.sum(errors <= 500))


def calibration(plan, proposals):
    groups = np.char.add(plan["city"].astype(str), plan["spatial_blocks"].astype(str))
    best, choice = quality(np.array([e[2][0] for e in proposals[RADII[0]]])), None
    for radius, rows in proposals.items():
        oof = [None] * len(rows)
        for train, val in GroupKFold(5).split(rows, groups=groups):
            model = fit([rows[i] for i in train])
            for i, scores in zip(val, predict([rows[i] for i in val], model), strict=True):
                oof[i] = scores
        for threshold, cap in product((.015, .04, .08, .14, .2), (1500, 4000, 8000, 15000)):
            selected = [e[2][select(e, scores, threshold, cap)] for e, scores in zip(rows, oof, strict=True)]
            current = quality(np.asarray(selected))
            if current > best:
                best, choice = current, (radius, threshold, cap)
    return choice, best


def main():
    torch.set_num_threads(4)
    gallery, extra, coverage = gallery_fields()
    assets = descriptors(gallery)
    val, _, val_rows = propose("val", gallery, extra, coverage, assets)
    settings, score = calibration(val, val_rows)
    print(f"Frozen validation settings {settings}: {score}", flush=True)
    plan, base, rows = propose("test", gallery, extra, coverage, assets)
    radius = settings[0] if settings else RADII[1]
    tests = rows[radius]
    before = np.array([e[2][0] for e in tests])
    scores = predict(tests, fit(val_rows[radius])) if settings else None
    picks = [select(e, s, *settings[1:]) for e, s in zip(tests, scores, strict=True)] if settings else [0] * len(tests)
    after = np.array([e[2][j] for e, j in zip(tests, picks, strict=True)])
    points = np.stack([e[0][j] for e, j in zip(tests, picks, strict=True)])
    nearest = np.array([e[2].min() for e in tests])
    paired = [dict(city=str(city), spatial_block=str(block), dense_error_m=old, final_error_m=new)
              for city, block, old, new in zip(plan["city"], plan["spatial_blocks"], before, after, strict=True)]
    passed = (quality(after) > quality(before) and np.median(after) < np.median(before)
              and all((after[plan["city"] == city] <= 1000).sum() >= (before[plan["city"] == city] <= 1000).sum()
                      for city in np.unique(plan["city"])))
    report = dict(settings=settings, passes_comparison=passed, images=len(before),
                  before=error_summary(before), after=error_summary(after),
                  oracle_within_1km=int((nearest <= 1000).sum()),
                  rescued=int(((before > 1000) & (after <= 1000)).sum()),
                  regressed=int(((before <= 1000) & (after > 1000)).sum()),
                  by_city={str(city): dict(before=error_summary(before[plan["city"] == city]),
                                           after=error_summary(after[plan["city"] == city]))
                           for city in np.unique(plan["city"])},
                  paired_95=paired_intervals(paired)["paired_improvement"])
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(OUTPUT / "points.npz", ids=plan["image_ids"], base=base, points=points,
                        before=before, after=after, cities=plan["city"], nearest=nearest)
    if settings:
        scaler, ranker = fit(val_rows[radius])
        np.savez(OUTPUT / "candidate.npz", settings=settings, center=scaler.mean_, scale=scaler.scale_,
                 weight=ranker.coef_[0], intercept=ranker.intercept_[0])
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
