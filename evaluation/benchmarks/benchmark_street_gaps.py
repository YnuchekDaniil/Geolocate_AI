import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from evaluation.belarus import error_summary
from evaluation.benchmark_continuation import case, suggested
from evaluation.benchmark_fresh_belarus import paired_intervals
from evaluation.benchmark_repeat_drives import extra, geometric_proposals, labels
from evaluation.benchmark_scene_consensus import sample_data
from evaluation.build_repeat_drives import read
from evaluation.city_coverage import read_rows, write_rows
from evaluation.continue_belarus import REPORT as INCUMBENT_REPORT
from evaluation.mine_geometric_pairs import BASE
from evaluation.street_gaps import REPORT, WORK
from evaluation.train_belarus import distances
from evaluation.train_belarus_reranker import records
from evaluation.train_street_gaps import GALLERY, STEPS, gallery, incumbent
from models.belarus_geometry import geometric_evidence, local_features, reference_features
from models.belarus_reranker import file_digest
from models.finetuned_retrieval import base_city_margin, learned_city, load_state, read_classifier
from models.learned_belarus import GeoDescriptor, encode_index
from models.repeat_drives import geometry_update, shortlist
from utils import ROOT

SETTINGS = REPORT / "validation.json"


def load_inputs(split):
    index, old_gallery, original_count, new_start = gallery()
    ids, query = sample_data(split)
    known = {row["image_id"]: (row, past) for row, past in records(split)}
    if set(ids) != known.keys():
        raise ValueError("Hold-out IDs and baseline evidence differ")
    rows = [known[key] for key in ids]
    with np.load(BASE, allow_pickle=False) as data:
        engine = load_state(GeoDescriptor(), data)
        config = json.loads(data["configuration"].item())
    original_query, original_logits = encode_index(engine, query)
    added = {key: index[key][new_start:] for key in ("embeddings", "means")}
    original_extra, _ = encode_index(engine, added)
    original_similarity = original_query @ np.concatenate((old_gallery, original_extra)).T
    raw = 0.65 * (query["embeddings"] @ index["embeddings"].T) + 0.35 * (query["means"] @ index["means"].T)
    margin = base_city_margin(query["embeddings"], query["means"], read_classifier())
    past_geometry = extra(split, rows)
    state, source = incumbent()
    return dict(index=index, rows=rows, inputs=query, config=config, original_logits=original_logits, raw=raw,
                original_similarity=original_similarity, city_margin=margin, old_geometry=past_geometry,
                original_count=original_count, new_start=new_start, state=state, source=source)


def representation(data, step, directory=WORK):
    model = GeoDescriptor()
    source = data["source"] if step == 0 else directory / f"additional_{step:02}.pt"
    archive = torch.load(source, weights_only=True, map_location="cpu")
    if step and (archive["gallery"] != file_digest(GALLERY) or archive["source"] != file_digest(data["source"])):
        raise ValueError("Training checkpoint and street-gap gallery differ")
    model.load_state_dict(archive["model"])
    query, logits = encode_index(model, data["inputs"])
    refs, _ = encode_index(model, data["index"])
    return query @ refs.T, logits


def geometry_path(split, image_id):
    return WORK / f"geometry_{split}" / f"{image_id}.npz"


def geometry_signature(data):
    return (file_digest(GALLERY), file_digest(data["source"]))


def cache(split):
    data = load_inputs(split)
    rows, index, config = (data[k] for k in ("rows", "index", "config"))
    geometry_path(split, rows[0][0]["image_id"]).parent.mkdir(exist_ok=True)
    signature = geometry_signature(data)
    incumbent_scores = representation(data, 0)[0]
    blend = config["metric_weight"]
    scores = (1 - blend) * data["raw"] + blend * incumbent_scores

    def one(i):
        row, q = rows[i]
        destination = geometry_path(split, row["image_id"])
        if destination.is_file():
            with np.load(destination, allow_pickle=False) as previous:
                if tuple(previous["signature"]) == signature:
                    return
        extra_rows, evidence = [], []
        if not q.geometry_verified:
            extra_rows = shortlist(index, data["new_start"], data["raw"][i], scores[i])
            query = local_features(read(ROOT / row["path"]))
            evidence = [
                geometric_evidence(query, reference_features(str(index["image_ids"][j]), ROOT / index["paths"][j]),
                                   include_weak=False, use_blas=True)[0] for j in extra_rows
            ]
        temp = destination.with_suffix(".tmp.npz")
        np.savez_compressed(temp, rows=np.asarray(extra_rows, dtype=int), support=np.asarray(evidence, dtype=np.float32),
                            signature=signature)
        temp.replace(destination)

    with ThreadPoolExecutor(max_workers=7) as pool:
        for i, _ in enumerate(pool.map(one, range(len(rows))), 1):
            if i % 50 == 0 or i == len(rows):
                print(f"{split}: street-gap geometry {i}/{len(rows)}", flush=True)


def geometry(data, split, expanded):
    index, rows, prior = (data[k] for k in ("index", "rows", "old_geometry"))
    reference = geometric_proposals(index, data["original_count"], rows, prior, 16.0, 4.0)
    if not expanded:
        return reference
    signature = geometry_signature(data)
    for i, (row, previous) in enumerate(rows):
        if previous.geometry_verified:
            continue
        with np.load(geometry_path(split, row["image_id"]), allow_pickle=False) as pack:
            if tuple(pack["signature"]) != signature:
                raise ValueError("Cached geometry uses a different gallery")
            ids = np.concatenate((prior[i][0], pack["rows"]))
            support = np.concatenate((prior[i][1], pack["support"]))
        proposal = geometry_update(index, data["new_start"], ids, support, 16.0, 4.0)
        if proposal is not None:
            reference[i] = proposal
    return reference


def retrieval_signals(data, learned, logits):
    config = data["config"]
    mix = data["state"]["weight"]
    scores = (1 - config["metric_weight"]) * data["raw"] + config["metric_weight"] * data["original_similarity"]
    scores += mix * (learned - data["original_similarity"])
    portion = mix / config["metric_weight"]
    cities = (learned_city(data["city_margin"], portion * logits + (1 - portion) * data["original_logits"], config["city_weight"])
              if data["state"]["switch_city"] else None)
    return scores, cities


def forecast_from_signals(data, scores, cities, proposals, expanded=True):
    index, rows, config = (data[k] for k in ("index", "rows", "config"))
    if not expanded:
        end = data["new_start"]
        index = {key: value[:end] for key, value in index.items()}
        scores = scores[:, :end]
    prediction, positions = suggested(index, rows, scores, proposals, config, cities)
    truth, actual = labels(rows)
    past = np.asarray([q.city for _, q in rows]), np.stack([q.old_point for _, q in rows])
    score, errors, positions = case(truth, actual, past, prediction, positions, data["state"]["cap"])
    return score, errors, positions, prediction


def forecast(data, learned, logits, proposals, expanded=True):
    scores, cities = retrieval_signals(data, learned, logits)
    return forecast_from_signals(data, scores, cities, proposals, expanded)


def fit():
    data = load_inputs("val")
    initial, original_logits = representation(data, 0)
    old, new = (geometry(data, "val", flag) for flag in (False, True))
    compare = []
    baseline = forecast(data, initial, original_logits, old, expanded=False)
    score, errors, *_ = forecast(data, initial, original_logits, new, expanded=False)
    compare.append(dict(policy="geometry_only", step=0, weight=0.0, score=score, errors=error_summary(errors)))
    score, errors, *_ = forecast(data, initial, original_logits, new)
    compare.append(dict(policy="new_catalog", step=0, weight=0.0, score=score, errors=error_summary(errors)))
    for step in STEPS:
        adapted, logits = representation(data, step)
        for weight in (0.4, 0.7, 1.0):
            sim = (1 - weight) * initial + weight * adapted
            city_logits = (1 - weight) * original_logits + weight * logits
            score, errors, *_ = forecast(data, sim, city_logits, new)
            compare.append(dict(policy="trained", step=step, weight=weight, score=score, errors=error_summary(errors)))
        print(f"Street-gap validation after {step} epochs: {max(r['score'] for r in compare if r['step'] == step):.5f}", flush=True)
    best = max(compare, key=lambda r: r["score"])
    trained = max((row for row in compare if row["step"]), key=lambda r: r["score"])
    result = dict(images=len(data["rows"]), incumbent_score=baseline[0], incumbent=error_summary(baseline[1]),
                  selection=best, trained_selection=trained, grid=compare, signature=geometry_signature(data))
    SETTINGS.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "grid"}), flush=True)


def test():
    config = json.loads(SETTINGS.read_text(encoding="utf-8"))
    best = config["selection"]
    trained = config["trained_selection"]
    data = load_inputs("test")
    if tuple(config["signature"]) != geometry_signature(data):
        raise ValueError("Gallery or original checkpoint changed after validation")
    rows = data["rows"]
    initial, original_logits = representation(data, 0)
    old, new = (geometry(data, "test", flag) for flag in (False, True))
    incumbent_run = forecast(data, initial, original_logits, old, expanded=False)
    geometry_run = forecast(data, initial, original_logits, new, expanded=False)
    gallery_run = forecast(data, initial, original_logits, new)
    adapted, logits = representation(data, trained["step"])
    weight = trained["weight"]
    trained_run = forecast(data, (1 - weight) * initial + weight * adapted,
                           (1 - weight) * original_logits + weight * logits, new)
    choices = dict(incumbent=incumbent_run, geometry_only=geometry_run, new_catalog=gallery_run, trained=trained_run)
    prior = {r["image_id"]: r for r in read_rows(INCUMBENT_REPORT / "predictions.csv")}
    comparison = np.asarray([[float(prior[r["image_id"]][f"selected_{axis}"]) for axis in ("latitude", "longitude")]
                             for r, _ in rows])
    if distances(comparison, incumbent_run[2]).max() > 5 or any(
            prior[r["image_id"]]["selected_city"] != city for (r, _), city in zip(rows, incumbent_run[3], strict=True)):
        raise ValueError("Epoch 40 predictions differ from the published benchmark")
    actual, true_cities = labels(rows)
    baseline = distances(actual, comparison)
    rows = [dict(image_id=r["image_id"], city=r["city"], sequence_id=r["sequence_id"], spatial_block=r["spatial_block"],
                 latitude=actual[i, 0], longitude=actual[i, 1], dense_error_m=baseline[i]) for i, (r, _) in enumerate(rows)]
    results = {}
    for name, (_, error, positions, cities) in choices.items():
        for i, row in enumerate(rows):
            row.update({f"{name}_city": cities[i], f"{name}_latitude": positions[i, 0], f"{name}_longitude": positions[i, 1],
                        f"{name}_error_m": error[i]})
        results[name] = dict(errors=error_summary(error), city_correct=int((cities == true_cities).sum()),
                             rescued=int(((baseline > 1000) & (error <= 1000)).sum()),
                             regressed=int(((baseline <= 1000) & (error > 1000)).sum()),
                             paired_bootstrap_95=paired_intervals([dict(r, final_error_m=e) for r, e in zip(rows, error, strict=True)]),
                             by_city={key: error_summary(error[true_cities == key]) for key in np.unique(true_cities)})
    outcome = dict(images=len(rows), gallery_before=data["new_start"], gallery_after=len(data["index"]["image_ids"]),
                   selection=best, trained_selection=trained, results=results)
    write_rows(REPORT / "predictions.csv", list(rows[0]), rows)
    (REPORT / "test.json").write_text(json.dumps(outcome, indent=2), encoding="utf-8")
    print(json.dumps(outcome), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("cache-val", "cache-test", "fit", "test"))
    args = cli.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    with threadpool_limits(limits=1 if args.stage.startswith("cache-") else 4):
        if args.stage.startswith("cache-"):
            cache(args.stage[6:])
        else:
            (fit if args.stage == "fit" else test)()
