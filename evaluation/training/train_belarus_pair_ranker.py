import argparse
import json
from functools import lru_cache
from itertools import product

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from evaluation.belarus import error_summary
from evaluation.benchmark_fresh_belarus import paired_intervals
from evaluation.benchmark_scene_consensus import sample_data
from evaluation.city_coverage import reserved_sequences, write_rows
from evaluation.mine_geometric_pairs import BASE
from evaluation.patch_consensus_belarus import CHECKPOINT, saved
from evaluation.train_belarus import distances
from evaluation.train_belarus_reranker import utility
from evaluation.train_street_gaps import GALLERY, gallery, incumbent, publish
from models.belarus_pair_ranker import PairRanker, rank_features, ranking_loss, select
from models.belarus_reranker import file_digest
from models.belarus_v2 import CITIES
from models.dense_belarus import distance_matrix_m, nearby_candidates, refine_location
from models.finetuned_retrieval import base_city_margin, learned_city, load_state, read_classifier
from models.learned_belarus import GeoDescriptor, encode_index
from utils import DATASET, ROOT

WORK = DATASET / "belarus_pair_ranker_v1"
REPORT = ROOT / "output" / "belarus_pair_ranker"
MODEL = WORK / "candidate.pt"
SEED = 55261


def signature():
    return [file_digest(p) for p in (GALLERY, BASE, CHECKPOINT, incumbent()[1])]


def training_queries(index):
    rng = np.random.default_rng(SEED)
    selection = []
    for city in CITIES:
        seen, blocks = set(), {}
        for j in rng.permutation(np.flatnonzero(index["cities"] == city)):
            sequence = index["sequence_ids"][j]
            if sequence not in seen:
                blocks.setdefault(index["spatial_blocks"][j], []).append(j)
                seen.add(sequence)
        selection.extend([j for depth in range(max(map(len, blocks.values())))
                          for rows in blocks.values() for j in rows[depth:depth + 1]][:1400])
    return np.asarray(selection)


@lru_cache(maxsize=1)
def retrieval_assets():
    index, *_ = gallery()
    if set(index["sequence_ids"]) & reserved_sequences():
        raise ValueError("Reserved sequence in the gallery")
    state, _ = incumbent()
    sig = signature()
    with np.load(BASE, allow_pickle=False) as archive:
        initial = load_state(GeoDescriptor(), archive)
        config = json.loads(archive["configuration"].item())
    adapted = GeoDescriptor()
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if checkpoint["gallery"] != sig[0] or checkpoint["source"] != sig[3]:
        raise ValueError("Epoch 120 does not match gallery")
    adapted.load_state_dict(checkpoint["model"])
    prior_refs, prior_logits = encode_index(initial, index)
    final_refs, final_logits = encode_index(adapted, index)
    return index, state, sig, config, initial, adapted, prior_refs, prior_logits, final_refs, final_logits, read_classifier()


def create(split):
    index, state, sig, config, initial, adapted, prior_refs, prior_logits, final_refs, final_logits, classifier = retrieval_assets()
    embeddings = {name: index[name] for name in ("embeddings", "means")}
    points = np.column_stack((index["latitudes"], index["longitudes"]))
    reference_cities = index["cities"]
    city_masks = [reference_cities == city for city in CITIES]
    blend = state["weight"]
    proportion = blend / config["metric_weight"]
    if split == "train":
        keys = training_queries(index)
        sequence = index["sequence_ids"][keys]
        metadata = dict(image_ids=index["image_ids"][keys], city=reference_cities[keys], truth=points[keys],
                        sequence_ids=sequence, spatial_blocks=index["spatial_blocks"][keys],
                        paused=np.zeros(len(keys), dtype=bool))
        queries = {name: data[keys] for name, data in embeddings.items()}
        p, logits_0 = prior_refs[keys], prior_logits[keys]
        f, logits_1 = final_refs[keys], final_logits[keys]
    else:
        ids, queries = sample_data(split)
        cached = saved(split)
        if not np.array_equal(ids, cached["image_ids"]):
            raise ValueError("Cached predictions and queries differ")
        if list(cached["signatures"]) != [sig[0], sig[3], sig[2]]:
            raise ValueError("Cached predictions use different weights")
        if set(cached["sequence_ids"]) & set(index["sequence_ids"]):
            raise ValueError("Evaluation queries share capture sequences with gallery")
        metadata = {name: cached[name] for name in ("image_ids", "city", "truth", "sequence_ids", "spatial_blocks", "paused")}
        p, logits_0 = encode_index(initial, queries)
        f, logits_1 = encode_index(adapted, queries)
    margin = base_city_margin(queries["embeddings"], queries["means"], classifier)
    logits = proportion * logits_1 + (1 - proportion) * logits_0
    cities = learned_city(margin, logits, config["city_weight"])
    signed_margin = margin + config["city_weight"] * np.tanh((logits[:, 1] - logits[:, 0]) / 2)
    features, proposals, labels, ids = [], [], [], []
    for start in range(0, len(p), 64):
        batch = slice(start, start + 64)
        vlad = queries["embeddings"][batch] @ embeddings["embeddings"].T
        means = queries["means"][batch] @ embeddings["means"].T
        before = p[batch] @ prior_refs.T
        current = f[batch] @ final_refs.T
        mixed = ((1 - config["metric_weight"]) * (0.65 * vlad + 0.35 * means)
                 + config["metric_weight"] * before + blend * (current - before))
        for j in range(len(vlad)):
            i = start + j
            allowed = index["sequence_ids"] != sequence[i] if split == "train" else np.ones(len(points), bool)
            ranked = [nearby_candidates(index, mixed[j], mask & allowed) for mask in city_masks]
            shortlist = np.concatenate([r[:20] for r in ranked])
            if len(shortlist) != 40:
                raise ValueError("Need 20 independent series per city")
            if split != "train":
                base, city = cached["baseline"][i], cached["baseline_city"][i]
            else:
                city = cities[i]
                chosen = ranked[CITIES.index(city)]
                local_points = points[chosen]
                base = refine_location(local_points, mixed[j, chosen], distance_matrix_m(local_points), (0, 0), config)
            candidate_cities = np.concatenate(([city], reference_cities[shortlist]))
            codes = np.searchsorted(CITIES, candidate_cities)
            all_points = np.vstack((base, points[shortlist]))
            score = np.column_stack([scores[j, shortlist] for scores in (mixed, vlad, means, before, current)])
            base_distances = distance_matrix_m(all_points)[0, 1:]
            nearest = int(np.argmin(base_distances))
            close = base_distances <= 300
            base_support = score[close].mean(axis=0) if close.any() else score[nearest]
            bins = (index["embeddings"][shortlist] * queries["embeddings"][i]).reshape(40, 32, 384).sum(axis=2)
            features.append(rank_features(all_points, np.r_[1, np.zeros(40)], np.vstack((base_support, score)), score,
                                          np.vstack((bins[nearest], bins)), codes, signed_margin[i] * np.array([-1, 1])))
            proposals.append(all_points)
            labels.append(candidate_cities)
            ids.append(np.concatenate(([""], index["image_ids"][shortlist])))
        if (start // 64) % 8 == 0:
            print(f"{split}: mined {min(start + 64, len(p))}/{len(p)} queries", flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    temp = WORK / f"{split}.tmp.npz"
    np.savez_compressed(temp, **metadata, features=features, proposals=proposals, cities=labels,
                        reference_ids=ids, signature=sig)
    publish(temp, WORK / f"{split}.npz")


def load(split):
    with np.load(WORK / f"{split}.npz", allow_pickle=False) as archive:
        return dict(archive)


def errors(data):
    points = data["proposals"]
    truth = np.broadcast_to(data["truth"][:, None, :], points.shape)
    return distances(truth.reshape(-1, 2), points.reshape(-1, 2)).reshape(points.shape[:2])


def objective(error):
    return float(0.62 * np.mean(error <= 1000) + 0.24 * np.mean(error <= 500) + 0.14 * np.mean(error <= 2000))


def fit():
    train, val = load("train"), load("val")
    if not np.array_equal(train["signature"], val["signature"]) or set(train["sequence_ids"]) & set(val["sequence_ids"]):
        raise ValueError("Train and validation assets or sequence separation failed")
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    mean = train["features"].mean(axis=(0, 1))
    scale = np.maximum(train["features"].std(axis=(0, 1)), 1e-4)
    features, val_x = (torch.from_numpy(((d["features"] - mean) / scale).clip(-15, 15)) for d in (train, val))
    train_error = errors(train)
    y, e = (torch.from_numpy(x.astype(np.float32)) for x in (utility(train_error), train_error))
    val_error = errors(val)
    model = PairRanker(features.shape[-1], 80)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.02)
    best, best_weights, history = None, None, []
    for epoch in range(1, 41):
        model.train()
        for batch in np.array_split(rng.permutation(len(features)), (len(features) + 63) // 64):
            optimizer.zero_grad()
            loss = ranking_loss(model(features[batch]), y[batch], e[batch])
            loss.backward()
            optimizer.step()
        if epoch not in (1, 4, 8, 12, 20, 30, 40):
            continue
        model.eval()
        with torch.inference_mode():
            score = model(val_x).numpy()
        best_epoch = -1.0
        for decision, cross in product((0.0, 0.35, 0.75, 1.2, 1.8, 2.5), (0.0, 0.7, 1.4, 3.0, 20.0)):
            selected = select(score, val["cities"], val["paused"], decision, cross)
            if not selected.any():
                continue
            error = val_error[np.arange(len(selected)), selected]
            value = objective(error)
            best_epoch = max(value, best_epoch)
            key = (value, -np.count_nonzero(selected))
            if best is None or key > best[0]:
                best = key, dict(epoch=epoch, margin=decision, cross_city=cross, changed=int(np.count_nonzero(selected)),
                                 after=error_summary(error))
                best_weights = {name: param.detach().clone() for name, param in model.state_dict().items()}
        history.append(dict(epoch=epoch, score=best_epoch))
        print(f"epoch {epoch}: best validation score {best_epoch:.5f}; baseline {objective(val_error[:, 0]):.5f}", flush=True)
    if best is None:
        raise ValueError("No ranker configuration changes a validation prediction")
    temporary = MODEL.with_suffix(".tmp")
    torch.save(dict(model=best_weights, mean=torch.from_numpy(mean), scale=torch.from_numpy(scale),
                    validation=best[1], train_sequences=train["sequence_ids"].tolist(),
                    val_sequences=val["sequence_ids"].tolist(), signature=train["signature"].tolist()), temporary)
    publish(temporary, MODEL)
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json("validation", dict(training_queries=len(train["truth"]), candidates_per_query=40,
                                 near_and_far_training_queries=int(((train_error.min(axis=1) <= 1000) &
                                                                    (train_error.max(axis=1) > 1000)).sum()),
                                 queries=len(val_error), before=error_summary(val_error[:, 0]), chosen=best[1], history=history))


def write_json(name, result):
    target = REPORT / f"{name}.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)


def test():
    data = load("test")
    bundle = torch.load(MODEL, weights_only=True, map_location="cpu")
    if bundle["signature"] != list(data["signature"]) or set(bundle["train_sequences"] + bundle["val_sequences"]) & set(data["sequence_ids"]):
        raise ValueError("Test assets or sequence separation failed")
    model = PairRanker(data["features"].shape[-1], 80)
    model.load_state_dict(bundle["model"])
    model.eval()
    config = bundle["validation"]
    with torch.inference_mode():
        score = model(((torch.from_numpy(data["features"]) - bundle["mean"]) / bundle["scale"]).clamp(-15, 15)).numpy()
    selected = select(score, data["cities"], data["paused"], config["margin"], config["cross_city"])
    rows = np.arange(len(selected))
    distance = errors(data)
    before, after = distance[:, 0], distance[rows, selected]
    predicted, guesses = data["cities"][rows, selected], data["proposals"][rows, selected]
    exported = [dict(image_id=id_, city=data["city"][i], sequence_id=data["sequence_ids"][i],
                     spatial_block=data["spatial_blocks"][i], latitude=data["truth"][i, 0], longitude=data["truth"][i, 1],
                     baseline_latitude=data["proposals"][i, 0, 0], baseline_longitude=data["proposals"][i, 0, 1],
                     predicted_latitude=guesses[i, 0], predicted_longitude=guesses[i, 1],
                     baseline_city=data["cities"][i, 0], predicted_city=predicted[i],
                     dense_error_m=before[i], final_error_m=after[i], nearest_candidate_m=distance[i, 1:].min(),
                     selected_reference_id=data["reference_ids"][i, selected[i]]) for i, id_ in enumerate(data["image_ids"])]
    result = dict(images=len(rows), before=error_summary(before), after=error_summary(after), chosen=config,
                  changed=int(np.count_nonzero(selected)), city_changes=int((data["cities"][:, 0] != predicted).sum()),
                  city_correct_before=int((data["cities"][:, 0] == data["city"]).sum()), city_correct_after=int((predicted == data["city"]).sum()),
                  rescued=int(((before > 1000) & (after <= 1000)).sum()), regressed=int(((before <= 1000) & (after > 1000)).sum()),
                  oracle_recoverable=int(((before > 1000) & (distance[:, 1:].min(axis=1) <= 1000) & ~data["paused"]).sum()),
                  paired_95=paired_intervals(exported)["paired_improvement"],
                  by_city={city: dict(before=error_summary(before[data["city"] == city]), after=error_summary(after[data["city"] == city]))
                           for city in sorted(set(data["city"]))})
    exported = [{("baseline_error_m" if key == "dense_error_m" else key): v for key, v in row.items()} for row in exported]
    write_rows(REPORT / "predictions.csv", list(exported[0]), exported)
    write_json("test", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare-train", "prepare-val", "prepare-test", "fit", "test"))
    stage = parser.parse_args().stage
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        if stage.startswith("prepare-"):
            create(stage.removeprefix("prepare-"))
        else:
            {"fit": fit, "test": test}[stage]()
