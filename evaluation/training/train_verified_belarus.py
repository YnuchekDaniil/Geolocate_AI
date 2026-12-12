import argparse
import json
from itertools import product

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from evaluation.belarus import error_summary
from evaluation.belarus_features import load_split_features
from evaluation.benchmark_fresh_belarus import REPORT as FRESH, asset_digests, load_sample, paired_intervals
from evaluation.city_coverage import read_rows, write_rows
from evaluation.finetune_belarus import coordinates_in_meters
from evaluation.mine_geometric_pairs import BASE, DENSE, PAIRS, REPORT, WORK, confirmed, index_and_teacher
from evaluation.train_belarus import coords, distances
from evaluation.train_belarus_reranker import records
from evaluation.train_spatial_belarus import quality
from models.belarus_reranker import file_digest
from models.dense_belarus import distance_matrix_m, nearby_candidates, refine_location
from models.finetuned_retrieval import load_state
from models.learned_belarus import GeoDescriptor, encode_index
from models.verified_belarus import PairDescriptor, adapted_scores, descriptors, pair_loss

SEED = 70473
CANDIDATE = WORK / "verified_candidate.pt"
CHANNELS = WORK / "verified_channels.pt"


def match_graph(index):
    with np.load(PAIRS, allow_pickle=False) as cache:
        if cache["dense_sha256"].item() != file_digest(DENSE):
            raise ValueError("Mined pair rows belong to another gallery")
        evidence = cache["evidence"]
        reliable = confirmed(evidence)
        pairs = cache["pairs"][reliable]
    support = np.zeros((len(index["image_ids"]), len(index["image_ids"])), dtype=np.uint8)
    confidence = np.minimum(60, np.rint(evidence[reliable, 0])).astype(np.uint8)
    support[pairs[:, 0], pairs[:, 1]] = confidence
    support[pairs[:, 1], pairs[:, 0]] = confidence
    return support, pairs


def hard_negatives(index, teacher, coordinates, anchors):
    output = []
    xy = coordinates
    for start in range(0, len(anchors), 144):
        selected = anchors[start:start + 144]
        score = 0.55 * (teacher[selected] @ teacher.T) + 0.45 * (index["embeddings"][selected] @ index["embeddings"].T)
        squared = np.square(xy[selected, None, :] - xy[None, :, :]).sum(axis=2)
        eligible = ((squared >= 430**2) & (index["sequence_ids"][selected, None] != index["sequence_ids"]) &
                    (index["cities"][selected, None] == index["cities"]))
        score = np.where(eligible, score, -np.inf)
        output.extend(np.argpartition(score, -24, axis=1)[:, -24:])
    return np.asarray(output)


def base_inputs(index, queries, gallery):
    with np.load(BASE, allow_pickle=False) as data:
        model = load_state(GeoDescriptor(), data)
        config = json.loads(str(data["configuration"].item()))
    vector, _ = encode_index(model, queries)
    raw = 0.65 * (queries["embeddings"] @ index["embeddings"].T) + 0.35 * (queries["means"] @ index["means"].T)
    return vector, raw, vector @ gallery.T, config


def cached_queries(split, ids):
    by_id = {row["image_id"]: query for row, query in records(split)}
    if set(ids) != by_id.keys():
        raise ValueError("Evaluation cache and query IDs differ")
    return [by_id[i] for i in ids]


def located(index, point, query, scores, config):
    if query.geometry_verified:
        return point, query.old_ranked
    ranked = nearby_candidates(index, scores, index["cities"] == query.city)
    candidates = coords(index)[ranked]
    new_point = refine_location(candidates, scores[ranked], distance_matrix_m(candidates), (0, 0), config)
    if distances(point[None], new_point[None])[0] > config["max_move"]:
        return point, query.old_ranked
    return new_point, ranked


def validation(index, queries, cached, vector, raw, old, teacher, model, original):
    next_score = descriptors(model, vector) @ descriptors(model, teacher).T
    actual = coords(queries)
    cities = queries["cities"]
    best = None
    for weight, limit in product((0.12, 0.26, original["metric_weight"]), (1600, 3800, 1e6)):
        config = dict(original, adapter_weight=weight, max_move=limit)
        scores = adapted_scores(raw, old, next_score, weight, original["metric_weight"])
        points = [located(index, query.old_point, query, row, config)[0] for query, row in zip(cached, scores, strict=True)]
        error = distances(actual, points)
        score = quality(error, cities)
        if best is None or score > best[0]:
            best = score, config, error
    return best


def channel_features(index, teacher, anchors, candidates):
    vlad = index["embeddings"].reshape(-1, 32, 384)
    features = []
    for offset in range(0, len(anchors), 24):
        a = anchors[offset:offset + 24]
        b = candidates[offset:offset + 24]
        bins = np.einsum("ncd,nkcd->nkc", vlad[a], vlad[b]) * 32
        mean = np.einsum("nd,nkd->nk", index["means"][a], index["means"][b])
        metric = np.einsum("nd,nkd->nk", teacher[a], teacher[b])
        features.append(np.concatenate((bins, mean[..., None], metric[..., None]), axis=2))
    return np.concatenate(features)


def channel_scores(weights, queries, index, previous):
    per_channel = np.repeat(weights[:32] * 32, 384)
    return ((queries["embeddings"] * per_channel) @ index["embeddings"].T
            + weights[32] * (queries["means"] @ index["means"].T) + weights[33] * previous)


def fit_channels():
    index, teacher = index_and_teacher()
    _, pairs = match_graph(index)
    directed = np.concatenate((pairs, pairs[:, ::-1]))
    anchors = directed[:, 0]
    negatives = hard_negatives(index, teacher, coordinates_in_meters(index), anchors)
    values = torch.from_numpy(channel_features(index, teacher, anchors, np.column_stack((directed[:, 1], negatives))))
    source = index["cities"][anchors]
    _, codes, counts = np.unique(source, return_inverse=True, return_counts=True)
    balance = torch.from_numpy((1.0 / np.sqrt(counts[codes])).astype(np.float32))
    validation_rows = load_split_features("val")
    cached = cached_queries("val", validation_rows["image_ids"])
    _, raw, old, original = base_inputs(index, validation_rows, teacher)
    baseline_weight = original["metric_weight"]
    default = np.array([*(np.full(32, 0.65 * (1 - baseline_weight) / 32)),
                        0.35 * (1 - baseline_weight), baseline_weight], dtype=np.float32)
    baseline = (1 - baseline_weight) * raw + baseline_weight * old
    truth = coords(validation_rows)
    base_error = distances(truth, [row.old_point for row in cached])
    best, trials = -1.0, []
    prior = torch.from_numpy(default)
    for regularization in (0.025, 0.08, 0.24):
        logits = torch.nn.Parameter(prior.log())
        optimizer = torch.optim.Adam([logits], lr=0.08)
        for _ in range(180):
            optimizer.zero_grad(set_to_none=True)
            normalized = logits.log_softmax(dim=0)
            sim = (values @ normalized.exp()) / 0.06
            retrieval = -sim.log_softmax(dim=1)[:, 0]
            divergence = (prior * (prior.log() - normalized)).sum()
            loss = (retrieval * balance).sum() / balance.sum() + regularization * divergence
            loss.backward()
            optimizer.step()
        weights = logits.softmax(dim=0).detach().numpy()
        updated = channel_scores(weights, validation_rows, index, old)
        for mix, cap in product((0.25, 0.6, 1.0), (1900, 4500, 1e6)):
            config = dict(original, blend=mix, max_move=cap)
            score_matrix = (1 - mix) * baseline + mix * updated
            points = [located(index, q.old_point, q, score, config)[0]
                      for q, score in zip(cached, score_matrix, strict=True)]
            errors = distances(truth, points)
            score = quality(errors, validation_rows["cities"])
            trials.append(dict(regularization=regularization, blend=mix, max_move=cap, score=score))
            if score > best:
                best = score
                result = dict(config=config, before=error_summary(base_error), after=error_summary(errors),
                              baseline_score=quality(base_error, validation_rows["cities"]), score=best)
                torch.save(dict(weights=torch.from_numpy(weights), config=config, dense_sha256=file_digest(DENSE),
                                base_sha256=file_digest(BASE)), CHANNELS)
    result["trials"] = trials
    (REPORT / "channel_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "trials"}), flush=True)


def train():
    index, teacher = index_and_teacher()
    strengths, pairs = match_graph(index)
    anchors = np.flatnonzero(strengths.any(axis=1))
    if len(anchors) < 48:
        raise ValueError(f"Only {len(anchors)} verified anchor images")
    positives = [np.flatnonzero(strengths[i]) for i in anchors]
    xy = coordinates_in_meters(index)
    negatives = hard_negatives(index, teacher, xy, anchors)
    meter = torch.from_numpy(xy.astype(np.float32))
    groups = torch.from_numpy(np.unique(index["sequence_ids"], return_inverse=True)[1])
    features = torch.from_numpy(teacher)
    query = load_split_features("val")
    cached = cached_queries("val", query["image_ids"])
    vector, raw, old, configuration = base_inputs(index, query, teacher)
    baseline = distances(coords(query), [row.old_point for row in cached])
    baseline_score = quality(baseline, query["cities"])
    print(f"Verified pairs: {len(pairs)}, distinct anchors: {len(anchors)}; baseline validation: {baseline_score:.5f}", flush=True)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = PairDescriptor()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00075, weight_decay=0.012)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 16, eta_min=0.0001)
    best, history = -1, []
    for epoch in range(1, 17):
        model.train()
        ordered = rng.permutation(len(anchors))
        losses = []
        for start in range(0, len(ordered), 75):
            selected = ordered[start:start + 75]
            a = anchors[selected]
            p = [rng.choice(positives[n]) for n in selected]
            n = [rng.choice(negatives[i]) for i in selected]
            ids = np.concatenate((a, p, n))
            meters = torch.cdist(meter[a], meter[ids], compute_mode="donot_use_mm_for_euclid_dist")
            confidence = torch.from_numpy(strengths[np.ix_(a, ids)].astype(np.float32)).sqrt()
            positive = confidence > 0
            safe = (groups[a, None] != groups[ids]) & (meters >= 430)
            optimizer.zero_grad(set_to_none=True)
            vectors = model(features[ids])
            loss = pair_loss(vectors, features[ids], positive, positive | safe, confidence)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        schedule.step()
        if epoch in (2, 5, 10, 16):
            score, config, error = validation(index, query, cached, vector, raw, old, teacher, model, configuration)
            history.append(dict(epoch=epoch, loss=float(np.mean(losses)), score=score, results=error_summary(error)))
            print(f"epoch={epoch} loss={np.mean(losses):.4f} validation={score:.5f} hits1km={(error <= 1000).sum()}", flush=True)
            if score > best:
                best = score
                cfg = dict(config, training_epoch=epoch)
                tmp = CANDIDATE.with_suffix(".tmp")
                torch.save(dict(state=model.state_dict(), config=cfg, dense_sha256=file_digest(DENSE),
                                base_sha256=file_digest(BASE)), tmp)
                tmp.replace(CANDIDATE)
                result = dict(training_pairs=len(pairs), anchors=len(anchors), validation_queries=len(baseline),
                              baseline_score=baseline_score, score=score, before=error_summary(baseline),
                              after=error_summary(error), config=cfg)
    result["history"] = history
    (REPORT / "validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def test(channels=False):
    index, teacher = index_and_teacher()
    checkpoint = torch.load(CHANNELS if channels else CANDIDATE, map_location="cpu", weights_only=True)
    if checkpoint["dense_sha256"] != file_digest(DENSE) or checkpoint["base_sha256"] != file_digest(BASE):
        raise ValueError("Model hash mismatch")
    config = checkpoint["config"]
    labels = load_sample()
    ids = [row["image_id"] for row in labels]
    with np.load(FRESH / "query_features.npz", allow_pickle=False) as archive:
        if list(archive["image_ids"]) != ids or json.loads(archive["digests"].item()) != asset_digests():
            raise ValueError("Unexpected descriptor cache")
        queries = {key: archive[key] for key in ("embeddings", "means")}
    cached = cached_queries("test", ids)
    query, raw, old, _ = base_inputs(index, queries, teacher)
    if channels:
        baseline = (1 - config["metric_weight"]) * raw + config["metric_weight"] * old
        updated = channel_scores(checkpoint["weights"].numpy(), queries, index, old)
        score = (1 - config["blend"]) * baseline + config["blend"] * updated
    else:
        model = PairDescriptor()
        model.load_state_dict(checkpoint["state"])
        updated = descriptors(model, query) @ descriptors(model, teacher).T
        score = adapted_scores(raw, old, updated, config["adapter_weight"], config["metric_weight"])
    points = np.asarray([located(index, r.old_point, r, row, config)[0] for r, row in zip(cached, score, strict=True)])
    previous = {row["image_id"]: row for row in read_rows(FRESH / "predictions.csv")}
    baseline = np.asarray([[float(previous[i]["final_latitude"]), float(previous[i]["final_longitude"])] for i in ids])
    if distances(baseline, [row.old_point for row in cached]).max() > 2:
        raise ValueError("Cached baseline differs from published baseline")
    truth = np.asarray([[float(row["latitude"]), float(row["longitude"])] for row in labels])
    before, after = distances(truth, baseline), distances(truth, points)
    city = np.asarray([row["city"] for row in labels])
    rows = [dict(image_id=row["image_id"], city=row["city"], sequence_id=row["sequence_id"], spatial_block=row["spatial_block"],
                 latitude=truth[i, 0], longitude=truth[i, 1], baseline_latitude=baseline[i, 0], baseline_longitude=baseline[i, 1],
                 predicted_latitude=points[i, 0], predicted_longitude=points[i, 1], predicted_city=cached[i].city,
                 dense_error_m=before[i], final_error_m=after[i]) for i, row in enumerate(labels)]
    result = dict(images=len(ids), before=error_summary(before), after=error_summary(after),
                  rescued=int(((before > 1000) & (after <= 1000)).sum()),
                  regressed=int(((before <= 1000) & (after > 1000)).sum()),
                  paired_bootstrap_95=paired_intervals(rows), configuration=config,
                  by_city={key: dict(images=int((city == key).sum()), before=error_summary(before[city == key]),
                                      after=error_summary(after[city == key])) for key in np.unique(city)})
    exported = [{("baseline_error_m" if k == "dense_error_m" else k): v for k, v in row.items()} for row in rows]
    stem = "channel_" if channels else ""
    write_rows(REPORT / f"{stem}predictions.csv", list(exported[0]), exported)
    (REPORT / f"{stem}test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("fit", "test", "fit-channels", "test-channels"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        actions = {"fit": train, "test": test, "fit-channels": fit_channels, "test-channels": lambda: test(channels=True)}
        actions[args.stage]()
