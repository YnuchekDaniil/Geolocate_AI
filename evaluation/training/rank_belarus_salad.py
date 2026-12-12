import json
from itertools import product

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from evaluation.belarus import error_summary
from evaluation.benchmark_belarus_multiview import incumbent
from evaluation.benchmark_fresh_belarus import paired_intervals
from evaluation.benchmark_scene_consensus import sample_data
from evaluation.city_coverage import write_rows
from evaluation.encode_belarus_salad import encoded, model_signature
from evaluation.train_belarus import distances
from evaluation.train_belarus_pair_ranker import retrieval_assets, training_queries
from evaluation.train_belarus_reranker import utility
from evaluation.train_street_gaps import publish
from models.belarus_pair_ranker import PairRanker, ranking_loss, select
from models.belarus_salad import WORK as SALAD_WORK
from models.belarus_salad_similarity import scaled
from models.belarus_spatial_fusion import accepts, candidate_streams, make_stream, propose
from models.belarus_v2 import CITIES
from models.finetuned_retrieval import base_city_margin, estimate_dense, learned_city
from models.fused_belarus_geolocator import RELEASE as FUSION_RELEASE
from models.learned_belarus import encode_index
from utils import ROOT

WORK = SALAD_WORK / "ranker"
REPORT = ROOT / "output" / "belarus_salad_ranker"
SEED = 72411


def pairwise(a, b):
    scale = np.array([111195, 111195 * np.cos(np.radians(a[0, 0]))])
    return np.linalg.norm((a[:, None] - b[None]) * scale, axis=-1)


def plausible_locations(index, coords, scores, available, anchor, anchor_city, city_evidence):
    proposals, cities, kinds = [anchor[None]], [np.array([anchor_city])], [np.zeros(1)]
    streams = [make_stream(score, index, mask) for score, mask in zip(scores, available, strict=True)]
    for stream, (rows, _) in enumerate(streams, 1):
        halves = np.array_split(rows, 2)
        selected = np.concatenate([part[:4] for part in halves])
        proposals.append(coords[selected])
        cities.append(index["cities"][selected])
        kinds.append(np.full(len(selected), stream))
    for second, radius, blend in ((1, 1300, 0.5), (2, 350, 0.75), (2, 800, 0.75), (3, 550, 0.85)):
        values = scores[second][available[second]]
        args = candidate_streams(index, coords, anchor, anchor_city, scores[0], values, available[second])
        found = propose(*args, radius, blend, centroid_blend=blend)
        proposals.append(np.array([row[0] for row in found]))
        cities.append(np.array([row[1] for row in found]))
        kinds.append(np.full(len(found), 5 + second))
    points, cities, kinds = (np.concatenate(parts) for parts in (proposals, cities, kinds))
    same_city = cities[:, None] == CITIES
    columns = [np.log1p(pairwise(points, points[:1])[:, 0]), cities == anchor_city, same_city @ city_evidence]
    columns.extend(kinds == kind for kind in range(9))
    for scores_for_model, (rows, weights) in zip(scores, streams, strict=True):
        similarity = scores_for_model[rows]
        proximity = pairwise(points, coords[rows])
        weights = weights / weights.sum()
        top = np.array_split(np.arange(len(rows)), 2)
        maxima = np.array([similarity[part[0]] for part in top])
        local = np.concatenate([proximity[:, part[0], None] for part in top], axis=1)
        city_score = same_city @ maxima
        columns.extend((city_score, city_score - maxima.max(), np.log1p(np.sum(local * same_city, axis=1))))
        for radius in (110, 350, 700, 1400):
            close = proximity <= radius
            mass = close @ weights
            best = np.where(close, similarity, -1.0).max(axis=1)
            columns.extend((mass, mass - mass[0], best, close.sum(axis=1)))
    return points, cities, np.column_stack(columns).astype(np.float32)


def previous_point(index, points, config, fusion, dino, eigen, eigen_mask, city):
    anchor, _ = estimate_dense(index, dino, city, config)
    info = fusion["parameters"]
    point_args = candidate_streams(index, points, anchor, city, dino - info["hub_weight"] * fusion["dino_bias"],
                                  eigen - info["hub_weight"] * fusion["eigen_bias"][eigen_mask[fusion["rgb_mask"]]], eigen_mask)
    first, second = propose(*point_args, info["radius"], info["eigen_weight"])
    new, updated_city, weight, gain, eigen_gain, dino_gain = first
    if accepts(gain, eigen_gain, dino_gain, updated_city != city, weight - second[2], pairwise(anchor[None], new[None])[0, 0],
               fusion["chosen"]["config"]):
        return new, updated_city
    return anchor, city


def build():
    index, state, _, config, original, final, original_ref, original_logits, final_ref, final_logits, classifier = retrieval_assets()
    signature = model_signature()
    ids, capture = index["image_ids"], index["sequence_ids"]
    coords = np.column_stack((index["latitudes"], index["longitudes"]))
    embeddings, means = index["embeddings"], index["means"]
    with np.load(FUSION_RELEASE, allow_pickle=False) as source:
        if not np.array_equal(source["ids"], ids):
            raise ValueError("Fusion and SALAD galleries differ")
        rgb, rgb_mask = source["rgb"], source["rgb_mask"]
        fusion = json.loads(source["settings"].item())
        fusion.update({name: source[name] for name in ("dino_bias", "eigen_bias", "rgb_mask")})
    with np.load(SALAD_WORK / "adaptation.npz", allow_pickle=False) as source:
        if source["signature"].item() != signature or not np.array_equal(source["ids"], ids):
            raise ValueError("Adapter and model use separate galleries")
        weights = source["weights"]
    sal = encoded("gallery", ids, signature)
    sal /= np.linalg.norm(sal, axis=1, keepdims=True)
    adapted = scaled(sal, weights)
    rgb_order = {image: i for i, image in enumerate(ids[rgb_mask])}
    selection = np.flatnonzero(rgb_mask)[training_queries({key: index[key][rgb_mask]
                                                           for key in ("cities", "sequence_ids", "spatial_blocks")})]
    blend, metric = state["weight"], config["metric_weight"]
    fraction = blend / metric
    WORK.mkdir(exist_ok=True)
    from evaluation.benchmark_belarus_spatial_fusion import eigen_vectors
    from models.belarus_reranker import file_digest
    from models.eigenplaces_belarus import WEIGHTS

    eigen_signature = file_digest(WEIGHTS)
    for split in ("train", "val", "test"):
        if split == "train":
            cases = ids[selection]
            plan = dict(image_ids=cases, truth=coords[selection], city=index["cities"][selection], sequence_ids=capture[selection],
                        spatial_blocks=index["spatial_blocks"][selection], paused=np.zeros(len(cases), bool))
            query = {"embeddings": embeddings[selection], "means": means[selection]}
            f0, l0, f1, l1 = original_ref[selection], original_logits[selection], final_ref[selection], final_logits[selection]
            qsal = sal[selection]
            qrgb = rgb[[rgb_order[key] for key in cases]]
        else:
            cases, query = sample_data(split)
            plan = incumbent(split)
            if not np.array_equal(cases, plan["image_ids"]) or set(plan["sequence_ids"]) & set(capture):
                raise ValueError("Held-out queries overlap the gallery or differ from the published test")
            f0, l0 = encode_index(original, query)
            f1, l1 = encode_index(final, query)
            qsal = encoded(split, cases, signature)
            qrgb = eigen_vectors(split, cases, eigen_signature)
        qadapted = scaled(qsal, weights)
        qsal /= np.linalg.norm(qsal, axis=1, keepdims=True)
        margin = base_city_margin(query["embeddings"], query["means"], classifier)
        logits = (1 - fraction) * l0 + fraction * l1
        city_prediction = learned_city(margin, logits, config["city_weight"])
        margins = margin + config["city_weight"] * np.tanh((logits[:, 1] - logits[:, 0]) / 2)
        candidates, all_cities, features = [], [], []
        for start in range(0, len(cases), 48):
            batch = slice(start, start + 48)
            raw = 0.65 * (query["embeddings"][batch] @ embeddings.T) + 0.35 * (query["means"][batch] @ means.T)
            dino = (1 - metric) * raw + (metric - blend) * (f0[batch] @ original_ref.T) + blend * (f1[batch] @ final_ref.T)
            eigen = qrgb[batch] @ rgb.T
            salad = qsal[batch] @ sal.T
            learned = qadapted[batch] @ adapted.T
            for j in range(len(raw)):
                i = start + j
                mask = capture != capture[selection[i]] if split == "train" else np.ones(len(capture), bool)
                eigen_mask = mask & rgb_mask
                scores = [dino[j], np.full(len(capture), -1e6), salad[j], learned[j]]
                scores[1][rgb_mask] = eigen[j]
                for values in scores:
                    values[~mask] = -1e6
                if split == "train":
                    anchor, city = previous_point(index, coords, config, fusion, scores[0], scores[1][eigen_mask], eigen_mask, city_prediction[i])
                else:
                    anchor, city = plan["baseline"][i], plan["baseline_city"][i]
                points, cities, signals = plausible_locations(index, coords, scores, (mask, eigen_mask, mask, mask), anchor,
                                                               city, margins[i] * np.array([-1, 1]))
                candidates.append(points)
                all_cities.append(cities)
                features.append(signals)
            if start % 480 == 0:
                print(f"{split}: ranker candidates {min(start + 48, len(cases))}/{len(cases)}", flush=True)
        target = WORK / f"{split}.npz"
        temporary = target.with_suffix(".tmp.npz")
        fields = {key: plan[key] for key in ("image_ids", "truth", "city", "sequence_ids", "spatial_blocks", "paused")}
        np.savez_compressed(temporary, **fields, points=candidates, cities=all_cities, features=features, signature=signature)
        publish(temporary, target)


def load(split):
    with np.load(WORK / f"{split}.npz", allow_pickle=False) as source:
        return dict(source)


def candidate_errors(data):
    points = data["points"]
    truth = np.broadcast_to(data["truth"][:, None], points.shape)
    return distances(truth.reshape(-1, 2), points.reshape(-1, 2)).reshape(points.shape[:2])


def fit():
    train, val = load("train"), load("val")
    if set(train["sequence_ids"]) & set(val["sequence_ids"]) or train["signature"].item() != val["signature"].item():
        raise ValueError("Train and validation camera series or assets overlap")
    x = train["features"]
    mean, std = x.mean(axis=(0, 1)), x.std(axis=(0, 1)).clip(1e-5)
    xt, xv = (torch.from_numpy(((g["features"] - mean) / std).clip(-12, 12)) for g in (train, val))
    errors = candidate_errors(train).astype(np.float32)
    ey, uy = torch.from_numpy(errors), torch.from_numpy(utility(errors).astype(np.float32))
    truth = candidate_errors(val)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = PairRanker(xt.shape[-1], 72)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0016, weight_decay=0.02)
    best = None
    history = []
    for epoch in range(1, 41):
        model.train()
        for batch in np.array_split(rng.permutation(len(xt)), (len(xt) + 63) // 64):
            loss = ranking_loss(model(xt[batch]), uy[batch], ey[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch not in (2, 5, 10, 20, 30, 40):
            continue
        model.eval()
        with torch.inference_mode():
            scores = model(xv).numpy()
        best_epoch = 0
        for margin, city_cost in product((0.0, 0.4, 0.8, 1.4, 2.0, 3.0), (0.0, 0.8, 1.8, 4.5, 20.0)):
            chosen = select(scores, val["cities"], val["paused"], margin, city_cost)
            errors = truth[np.arange(len(chosen)), chosen]
            hits = int((errors <= 1000).sum())
            best_epoch = max(best_epoch, hits)
            key = hits, -np.median(errors), -np.count_nonzero(chosen)
            if best is None or key > best[0]:
                setting = dict(epoch=epoch, margin=margin, city_cost=city_cost, after=error_summary(errors))
                best = key, setting, {key: value.detach().clone() for key, value in model.state_dict().items()}
        history.append(dict(epoch=epoch, within_1km=best_epoch))
        print(f"SALAD ranker epoch {epoch}, validation {best_epoch}/{len(truth)} within 1 km", flush=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    target = WORK / "ranker.pt"
    temporary = target.with_suffix(".tmp")
    torch.save(dict(weights=best[2], configuration=best[1], mean=torch.from_numpy(mean), std=torch.from_numpy(std),
                    sequence_ids=sorted(set(train["sequence_ids"].tolist()) | set(val["sequence_ids"].tolist())),
                    signature=train["signature"].item()), temporary)
    publish(temporary, target)
    write_json("validation", dict(training_queries=len(train["truth"]), validation_queries=len(val["truth"]),
                                  before=error_summary(truth[:, 0]), chosen=best[1], history=history))


def write_json(name, value):
    (REPORT / f"{name}.json").write_text(json.dumps(value, indent=2), encoding="utf-8")
    print(json.dumps(value), flush=True)


def test():
    data = load("test")
    bundle = torch.load(WORK / "ranker.pt", weights_only=True, map_location="cpu")
    if set(bundle["sequence_ids"]) & set(data["sequence_ids"]) or data["signature"].item() != bundle["signature"]:
        raise ValueError("Evaluation camera series overlap or assets differ")
    model = PairRanker(data["features"].shape[-1], 72).eval()
    model.load_state_dict(bundle["weights"])
    with torch.inference_mode():
        features = ((torch.from_numpy(data["features"]) - bundle["mean"]) / bundle["std"]).clamp(-12, 12)
        scores = model(features).numpy()
    cfg = bundle["configuration"]
    chosen = select(scores, data["cities"], data["paused"], cfg["margin"], cfg["city_cost"])
    candidates = candidate_errors(data)
    rows = np.arange(len(chosen))
    before, after = candidates[:, 0], candidates[rows, chosen]
    predicted, cities = data["points"][rows, chosen], data["cities"][rows, chosen]
    exported = [dict(image_id=key, city=data["city"][i], sequence_id=data["sequence_ids"][i], spatial_block=data["spatial_blocks"][i],
                     latitude=data["truth"][i, 0], longitude=data["truth"][i, 1], predicted_city=cities[i],
                     predicted_latitude=predicted[i, 0], predicted_longitude=predicted[i, 1],
                     dense_error_m=before[i], final_error_m=after[i], changed=bool(chosen[i]))
                for i, key in enumerate(data["image_ids"])]
    stats = dict(images=len(rows), before=error_summary(before), after=error_summary(after), changed=int(np.count_nonzero(chosen)),
                 rescued=int(((before > 1000) & (after <= 1000)).sum()), regressed=int(((before <= 1000) & (after > 1000)).sum()),
                 paired_95=paired_intervals(exported)["paired_improvement"], configuration=cfg,
                 by_city={city: dict(before=error_summary(before[data["city"] == city]), after=error_summary(after[data["city"] == city]))
                          for city in CITIES})
    exported = [{("baseline_error_m" if key == "dense_error_m" else key): value for key, value in row.items()} for row in exported]
    write_rows(REPORT / "predictions.csv", list(exported[0]), exported)
    write_json("test", stats)


if __name__ == "__main__":
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        build()
        fit()
        test()
