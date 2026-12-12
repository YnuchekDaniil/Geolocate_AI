import argparse
import json
from itertools import product

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from evaluation.belarus import error_summary
from evaluation.benchmark_fresh_belarus import paired_intervals
from evaluation.benchmark_scene_consensus import sample_data
from evaluation.city_coverage import write_rows
from evaluation.patch_consensus_belarus import CHECKPOINT, WORK as BASELINE_WORK, saved
from evaluation.train_belarus import distances
from evaluation.train_belarus_pair_ranker import objective, retrieval_assets
from evaluation.train_street_gaps import GALLERY as STREET_GALLERY, incumbent, publish
from models.belarus_reranker import file_digest
from models.belarus_spatial_fusion import accepts, candidate_streams, propose
from models.eigenplaces_belarus import WEIGHTS, WORK as EIGEN
from models.finetuned_retrieval import RELEASE as APP_BASE
from models.learned_belarus import GeoDescriptor, encode_index
from models.repeat_drives import GALLERY as REPEAT_GALLERY
from utils import DATASET, ROOT

WORK = DATASET / "belarus_spatial_fusion_v1"
REPORT = ROOT / "output" / "belarus_spatial_fusion"
HUB_WEIGHTS = (0.0, 0.40)
RADII = (400, 800, 1300)
BLENDS = (0.25, 0.50, 0.75)


def eigen_vectors(split, ids, digest):
    with np.load(EIGEN / f"eigenplaces_{split}.npz", allow_pickle=False) as source:
        if source["weights"].item() != digest:
            raise ValueError("EigenPlaces caches use other weights")
        order = {key: i for i, key in enumerate(source["ids"])}
        return source["features"][[order[key] for key in ids]]


def hub_bias(scores, references, probes):
    scores[probes[:, None] == references] = -np.inf
    return np.partition(scores, -24, axis=0)[-24:].mean(axis=0)


def fusion_assets():
    index, state, validation_sig, config, original, epoch120, base_ref, _, final_ref, _, _ = retrieval_assets()
    digest = file_digest(WEIGHTS)
    with np.load(EIGEN / "eigenplaces_gallery.npz", allow_pickle=False) as source:
        eigen_ids = set(source["ids"])
    rgb_mask = np.fromiter((id_ in eigen_ids for id_ in index["image_ids"]), dtype=bool, count=len(index["image_ids"]))
    rgb = eigen_vectors("gallery", index["image_ids"][rgb_mask], digest)
    weight = config["metric_weight"]
    delta = state["weight"]
    embeddings, means = index["embeddings"], index["means"]

    def gallery_scores(vlad, mean, base, trained):
        return ((1 - weight) * (0.65 * (vlad @ embeddings.T) + 0.35 * (mean @ means.T))
                + (weight - delta) * (base @ base_ref.T) + delta * (trained @ final_ref.T))

    rng = np.random.default_rng(31611)
    probes = rng.choice(len(index["image_ids"]), size=768, replace=False)
    rgb_probes = rng.choice(len(rgb), size=768, replace=False)
    seq = index["sequence_ids"]
    dino_hubs = hub_bias(gallery_scores(embeddings[probes], means[probes], base_ref[probes], final_ref[probes]),
                        seq, seq[probes])
    rgb_seq = seq[rgb_mask]
    eigen_hubs = hub_bias(rgb[rgb_probes] @ rgb.T, rgb_seq, rgb_seq[rgb_probes])
    return index, validation_sig, original, epoch120, digest, rgb, rgb_mask, dino_hubs, eigen_hubs, gallery_scores


def build():
    index, validation_sig, original, epoch120, digest, rgb, rgb_mask, dino_hubs, eigen_hubs, gallery_scores = fusion_assets()
    indexes = {key: index[key] for key in ("image_ids", "cities", "sequence_ids")}
    maps = np.column_stack((index["latitudes"], index["longitudes"]))
    WORK.mkdir(parents=True, exist_ok=True)
    for split in ("val", "test"):
        ids, inputs = sample_data(split)
        plan = saved(split)
        if not np.array_equal(ids, plan["image_ids"]) or list(plan["signatures"]) != [validation_sig[k] for k in (0, 3, 2)]:
            raise ValueError("The epoch 120 comparison no longer matches the frozen plan")
        original_query, _ = encode_index(original, inputs)
        trained_query, _ = encode_index(epoch120, inputs)
        rgb_query = eigen_vectors(split, ids, digest)
        dino = gallery_scores(inputs["embeddings"], inputs["means"], original_query, trained_query)
        eigen = rgb_query @ rgb.T
        # Each city contributes its best proposal, ordered by combined support.
        shape = (len(HUB_WEIGHTS), len(RADII), len(BLENDS), len(ids), 2)
        locations, gains, support = np.zeros((*shape, 2)), np.zeros((*shape, 3)), np.zeros(shape)
        cities = np.empty(shape, dtype=plan["city"].dtype)
        for i, (base, city) in enumerate(zip(plan["baseline"], plan["baseline_city"], strict=True)):
            if plan["paused"][i]:
                continue
            for h, hub in enumerate(HUB_WEIGHTS):
                candidates = candidate_streams(indexes, maps, base, city, dino[i] - hub * dino_hubs,
                                               eigen[i] - hub * eigen_hubs, rgb_mask)
                for r, radius in enumerate(RADII):
                    for b, blend in enumerate(BLENDS):
                        for j, (point, predicted, mass, *improvement) in enumerate(
                                propose(*candidates, radius, blend)):
                            locations[h, r, b, i, j] = point
                            gains[h, r, b, i, j] = improvement
                            support[h, r, b, i, j] = mass
                            cities[h, r, b, i, j] = predicted
            if i % 100 == 0:
                print(f"{split}: spatial votes {i}/{len(ids)}", flush=True)
        temporary = WORK / f"{split}.tmp.npz"
        np.savez_compressed(temporary, locations=locations, gains=gains, support=support, cities=cities,
                            signature=file_digest(BASELINE_WORK / f"{split}.npz"))
        publish(temporary, WORK / f"{split}.npz")


def package():
    index, _, original, epoch120, digest, rgb, mask, dino_hubs, eigen_hubs, _ = fusion_assets()
    state, source = incumbent()
    settings = json.loads((REPORT / "validation.json").read_text(encoding="utf-8"))
    tested = json.loads((REPORT / "test.json").read_text(encoding="utf-8"))
    if tested["paired_95"][0] <= 0 or settings["asset"] != file_digest(WORK / "val.npz"):
        raise ValueError("Expected positive held-out improvement and validated assets")
    day40 = torch.load(source, map_location="cpu", weights_only=True)["model"]
    day120 = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["model"]
    settings["continuation"] = state
    original_ref, _ = encode_index(original, index)
    final_ref, _ = encode_index(epoch120, index)
    earlier = GeoDescriptor()
    earlier.load_state_dict(day40)
    earlier_ref, _ = encode_index(earlier, index)
    data = {f"{prefix}.{key}": value.numpy() for prefix, state_dict in (("epoch40", day40), ("epoch120", day120))
            for key, value in state_dict.items()}
    temporary = WORK / "candidate.tmp.npz"
    np.savez(temporary, settings=json.dumps(settings), ids=index["image_ids"], original_ref=original_ref,
             final_ref=final_ref, earlier_ref=earlier_ref, rgb=rgb, rgb_mask=mask, dino_bias=dino_hubs, eigen_bias=eigen_hubs,
             release_sigs=[file_digest(REPEAT_GALLERY), file_digest(STREET_GALLERY), digest, file_digest(APP_BASE)], **data)
    publish(temporary, WORK / "candidate.npz")


def inputs(split):
    plan = saved(split)
    with np.load(WORK / f"{split}.npz", allow_pickle=False) as archive:
        if archive["signature"].item() != file_digest(BASELINE_WORK / f"{split}.npz"):
            raise ValueError("Spatial votes use another set of baseline predictions")
        return plan, dict(archive)


def predict(plan, signals, config):
    key = tuple(config["blend_indexes"])
    proposal, city = (signals[field][key][:, 0] for field in ("locations", "cities"))
    gain, independent, main = signals["gains"][key][:, 0].T
    cross = city != plan["baseline_city"]
    mass_margin = signals["support"][key][:, 0] - signals["support"][key][:, 1]
    move = distances(plan["baseline"], proposal)
    accepted = ~plan["paused"] & accepts(gain, independent, main, cross, mass_margin, move, config)
    return np.where(accepted[:, None], proposal, plan["baseline"]), np.where(accepted, city, plan["baseline_city"]), accepted


def fit():
    plan, signals = inputs("val")
    best = None
    for key in product(range(len(HUB_WEIGHTS)), range(len(RADII)), range(len(BLENDS))):
        for gate, agreement, cross, cap in product((0.01, 0.04, 0.08), (-0.035, 0.0, 0.02), (0.035, 0.10, 1.0), (2200, 6500, 50000)):
            config = dict(blend_indexes=key, gain=gate, agreement=agreement, cross=cross, cap=cap)
            points, _, accepted = predict(plan, signals, config)
            if not accepted.any():
                continue
            error = distances(plan["truth"], points)
            score = (objective(error), -int(accepted.sum()))
            if best is None or score > best[0]:
                best = score, dict(config=config, changed=int(accepted.sum()), after=error_summary(error))
    if best is None:
        raise ValueError("No spatial proposal passed validation")
    REPORT.mkdir(parents=True, exist_ok=True)
    before = error_summary(distances(plan["truth"], plan["baseline"]))
    h, r, b = best[1]["config"]["blend_indexes"]
    result = dict(queries=len(plan["truth"]), before=before, chosen=best[1],
                  parameters=dict(hub_weight=HUB_WEIGHTS[h], radius=RADII[r], eigen_weight=BLENDS[b]),
                  asset=file_digest(WORK / "val.npz"))
    write_json("validation", result)


def write_json(name, result):
    (REPORT / f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


def test():
    validation = json.loads((REPORT / "validation.json").read_text(encoding="utf-8"))
    if validation["asset"] != file_digest(WORK / "val.npz"):
        raise ValueError("Validation scores changed after selection")
    plan, signals = inputs("test")
    points, cities, changed = predict(plan, signals, validation["chosen"]["config"])
    before, after = (distances(plan["truth"], p) for p in (plan["baseline"], points))
    rows = [dict(image_id=key, city=plan["city"][i], sequence_id=plan["sequence_ids"][i], spatial_block=plan["spatial_blocks"][i],
                 latitude=plan["truth"][i, 0], longitude=plan["truth"][i, 1], baseline_latitude=plan["baseline"][i, 0],
                 baseline_longitude=plan["baseline"][i, 1], predicted_latitude=points[i, 0], predicted_longitude=points[i, 1],
                 baseline_city=plan["baseline_city"][i], predicted_city=cities[i], changed=bool(changed[i]),
                 dense_error_m=before[i], final_error_m=after[i]) for i, key in enumerate(plan["image_ids"])]
    result = dict(images=len(rows), before=error_summary(before), after=error_summary(after), changed=int(changed.sum()),
                  rescued=int(((before > 1000) & (after <= 1000)).sum()), regressed=int(((before <= 1000) & (after > 1000)).sum()),
                  paired_95=paired_intervals(rows)["paired_improvement"], parameters=validation["parameters"],
                  city_correct_before=int((plan["city"] == plan["baseline_city"]).sum()), city_correct_after=int((plan["city"] == cities).sum()),
                  by_city={city: dict(before=error_summary(before[plan["city"] == city]), after=error_summary(after[plan["city"] == city]))
                           for city in np.unique(plan["city"])})
    exported = [{("baseline_error_m" if k == "dense_error_m" else k): v for k, v in row.items()} for row in rows]
    write_rows(REPORT / "predictions.csv", list(exported[0]), exported)
    write_json("test", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("build", "fit", "test", "package"), nargs="+")
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        for stage in cli.parse_args().stage:
            {"build": build, "fit": fit, "test": test, "package": package}[stage]()
