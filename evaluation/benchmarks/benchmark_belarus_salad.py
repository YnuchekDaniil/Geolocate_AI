import argparse
import json
from itertools import product

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from evaluation.adapt_belarus_salad import train_weights
from evaluation.belarus import error_summary
from evaluation.benchmark_belarus_multiview import (
    REPORT as CROP_REPORT, incumbent, inference as crop_inference, load as crop_inputs,
)
from evaluation.benchmark_belarus_spatial_fusion import hub_bias
from evaluation.benchmark_fresh_belarus import paired_intervals
from evaluation.benchmark_scene_consensus import sample_data
from evaluation.city_coverage import write_rows
from evaluation.encode_belarus_salad import encoded, model_signature
from evaluation.train_belarus import distances
from evaluation.train_belarus_pair_ranker import retrieval_assets
from evaluation.train_street_gaps import publish
from models.belarus_reranker import file_digest
from models.belarus_salad import WORK
from models.belarus_salad_similarity import scaled
from models.belarus_spatial_fusion import accepts, candidate_streams, make_stream, spatial_votes, strongest_modes
from models.learned_belarus import encode_index
from utils import ROOT

REPORT = ROOT / "output" / "belarus_salad"
BLENDS = (0.5, 0.75, 1.0)
RADII = (350, 700, 1100, 1650)
HUBS = (0.0, 0.4)
VARIANTS = ("published", "belarus_adapted")


def build():
    WORK.mkdir(parents=True, exist_ok=True)
    index, state, _, config, original, final, base_refs, _, final_refs, _, _ = retrieval_assets()
    coordinates = np.column_stack((index["latitudes"], index["longitudes"]))
    signature = model_signature()
    salad = encoded("gallery", index["image_ids"], signature)
    salad /= np.linalg.norm(salad, axis=1, keepdims=True)
    sequences = index["sequence_ids"]
    mask = np.ones(len(coordinates), dtype=bool)
    probes = np.random.default_rng(906512).choice(len(salad), size=768, replace=False)
    channel_weights, adaptation = train_weights(index, salad)
    adapted_salad = scaled(salad, channel_weights)
    hubs = [hub_bias(vectors[probes] @ vectors.T, sequences, sequences[probes]) for vectors in (salad, adapted_salad)]
    tmp = WORK / "adaptation.tmp.npz"
    np.savez(tmp, weights=channel_weights, hubs=hubs, ids=index["image_ids"], signature=signature,
             training=json.dumps(adaptation))
    publish(tmp, WORK / "adaptation.npz")
    for split in ("val", "test"):
        plan = incumbent(split)
        ids, query = sample_data(split)
        if not np.array_equal(plan["image_ids"], ids):
            raise ValueError(f"Unexpected group of {split} queries")
        q = encoded(split, ids, signature)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        salad_similarity = (q @ salad.T, scaled(q, channel_weights) @ adapted_salad.T)
        base, _ = encode_index(original, query)
        trained, _ = encode_index(final, query)
        raw = 0.65 * (query["embeddings"] @ index["embeddings"].T) + 0.35 * (query["means"] @ index["means"].T)
        weight, blend = config["metric_weight"], state["weight"]
        dino_similarity = (1 - weight) * raw + (weight - blend) * (base @ base_refs.T) + blend * (trained @ final_refs.T)
        shape = (len(VARIANTS), len(HUBS), len(RADII), len(BLENDS), len(ids), 2)
        coordinates_out, gains, support = np.zeros((*shape, 2)), np.zeros((*shape, 3)), np.zeros(shape)
        cities = np.full(shape, "", dtype=plan["city"].dtype)
        closest = np.full((len(VARIANTS), len(ids), 3), np.inf)
        nearest_reference = np.zeros(len(ids))
        shortlist = np.zeros((len(VARIANTS), len(ids), 16), dtype=np.int32)
        for i in range(len(ids)):
            # Keep retrieval recall separate from the point estimate and its acceptance rules.
            nearest_reference[i] = distances(np.broadcast_to(plan["truth"][i], coordinates.shape), coordinates).min()
            for version, (similarity, bias) in enumerate(zip(salad_similarity, hubs, strict=True)):
                picks, _ = make_stream(similarity[i], index, mask)
                ordered = picks[np.argsort(-similarity[i, picks])]
                shortlist[version, i] = ordered[:shortlist.shape[-1]]
                meters = distances(np.broadcast_to(plan["truth"][i], (len(ordered), 2)), coordinates[ordered])
                closest[version, i] = [meters[:k].min() for k in (1, 5, 20)]
                if plan["paused"][i]:
                    continue
                for h, hub in enumerate(HUBS):
                    spots, candidate_cities, series, streams = candidate_streams(
                        index, coordinates, plan["baseline"][i], plan["baseline_city"][i], dino_similarity[i], similarity[i] - hub * bias, mask,
                    )
                    for r, radius in enumerate(RADII):
                        _, dino, salad_support, kernel = spatial_votes(spots, series, streams, radius, 0.0)
                        for b, blend in enumerate(BLENDS):
                            combined = (1 - blend) * dino + blend * salad_support
                            modes = strongest_modes(spots, candidate_cities, streams, combined, dino, salad_support, kernel, blend)
                            for j, (point, city, amount, *deltas) in enumerate(modes):
                                key = (version, h, r, b, i, j)
                                coordinates_out[key], gains[key], support[key], cities[key] = point, deltas, amount, city
            if i % 100 == 0:
                print(f"{split}: SALAD proposals {i}/{len(ids)}", flush=True)
        path = WORK / f"published_{split}.npz"
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, ids=ids, coordinates=coordinates_out, gains=gains, support=support, cities=cities,
                            closest=closest, nearest_reference=nearest_reference, shortlist=shortlist,
                            signature=signature, baseline=plan["baseline"])
        publish(temporary, path)


def load(split):
    plan = incumbent(split)
    with np.load(WORK / f"published_{split}.npz", allow_pickle=False) as source:
        if not np.array_equal(plan["image_ids"], source["ids"]) or not np.array_equal(plan["baseline"], source["baseline"]):
            raise ValueError("Control or baseline predictions have changed")
        evidence = dict(source)
    crop_settings = json.loads((CROP_REPORT / "validation.json").read_text(encoding="utf-8"))["chosen"]["settings"]
    crop_plan, crop_evidence = crop_inputs(split)
    if not np.array_equal(crop_plan["image_ids"], plan["image_ids"]):
        raise ValueError("Full-photo and crop evidence use different queries")
    evidence["crop_points"], evidence["crop_cities"], evidence["crop_selected"] = crop_inference(crop_plan, crop_evidence, crop_settings)
    return plan, evidence


def locate(plan, evidence, config):
    key = tuple(config["candidate"])
    positions = evidence["coordinates"][key][:, 0]
    cities = evidence["cities"][key][:, 0]
    gain, salad_gain, dino_gain = evidence["gains"][key][:, 0].T
    support = evidence["support"][key]
    accepted = ~plan["paused"] & accepts(gain, salad_gain, dino_gain, cities != plan["baseline_city"],
                                         support[:, 0] - support[:, 1], distances(plan["baseline"], positions), config)
    points = np.where(accepted[:, None], positions, plan["baseline"])
    predicted = np.where(accepted, cities, plan["baseline_city"])
    if config.get("crop_fallback"):
        use_crop = ~accepted & evidence["crop_selected"]
        points = np.where(use_crop[:, None], evidence["crop_points"], points)
        predicted = np.where(use_crop, evidence["crop_cities"], predicted)
        accepted |= use_crop
    return points, predicted, accepted


def write_json(name, result):
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


def fit():
    plan, evidence = load("val")
    before = distances(plan["truth"], plan["baseline"])
    best = None
    gates = ((-1.0, -1.0, -1.0, 1e6), *product((0.0, 0.025, 0.07, 0.13), (-0.30, -0.04, 0),
                                              (0.01, 0.07, 0.15, 1.0), (2800, 11000, 1e6)))
    for candidate in product(range(len(VARIANTS)), range(len(HUBS)), range(len(RADII)), range(len(BLENDS))):
        for (gain, both, cross, cap), crops in product(gates, (False, True)):
            params = dict(candidate=candidate, gain=gain, agreement=both, cross=cross, cap=cap, crop_fallback=crops)
            positions, _, chosen = locate(plan, evidence, params)
            if not chosen.any():
                continue
            error = distances(plan["truth"], positions)
            score = (int((error <= 1000).sum()), -np.median(error), int((error <= 500).sum()), not crops)
            if best is None or score > best[0]:
                best = score, dict(configuration=params, changed=int(chosen.sum()), after=error_summary(error))
    if best is None:
        raise ValueError("No SALAD candidate selected")
    write_json("validation", dict(images=len(before), before=error_summary(before), chosen=best[1],
                                  evidence_sha256=file_digest(WORK / "published_val.npz"),
                                  crops_sha256=file_digest(CROP_REPORT / "validation.json")))


def test():
    validation = json.loads((REPORT / "validation.json").read_text(encoding="utf-8"))
    if (validation["evidence_sha256"] != file_digest(WORK / "published_val.npz") or
            validation["crops_sha256"] != file_digest(CROP_REPORT / "validation.json")):
        raise ValueError("The validation evidence differs from the one used for calibration")
    plan, evidence = load("test")
    params = validation["chosen"]["configuration"]
    points, cities, accepted = locate(plan, evidence, params)
    plain = distances(plan["truth"], points)
    verified = np.zeros(len(points), dtype=bool)
    geometry = None
    geometry_path = REPORT / "geometry_validation.json"
    if geometry_path.is_file():
        from evaluation.verify_belarus_salad import apply_geometry, geometry_inputs

        calibrated = json.loads(geometry_path.read_text(encoding="utf-8"))
        if calibrated["config"] != file_digest(REPORT / "validation.json") or calibrated["signature"] != file_digest(WORK / "verified_val.npz"):
            raise ValueError("SALAD geometry parameters changed after calibration")
        geometry = calibrated["selected"]
        if geometry is not None:
            data = geometry_inputs("test", params["candidate"][0])
            points, cities, verified = apply_geometry(retrieval_assets()[0], plan, points, cities, data, geometry)
            accepted |= verified
    before, after = (distances(plan["truth"], positions) for positions in (plan["baseline"], points))
    version, h, r, b = params["candidate"]
    # Diagnostic upper bound, computed only after settings have been frozen.
    proposals = np.moveaxis(evidence["coordinates"], -3, 0).reshape(len(points), -1, 2)
    truth = np.broadcast_to(plan["truth"][:, None, :], proposals.shape)
    oracle = distances(truth.reshape(-1, 2), proposals.reshape(-1, 2)).reshape(proposals.shape[:2]).min(axis=1)
    oracle = np.where(plan["paused"], before, np.minimum(oracle, before))
    rows = [dict(image_id=id_, city=plan["city"][i], spatial_block=plan["spatial_blocks"][i], sequence_id=plan["sequence_ids"][i],
                 latitude=plan["truth"][i, 0], longitude=plan["truth"][i, 1], baseline_latitude=plan["baseline"][i, 0],
                 baseline_longitude=plan["baseline"][i, 1], baseline_city=plan["baseline_city"][i],
                 predicted_latitude=points[i, 0], predicted_longitude=points[i, 1], predicted_city=cities[i],
                 dense_error_m=before[i], final_error_m=after[i], changed=bool(accepted[i]), geometric_match=bool(verified[i]),
                 nearest_catalog_m=evidence["nearest_reference"][i],
                 nearest_salad_top20_m=evidence["closest"][version, i, 2]) for i, id_ in enumerate(plan["image_ids"])]
    exported = [{("baseline_error_m" if key == "dense_error_m" else key): v for key, v in row.items()} for row in rows]
    write_rows(REPORT / "predictions.csv", list(exported[0]), exported)
    write_json("test", dict(images=len(rows), before=error_summary(before), after=error_summary(after),
                            changed=int(accepted.sum()), rescued=int(((before > 1000) & (after <= 1000)).sum()),
                            regressed=int(((before <= 1000) & (after > 1000)).sum()),
                            paired_95=paired_intervals(rows)["paired_improvement"], before_geometry=error_summary(plain),
                            geometry=geometry, geometrically_verified=int(verified.sum()),
                            configuration=dict(params, descriptor=VARIANTS[version], hub=HUBS[h], radius=RADII[r], salad_weight=BLENDS[b]),
                            oracle_within_1km=int((oracle <= 1000).sum()),
                            remaining_misses=dict(no_catalog_photo=int(((after > 1000) & (evidence["nearest_reference"] > 1000)).sum()),
                                                  catalog_photo_missing_from_salad_top20=int(((after > 1000) & (evidence["nearest_reference"] <= 1000) &
                                                                                            (evidence["closest"][version, :, 2] > 1000)).sum()),
                                                  nearby_reference_in_salad_top20=int(((after > 1000) & (evidence["closest"][version, :, 2] <= 1000)).sum())),
                            recall_1km={name: {str(k): int((evidence["closest"][j, :, i] <= 1000).sum()) for i, k in enumerate((1, 5, 20))}
                                        for j, name in enumerate(VARIANTS)},
                            by_city={city: dict(before=error_summary(before[plan["city"] == city]), after=error_summary(after[plan["city"] == city]))
                                     for city in np.unique(plan["city"])}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("build", "fit", "geometry", "test"), nargs="+")
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        for stage in cli.parse_args().stage:
            if stage == "geometry":
                from evaluation.verify_belarus_salad import fit_geometry, verify_candidates

                verify_candidates()
                fit_geometry()
            else:
                {"build": build, "fit": fit, "test": test}[stage]()
