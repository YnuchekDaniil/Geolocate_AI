import argparse
import json
import time

import cv2
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from evaluation.benchmark_continuation import SELECTED
from evaluation.build_repeat_drives import NEW_PAIRS as REPEAT_PAIRS, combined_metadata, downloaded, encode, geometry
from evaluation.continue_belarus import checkpoint
from evaluation.finetune_belarus import coordinates_in_meters
from evaluation.mine_geometric_pairs import PAIRS, confirmed
from evaluation.street_gaps import LOG, PLAN, REPORT, WORK
from evaluation.train_repeat_drives import combined_gallery
from evaluation.train_verified_belarus import hard_negatives
from models.belarus_reranker import file_digest
from models.belarus_v2 import CITIES, INDEX_FIELDS
from models.learned_belarus import GeoDescriptor, encode_index
from models.verified_belarus import pair_loss

FEATURES = WORK / "features"
GALLERY = WORK / "gallery.npz"
MATCHED = WORK / "verified.npz"
STEPS = (4, 8)
LONG_WORK = WORK / "long_training"
LONG_REPORT = REPORT.with_name("belarus_long_training")
LONG_STEPS = (4, 8, 10, 20, 30, 40, 50, 60, 70, 80)


def publish(temporary, target):
    for attempt in range(12):
        try:
            temporary.replace(target)
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(0.25)
        else:
            return


def incumbent():
    selection = json.loads(SELECTED.read_text(encoding="utf-8"))["selection"]
    if selection["arm"] != "expanded" or not selection["trained"]:
        raise ValueError("This run requires the baseline with repeat-drive training")
    return selection, checkpoint(selection["arm"], selection["epoch"])


def build():
    old, _, _ = combined_gallery()
    rows = downloaded(PLAN)
    if not rows:
        raise ValueError("No street-gap images were downloaded")
    metadata = combined_metadata(old, rows)
    added = {key: array[len(old["image_ids"]):] for key, array in metadata.items()}
    vlads, means = [], []
    for image_id in added["image_ids"]:
        with np.load(FEATURES / f"{image_id}.npz", allow_pickle=False) as data:
            vlads.append(data["vlad"])
            means.append(data["mean"])
    temporary = GALLERY.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **added, embeddings=np.stack(vlads), means=np.stack(means),
                        previous_ids=old["image_ids"])
    temporary.replace(GALLERY)
    print(f"New gallery: {len(rows)} street-gap photos", flush=True)


def gallery():
    previous, teacher, original = combined_gallery()
    with np.load(GALLERY, allow_pickle=False) as pack:
        if not np.array_equal(pack["previous_ids"], previous["image_ids"]):
            raise ValueError("New gallery refers to another baseline")
        index = {key: np.concatenate((previous[key], pack[key])) for key in INDEX_FIELDS}
    if len(np.unique(index["image_ids"])) != len(index["image_ids"]):
        raise ValueError("Duplicate gallery images")
    return index, teacher, original, len(previous["image_ids"])


def graph(index, first_new):
    with np.load(PAIRS, allow_pickle=False) as data:
        mask = confirmed(data["evidence"])
        initial, initial_conf = data["pairs"][mask], data["evidence"][mask, 0]
    with np.load(REPEAT_PAIRS, allow_pickle=False) as data:
        if not np.array_equal(data["ids"], index["image_ids"][:first_new]):
            raise ValueError("Repeat-drive pair order differs")
        repeat, repeat_conf = data["edges"], data["strength"]
    with np.load(MATCHED, allow_pickle=False) as data:
        if not np.array_equal(data["ids"], index["image_ids"]):
            raise ValueError("New pair order differs")
        new, new_conf = data["edges"], data["strength"]
    edges = np.concatenate((initial, repeat, new))
    confidence = np.rint(np.minimum(60, np.concatenate((initial_conf, repeat_conf, new_conf)))).astype(np.uint8)
    if np.any(index["sequence_ids"][edges[:, 0]] == index["sequence_ids"][edges[:, 1]]):
        raise ValueError("Duplicate series in a verified pair")
    size = len(index["image_ids"])
    matrix = np.zeros((size, size), dtype=np.uint8)
    matrix[edges[:, 0], edges[:, 1]] = matrix[edges[:, 1], edges[:, 0]] = confidence
    return matrix, new, [len(initial), len(repeat), len(new)]


def fit(long=False, resume=0):
    index, _, _, first_new = gallery()
    support, new, counts = graph(index, first_new)
    xy = coordinates_in_meters(index)
    anchors = np.flatnonzero(support.any(axis=1))
    positives = [np.flatnonzero(support[i]) for i in anchors]
    selection, start = incumbent()
    model = GeoDescriptor()
    model.load_state_dict(torch.load(start, weights_only=True, map_location="cpu")["model"])
    teacher, _ = encode_index(model, index)
    negatives = hard_negatives(index, teacher, xy, anchors)
    new_anchor = np.isin(anchors, new.ravel())
    labels = (index["cities"] == CITIES[1]).astype(np.int64)
    balance = 1.0 / np.sqrt(np.bincount(labels[anchors])[labels[anchors]])
    balance *= np.where(new_anchor, 2.5, 1.0)
    balance /= balance.sum()
    vlad, mean, meters, sequences, city, old = (torch.from_numpy(x) for x in (
        index["embeddings"], index["means"], xy.astype(np.float32),
        np.unique(index["sequence_ids"], return_inverse=True)[1], labels, teacher
    ))
    print(f"Epoch {selection['epoch']} warm start: {counts} verified pairs, {len(anchors)} anchors", flush=True)
    torch.manual_seed(91201)
    rng = np.random.default_rng(91201)
    optim = torch.optim.AdamW(model.parameters(), lr=0.00007, weight_decay=0.015)
    steps = LONG_STEPS if long else STEPS
    output = LONG_WORK if long else WORK
    report = LONG_REPORT if long else REPORT
    output.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, steps[-1], eta_min=0.00002)
    gallery_hash, baseline_hash = file_digest(GALLERY), file_digest(start)
    history = []
    if resume:
        active = torch.load(output / f"additional_{resume:02}.pt", map_location="cpu", weights_only=True)
        if (active["gallery"], active["source"], active["offset"]) != (gallery_hash, baseline_hash, resume):
            raise ValueError("Continuation checkpoint does not match the gallery or original weights")
        model.load_state_dict(active["model"])
        optim.load_state_dict(active["optimizer"])
        scheduler.load_state_dict(active["scheduler"])
        rng.bit_generator.state = json.loads(active["rng"])
        torch.set_rng_state(active["torch_rng"])
        history = active["history"]
    for offset in range(resume + 1, steps[-1] + 1):
        model.train()
        losses = []
        for _ in range(48):
            chosen = rng.choice(len(anchors), size=72, replace=True, p=balance)
            a = anchors[chosen]
            ids = np.concatenate((a, [rng.choice(positives[i]) for i in chosen], [rng.choice(negatives[i]) for i in chosen]))
            confidence = torch.from_numpy(support[np.ix_(a, ids)].astype(np.float32)).sqrt()
            positive = confidence > 0
            distance = torch.cdist(meters[a], meters[ids], compute_mode="donot_use_mm_for_euclid_dist")
            usable = positive | ((distance >= 430) & (sequences[a, None] != sequences[ids]))
            embeddings, logits, _ = model(vlad[ids], mean[ids])
            loss = pair_loss(embeddings, old[ids], positive, usable, confidence) + 0.12 * F.cross_entropy(logits, city[ids])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        history.append(dict(offset=offset, loss=float(np.mean(losses))))
        print(f"Epoch {selection['epoch'] + offset}: loss={history[-1]['loss']:.4f}", flush=True)
        if offset in steps:
            target = output / f"additional_{offset:02}.pt"
            temporary = target.with_suffix(".tmp")
            state = dict(model=model.state_dict(), gallery=gallery_hash, source=baseline_hash)
            if long:
                state.update(offset=offset, optimizer=optim.state_dict(), scheduler=scheduler.state_dict(),
                             rng=json.dumps(rng.bit_generator.state), torch_rng=torch.get_rng_state(), history=history)
            torch.save(state, temporary)
            publish(temporary, target)
        history_path = report / "training.json"
        temporary_history = history_path.with_suffix(".tmp")
        temporary_history.write_text(json.dumps(dict(start_epoch=selection["epoch"], pairs=counts, anchors=len(anchors),
                                                     history=history), indent=2), encoding="utf-8")
        publish(temporary_history, history_path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("encode", "geometry", "gallery", "fit", "fit-long"))
    cli.add_argument("--resume", type=int, choices=LONG_STEPS[:-1], default=0)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    with threadpool_limits(limits=1 if args.stage == "geometry" else 4):
        if args.stage == "encode":
            encode(True, "GPU", plan=PLAN, log=LOG, features=FEATURES)
        elif args.stage == "geometry":
            geometry(index=combined_gallery()[0], plan=PLAN, work=WORK, report=REPORT, output=MATCHED)
        elif args.stage == "gallery":
            build()
        else:
            if args.resume and args.stage != "fit-long":
                cli.error("--resume is available with fit-long")
            fit(args.stage == "fit-long", args.resume)
