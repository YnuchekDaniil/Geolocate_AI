import argparse
import json

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from evaluation.build_repeat_drives import FEATURES, NEW_PAIRS, combined_metadata, downloaded
from evaluation.finetune_belarus import coordinates_in_meters
from evaluation.mine_geometric_pairs import BASE, DENSE, PAIRS, confirmed, index_and_teacher
from evaluation.repeat_drives import REPORT, WORK
from evaluation.train_verified_belarus import hard_negatives
from models.belarus_reranker import file_digest
from models.belarus_v2 import INDEX_FIELDS
from models.finetuned_retrieval import load_state
from models.learned_belarus import GeoDescriptor, encode_index
from models.repeat_drives import GALLERY
from models.verified_belarus import PairDescriptor, pair_loss

EPOCHS = (3, 7, 12)


def build_gallery():
    old, _ = index_and_teacher()
    rows = downloaded()
    if not rows:
        raise ValueError("No repeat-drive photos")
    metadata = combined_metadata(old, rows)
    index = {key: value[len(old["image_ids"]):] for key, value in metadata.items()}
    vlads, means = [], []
    for image_id in index["image_ids"]:
        with np.load(FEATURES / f"{image_id}.npz", allow_pickle=False) as data:
            vlads.append(data["vlad"])
            means.append(data["mean"])
    index["embeddings"], index["means"] = np.stack(vlads), np.stack(means)
    with np.load(BASE, allow_pickle=False) as archive:
        encoder = load_state(GeoDescriptor(), archive)
        vectors, _ = encode_index(encoder, index)
    temporary = GALLERY.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **index, learned=vectors, dense_sha256=file_digest(DENSE), base_sha256=file_digest(BASE))
    temporary.replace(GALLERY)
    print(f"Repeat-drive gallery: {len(rows)} additional photos", flush=True)


def combined_gallery():
    old, teacher = index_and_teacher()
    with np.load(GALLERY, allow_pickle=False) as data:
        if data["dense_sha256"].item() != file_digest(DENSE) or data["base_sha256"].item() != file_digest(BASE):
            raise ValueError("Repeat-drive data belongs to an older release")
        index = {key: np.concatenate((old[key], data[key])) for key in INDEX_FIELDS}
        learned = np.concatenate((teacher, data["learned"]))
    if len(np.unique(index["image_ids"])) != len(index["image_ids"]):
        raise ValueError("Duplicate image in expanded gallery")
    return index, learned, len(teacher)


def training_graph(index):
    with np.load(PAIRS, allow_pickle=False) as data:
        if data["dense_sha256"].item() != file_digest(DENSE):
            raise ValueError("Original pairs belong to another gallery")
        eligible = confirmed(data["evidence"])
        old_edges, old_strength = data["pairs"][eligible], data["evidence"][eligible, 0]
    with np.load(NEW_PAIRS, allow_pickle=False) as data:
        if not np.array_equal(data["ids"], index["image_ids"]):
            raise ValueError("New pairs and expanded gallery differ")
        new_edges, new_strength = data["edges"], data["strength"]
    edges = np.concatenate((old_edges, new_edges))
    strength = np.rint(np.minimum(64, np.concatenate((old_strength, new_strength)))).astype(np.uint8)
    if np.any(index["sequence_ids"][edges[:, 0]] == index["sequence_ids"][edges[:, 1]]):
        raise ValueError("A pair has two frames from the same sequence")
    support = np.zeros((len(index["image_ids"]), len(index["image_ids"])), dtype=np.uint8)
    support[edges[:, 0], edges[:, 1]] = strength
    support[edges[:, 1], edges[:, 0]] = strength
    return support, len(old_edges), len(new_edges)


def fit():
    index, teacher, _ = combined_gallery()
    support, old_edges, new_edges = training_graph(index)
    anchors = np.flatnonzero(support.any(axis=1))
    positives = [np.flatnonzero(support[i]) for i in anchors]
    xy = coordinates_in_meters(index)
    negatives = hard_negatives(index, teacher, xy, anchors)
    teacher = torch.from_numpy(teacher)
    meters = torch.from_numpy(xy.astype(np.float32))
    sequences = torch.from_numpy(np.unique(index["sequence_ids"], return_inverse=True)[1])
    torch.manual_seed(162931)
    rng = np.random.default_rng(162931)
    model = PairDescriptor()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0006, weight_decay=0.015)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS[-1], eta_min=0.00010)
    _, codes, sizes = np.unique(index["cities"][anchors], return_inverse=True, return_counts=True)
    balance = sizes[codes] ** -0.35
    balance /= balance.sum()
    print(f"Training on {old_edges} old + {new_edges} new verified pairs; {len(anchors)} anchor photos", flush=True)
    history = []
    for epoch in range(1, EPOCHS[-1] + 1):
        model.train()
        order = rng.choice(len(anchors), size=len(anchors), replace=True, p=balance)
        total = []
        for start in range(0, len(order), 72):
            batch = order[start:start + 72]
            anchor = anchors[batch]
            pair = [rng.choice(positives[i]) for i in batch]
            negative = [rng.choice(negatives[i]) for i in batch]
            ids = np.concatenate((anchor, pair, negative))
            confidence = torch.from_numpy(support[np.ix_(anchor, ids)].astype(np.float32)).sqrt()
            positive = confidence > 0
            distance = torch.cdist(meters[anchor], meters[ids], compute_mode="donot_use_mm_for_euclid_dist")
            valid_negative = (distance >= 430) & (sequences[anchor, None] != sequences[ids])
            optimizer.zero_grad(set_to_none=True)
            vectors = model(teacher[ids])
            loss = pair_loss(vectors, teacher[ids], positive, positive | valid_negative, confidence)
            loss.backward()
            optimizer.step()
            total.append(float(loss.detach()))
        scheduler.step()
        history.append(dict(epoch=epoch, loss=float(np.mean(total))))
        if epoch in EPOCHS:
            file = WORK / f"epoch_{epoch:02}.pt"
            tmp = file.with_suffix(".tmp")
            torch.save(dict(state=model.state_dict(), gallery_sha256=file_digest(GALLERY)), tmp)
            tmp.replace(file)
        print(f"Epoch {epoch}: loss={history[-1]['loss']:.4f}", flush=True)
    (REPORT / "training.json").write_text(json.dumps(dict(anchors=len(anchors), old_pairs=old_edges, new_pairs=new_edges,
                                                          history=history), indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("gallery", "fit"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        (build_gallery if args.stage == "gallery" else fit)()
