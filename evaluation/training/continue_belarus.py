import argparse
import json

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from evaluation.city_coverage import reserved_sequences
from evaluation.finetune_belarus import WORK as ORIGINAL, coordinates_in_meters, loss_for_batch, mine_examples
from evaluation.mine_geometric_pairs import BASE, DENSE, index_and_teacher
from evaluation.train_repeat_drives import combined_gallery
from models.belarus_reranker import file_digest
from models.belarus_v2 import CITIES
from models.learned_belarus import GeoDescriptor
from models.repeat_drives import GALLERY
from utils import DATASET, ROOT

WORK = DATASET / "belarus_continuation_v1"
REPORT = ROOT / "output" / "belarus_continuation"
ORIGIN = ORIGINAL / "epoch_32.pt"
SEED = 91327
BATCH = 96
STAGES = (36, 40, 48, 56, 64)


def training_gallery(arm):
    return index_and_teacher()[0] if arm == "same" else combined_gallery()[0]


def checkpoint(arm, epoch):
    return WORK / f"{arm}_{epoch:02}.pt"


def source_digests(arm):
    return {path.name: file_digest(path) for path in ((ORIGIN, DENSE, BASE) if arm == "same" else (ORIGIN, DENSE, BASE, GALLERY))}


def train(arm, end, start):
    WORK.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    source = source_digests(arm)
    index = training_gallery(arm)
    if set(index["sequence_ids"]) & reserved_sequences():
        raise ValueError("A control capture series entered the training gallery")
    xy = coordinates_in_meters(index)
    groups = np.unique(index["sequence_ids"], return_inverse=True)[1]
    city = (index["cities"] == CITIES[1]).astype(np.int64)
    local = xy.copy()
    for label in (0, 1):
        mask = city == label
        local[mask] -= xy[mask].mean(axis=0)
    anchors, positives, negatives = mine_examples(index, xy, groups)
    original = json.loads((ROOT / "output" / "belarus_finetuning" / "training_history.json").read_text(encoding="utf-8"))
    steps = (original["eligible_anchors"] + BATCH - 1) // BATCH
    print(f"{arm}: {len(xy)} gallery photos, {len(anchors)} anchors, {steps} optimizer steps per epoch", flush=True)
    tensors = tuple(torch.from_numpy(value) for value in (
        index["embeddings"], index["means"], xy.astype(np.float32), groups, city, (local / 6500).astype(np.float32)
    ))
    model = GeoDescriptor()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00012, weight_decay=0.015)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 32, eta_min=0.000025)
    history_file = REPORT / f"{arm}_training.json"
    if start == 32:
        model.load_state_dict(torch.load(ORIGIN, weights_only=True, map_location="cpu"))
        history = []
    else:
        prior = torch.load(checkpoint(arm, start), weights_only=True, map_location="cpu")
        if prior["source"] != source:
            raise ValueError("Training sources changed since the continuation checkpoint")
        model.load_state_dict(prior["model"])
        optimizer.load_state_dict(prior["optimizer"])
        scheduler.load_state_dict(prior["scheduler"])
        history = [entry for entry in json.loads(history_file.read_text(encoding="utf-8"))["history"] if entry["epoch"] <= start]
    for epoch in range(start + 1, end + 1):
        rng = np.random.default_rng(SEED + epoch)
        torch.manual_seed(SEED + epoch)
        model.train()
        size = steps * BATCH
        order = rng.choice(len(anchors), size=size, replace=len(anchors) < size)
        losses = []
        for offset in range(0, size, BATCH):
            batch = order[offset:offset + BATCH]
            ids = np.concatenate((anchors[batch], [rng.choice(positives[i]) for i in batch],
                                  [rng.choice(negatives[i]) for i in batch]))
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for_batch(model, ids, *tensors, len(batch))
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append(dict(epoch=epoch, loss=float(np.mean(losses)), lr=float(optimizer.param_groups[0]["lr"])))
        scheduler.step()
        if epoch in STAGES:
            artifact = checkpoint(arm, epoch)
            temp = artifact.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                            epoch=epoch, source=source), temp)
            temp.replace(artifact)
        history_file.write_text(json.dumps(dict(arm=arm, images=len(xy), optimizer_steps=steps, history=history), indent=2),
                                encoding="utf-8")
        print(f"{arm} epoch {epoch}: loss={history[-1]['loss']:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("same", "expanded"))
    parser.add_argument("--start", type=int, choices=(32, *STAGES), default=32)
    parser.add_argument("--end", type=int, choices=STAGES, default=48)
    args = parser.parse_args()
    if args.end <= args.start:
        parser.error("--end must exceed --start")
    torch.set_num_threads(5)
    with threadpool_limits(limits=4):
        train(args.arm, args.end, args.start)
