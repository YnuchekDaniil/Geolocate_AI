import json

import numpy as np
import torch
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from evaluation.city_coverage import reserved_sequences
from evaluation.test_city_coverage import holdout
from models.belarus_v2 import CITIES, INDEX_FIELDS
from models.dense_belarus import RELEASE
from models.learned_belarus import GeoDescriptor
from utils import DATASET, ROOT

WORK = DATASET / "belarus_finetuning_v1"
REPORT = ROOT / "output" / "belarus_finetuning"
SEED = 2719
CHECKPOINTS = (4, 8, 14, 22, 32)


def coordinates_in_meters(index):
    lat = index["latitudes"]
    return np.column_stack(((lat - 53.8) * 111195, (index["longitudes"] - 25) * 65700))


def mine_examples(index, xy, groups):
    trees = cKDTree(xy)
    positives = trees.query_ball_point(xy, 240)
    eligible, examples, negatives = [], [], []
    vlad, mean = index["embeddings"], index["means"]
    for start in range(0, len(xy), 128):
        stop = min(start + 128, len(xy))
        similarities = 0.7 * (vlad[start:stop] @ vlad.T) + 0.3 * (mean[start:stop] @ mean.T)
        for offset, raw in enumerate(similarities):
            i = start + offset
            pos = np.array([j for j in positives[i] if groups[j] != groups[i]], dtype=int)
            if len(pos) == 0:
                continue
            ordered = pos[np.argsort(-raw[pos])[:12]]
            spatial = np.linalg.norm(xy - xy[i], axis=1)
            hard = np.where((spatial >= 650) & (spatial <= 26000) & (groups != groups[i]), raw, -np.inf)
            k = min(20, int(np.isfinite(hard).sum()))
            if not k:
                continue
            eligible.append(i)
            examples.append(ordered)
            negatives.append(np.argpartition(-hard, k - 1)[:k])
    return np.array(eligible), examples, negatives


def loss_for_batch(model, ids, vlad, mean, xy, sequences, city, local_coordinates, anchor_count):
    vectors, city_logits, location = model(vlad[ids], mean[ids])
    distances = torch.cdist(xy[ids[:anchor_count]], xy[ids], compute_mode="donot_use_mm_for_euclid_dist")
    different_sequence = sequences[ids[:anchor_count], None] != sequences[ids][None, :]
    positive = different_sequence & (distances <= 240)
    eligible = different_sequence & ((distances <= 240) | (distances >= 650))
    similarities = (vectors[:anchor_count] @ vectors.T) / 0.075
    denominator = torch.logsumexp(similarities.masked_fill(~eligible, -torch.inf), dim=1)
    numerator = torch.logsumexp(similarities.masked_fill(~positive, -torch.inf), dim=1)
    retrieval = (denominator - numerator).mean()
    # The auxiliary terms reward city separation and geographic locality.
    city_loss = F.cross_entropy(city_logits, city[ids])
    point_loss = F.smooth_l1_loss(location, local_coordinates[ids])
    return retrieval + 0.18 * city_loss + 0.16 * point_loss


def train():
    WORK.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    with np.load(RELEASE, allow_pickle=False) as data:
        index = {field: data[field] for field in INDEX_FIELDS}
    for split in ("val", "test"):
        holdout(index, split)
    if set(index["sequence_ids"]).intersection(reserved_sequences()):
        raise ValueError("A held-out capture sequence appears in the fine-tuning index")
    xy = coordinates_in_meters(index)
    groups = np.unique(index["sequence_ids"], return_inverse=True)[1]
    labels = (index["cities"] == CITIES[1]).astype(np.int64)
    local_coords = xy.copy()
    for label in (0, 1):
        mask = labels == label
        local_coords[mask] -= xy[mask].mean(axis=0)
    eligible, positives, negatives = mine_examples(index, xy, groups)
    if len(eligible) < 1000:
        raise ValueError("Insufficient cross-sequence training positives")
    print(f"Learning with {len(eligible)}/{len(xy)} anchors with a different capture sequence within 240 m", flush=True)
    vlad = torch.from_numpy(index["embeddings"])
    mean = torch.from_numpy(index["means"])
    meters = torch.from_numpy(xy.astype(np.float32))
    seq = torch.from_numpy(groups)
    city = torch.from_numpy(labels)
    local_coordinates = torch.from_numpy((local_coords / 6500).astype(np.float32))
    model = GeoDescriptor()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.015)
    learning_rate = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CHECKPOINTS[-1], eta_min=0.00012)
    history = []
    for epoch in range(1, CHECKPOINTS[-1] + 1):
        model.train()
        shuffled = rng.permutation(len(eligible))
        epoch_loss = []
        for offset in range(0, len(shuffled), 96):
            batch = shuffled[offset:offset + 96]
            positive = [rng.choice(positives[i]) for i in batch]
            negative = [rng.choice(negatives[i]) for i in batch]
            ids = np.concatenate((eligible[batch], positive, negative))
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for_batch(model, ids, vlad, mean, meters, seq, city, local_coordinates, len(batch))
            loss.backward()
            optimizer.step()
            epoch_loss.append(float(loss.detach()))
        learning_rate.step()
        history.append(dict(epoch=epoch, loss=float(np.mean(epoch_loss))))
        print(f"epoch {epoch:02d}: loss {history[-1]['loss']:.4f}", flush=True)
        if epoch in CHECKPOINTS:
            path = WORK / f"epoch_{epoch:02d}.pt"
            torch.save(model.state_dict(), path)
    (REPORT / "training_history.json").write_text(
        json.dumps({"training_images": len(xy), "eligible_anchors": len(eligible), "epochs": history}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        train()
