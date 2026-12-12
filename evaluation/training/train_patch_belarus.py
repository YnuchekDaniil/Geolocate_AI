import argparse
import json

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from evaluation.belarus import error_summary
from evaluation.belarus_features import load_split_features
from evaluation.city_coverage import reserved_sequences
from evaluation.train_belarus import coords, distances
from evaluation.train_spatial_belarus import REPORT, evaluate, mine_pairs, old_predictions, quality, training_targets
from models.belarus_v2 import INDEX_FIELDS
from models.dense_belarus import RELEASE as DENSE
from models.finetuned_retrieval import RELEASE as OLD, load_state
from models.geolocator import VOCABULARY
from models.learned_belarus import GeoDescriptor, encode_index
from models.spatial_belarus import WORK, location
from utils import EXPERIMENTS


class PatchAdapter(nn.Module):
    def __init__(self, centers):
        super().__init__()
        self.register_buffer("centers", torch.from_numpy(centers))
        self.hidden = nn.Linear(384, 48)
        self.offset = nn.Linear(48, 384)
        self.saliency = nn.Linear(48, 1)
        for layer in (self.offset, self.saliency):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, patches):
        hidden = F.gelu(self.hidden(patches * 5))
        changed = F.normalize(patches + 0.08 * self.offset(hidden), dim=-1)
        importance = (2 * self.saliency(hidden).sigmoid()).squeeze(-1)
        labels = (2 * (patches @ self.centers.T) - self.centers.square().sum(dim=1)).argmax(dim=-1)
        assignment = F.one_hot(labels, len(self.centers)).to(changed.dtype) * importance[..., None]
        if self.training:
            assignment = assignment * (torch.rand_like(importance)[..., None] > 0.07)
        residual = assignment.transpose(1, 2) @ changed - assignment.sum(1)[..., None] * self.centers
        vlad = F.normalize(F.normalize(residual, dim=2).flatten(1), dim=1)
        return vlad, F.normalize((changed * importance[..., None]).mean(dim=1), dim=1)


def cached(ids, folder):
    patches = []
    for image_id in ids:
        with np.load(folder / f"{image_id}.npz", allow_pickle=False) as data:
            features = data["features"].astype(np.float32)
        if features.shape != (256, 384):
            raise ValueError(f"Unexpected patch shape in {image_id}")
        patches.append(torch.from_numpy(features))
    return torch.stack(patches)


def embeddings(adapter, metric, patches):
    adapter.eval()
    arrays = []
    with torch.inference_mode():
        for batch in patches.split(24):
            vlad, mean = adapter(batch)
            vector, _, _ = metric(vlad, mean)
            arrays.append((vlad.numpy(), mean.numpy(), vector.numpy()))
    return tuple(np.concatenate(parts) for parts in zip(*arrays, strict=True))


def errors(index, similarities, cities, configuration, actual):
    gallery = coords(index)
    points = [location(index, gallery, row, city, configuration)[0]
              for row, city in zip(similarities, cities, strict=True)]
    return distances(actual, np.asarray(points))


def train(query_only=False):
    directory = EXPERIMENTS / "dinov2_local_features"
    train_ids = {path.stem for path in (directory / "train").glob("*.npz")}
    with np.load(DENSE, allow_pickle=False) as archive:
        chosen = np.isin(archive["image_ids"], list(train_ids))
        full_gallery = {field: archive[field] for field in INDEX_FIELDS}
    index = {field: values[chosen] for field, values in full_gallery.items()}
    if set(index["sequence_ids"]) & reserved_sequences():
        raise ValueError("A held-out sequence appears in the patch gallery")
    val = load_split_features("val")
    actual = coords(val)
    old = old_predictions("val", val["image_ids"])
    cities = old[1]
    train_patches = cached(index["image_ids"], directory / "train")
    val_patches = cached(val["image_ids"], directory / "val")
    with np.load(VOCABULARY, allow_pickle=False) as archive:
        centers = archive["centers"].astype(np.float32)
    torch.manual_seed(1557)
    rng = np.random.default_rng(1557)
    adapter = PatchAdapter(centers)
    with np.load(OLD, allow_pickle=False) as archive:
        metric = load_state(GeoDescriptor(), archive).requires_grad_(False)
        configuration = json.loads(str(archive["configuration"].item()))
        full_teacher = archive["learned_reference"]
    teacher, _ = encode_index(metric, index)
    xy, _, _, _ = training_targets(index)
    sequence = np.unique(index["sequence_ids"], return_inverse=True)[1]
    anchors, positive, negative = mine_pairs(index, xy, sequence, teacher)
    print(f"Patch screen: {len(train_patches)} training photos; {len(anchors)} cross-sequence anchors; {len(val_patches)} validation photos", flush=True)
    with torch.inference_mode():
        baseline_vector, _ = encode_index(metric, val)
    gallery = full_gallery if query_only else index
    reference = full_teacher if query_only else teacher
    metric_weight = configuration["metric_weight"]
    baseline = (1 - configuration["metric_weight"]) * (
        0.65 * (val["embeddings"] @ gallery["embeddings"].T) + 0.35 * (val["means"] @ gallery["means"].T)
    ) + metric_weight * (baseline_vector @ reference.T)
    original = distances(actual, old[0]) if query_only else errors(index, baseline, cities, configuration, actual)
    before = quality(original, val["cities"])
    history, selected_score, best_error = [], before, original
    best_mix = 0.0
    distance = torch.from_numpy(xy.astype(np.float32))
    sequence = torch.from_numpy(sequence)
    teacher = torch.from_numpy(teacher)
    stable_vlad, stable_mean = (torch.from_numpy(index[key]) for key in ("embeddings", "means"))
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.0012, weight_decay=0.02)
    for epoch in range(1, 9):
        adapter.train()
        order = rng.permutation(len(anchors))
        losses = []
        for start in range(0, len(order), 20):
            batch = order[start:start + 20]
            ids = np.concatenate((anchors[batch], [rng.choice(positive[i]) for i in batch],
                                  [rng.choice(negative[i]) for i in batch]))
            count = len(batch)
            valid_pair = sequence[ids[:count], None] != sequence[ids][None, :]
            d = torch.cdist(distance[ids[:count]], distance[ids], compute_mode="donot_use_mm_for_euclid_dist")
            target = (valid_pair & (d <= 360)) * torch.exp(-0.5 * (d / 225).square())
            target /= target.sum(dim=1, keepdim=True).clamp_min(1e-12)
            eligible = valid_pair & ((d <= 360) | (d >= 900))
            optimizer.zero_grad(set_to_none=True)
            vlad, mean = adapter(train_patches[ids[:count] if query_only else ids])
            vector, _, _ = metric(vlad, mean)
            reference_vlad, reference_mean, reference_metric = (
                (stable_vlad[ids], stable_mean[ids], teacher[ids]) if query_only else (vlad, mean, vector)
            )
            scores = ((1 - metric_weight) * (0.65 * (vlad[:count] @ reference_vlad.T)
                                              + 0.35 * (mean[:count] @ reference_mean.T))
                      + metric_weight * (vector[:count] @ reference_metric.T))
            local = -(target * F.log_softmax((scores / 0.065).masked_fill(~eligible, -1e4), dim=1)).sum(dim=1).mean()
            keep = (1 - (vector * teacher[ids[:len(vector)]]).sum(1)).mean()
            loss = local + 0.3 * keep
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        print(f"Patches epoch {epoch}: loss={np.mean(losses):.4f}", flush=True)
        if epoch not in (1, 3, 5, 8):
            continue
        gallery_vlad, gallery_mean, gallery_metric = ((gallery["embeddings"], gallery["means"], reference)
                                                     if query_only else embeddings(adapter, metric, train_patches))
        vlad, mean, vector = embeddings(adapter, metric, val_patches)
        metric_weight = configuration["metric_weight"]
        adapted = (1 - metric_weight) * (
            0.65 * (vlad @ gallery_vlad.T) + 0.35 * (mean @ gallery_mean.T)
        ) + metric_weight * (vector @ gallery_metric.T)
        epoch_results = []
        for mix in (0.25, 0.55, 1.0):
            scores = (1 - mix) * baseline + mix * adapted
            for max_move in ((1600, 4500, 1e6) if query_only else (1e6,)):
                if query_only:
                    rules = dict(configuration, use_old_city=True, max_shift_m=max_move)
                    points, _ = evaluate(gallery, old, scores, cities, rules)
                    changed = distances(actual, points)
                else:
                    changed = errors(index, scores, cities, configuration, actual)
                score = quality(changed, val["cities"])
                epoch_results.append(dict(weight=mix, score=score, max_move=max_move,
                                          hits_1km=int(np.count_nonzero(changed <= 1000))))
                if score > selected_score:
                    selected_score, best_mix, best_error = score, mix, changed
                    if query_only:
                        torch.save(dict(weights=adapter.state_dict(), blend=mix, max_move=max_move, epoch=epoch),
                                   WORK / "query_patch_candidate.pt")
                    else:
                        torch.save(adapter.state_dict(), WORK / "patch_candidate.pt")
        history.append(dict(epoch=epoch, results=epoch_results))
        print(f"Patch validation epoch {epoch}: {epoch_results}", flush=True)
    result = dict(images=len(val_patches), reference_photos=len(gallery["image_ids"]), training_photos=len(train_patches),
                  anchors=len(anchors),
                  baseline=error_summary(original), candidate=error_summary(best_error),
                  baseline_score=before, candidate_score=selected_score, weight=best_mix, history=history)
    filename = "query_patch_validation.json" if query_only else "patch_validation.json"
    (REPORT / filename).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--query-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(5)
    with threadpool_limits(limits=4):
        train(args.query_only)
