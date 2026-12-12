import numpy as np
import torch
from torch.nn import functional as F

from evaluation.finetune_belarus import coordinates_in_meters
from evaluation.train_street_gaps import GALLERY, graph


def group_sum(values):
    scene = values[..., :256].sum(axis=-1, keepdims=True)
    locations = values[..., 256:].reshape(*values.shape[:-1], 128, 64).sum(axis=-2)
    return np.concatenate((scene, locations), axis=-1)


def train_weights(index, vectors):
    with np.load(GALLERY, allow_pickle=False) as source:
        first_new = len(source["previous_ids"])
    evidence, _, source_counts = graph(index, first_new)
    left, right = np.nonzero(evidence)
    del evidence
    if not len(left):
        raise ValueError("No verified street pairs for adaptation")
    rng = np.random.default_rng(26891)
    selection = rng.permutation(len(left))[:3600]
    left, right = left[selection], right[selection]
    seq, city = index["sequence_ids"], index["cities"]
    xy = coordinates_in_meters(index)
    dot, qnorm, rnorm = [], [], []
    for start in range(0, len(left), 96):
        a, positive = left[start:start + 96], right[start:start + 96]
        scores = vectors[a] @ vectors.T
        far = np.square(xy[a, None] - xy[None, :]).sum(axis=-1) >= 1100**2
        eligible = far & (city[a, None] == city) & (seq[a, None] != seq)
        negative = np.argpartition(np.where(eligible, scores, -np.inf), -10, axis=1)[:, -10:]
        query, refs = vectors[a, None], vectors[np.column_stack((positive, negative))]
        dot.append(group_sum(query * refs))
        qnorm.append(group_sum(np.square(query)))
        rnorm.append(group_sum(np.square(refs)))
    dot, qnorm, rnorm = (torch.from_numpy(np.concatenate(array)) for array in (dot, qnorm, rnorm))
    logits = torch.nn.Parameter(torch.zeros(65))
    optimizer = torch.optim.AdamW([logits], lr=0.04, weight_decay=0.01)
    for epoch in range(35):
        for ids in np.array_split(rng.permutation(len(left)), (len(left) + 255) // 256):
            centered = logits - logits.mean()
            weight = centered.exp().clamp(0.40, 2.50)
            denominator = ((qnorm[ids] @ weight) * (rnorm[ids] @ weight)).clamp_min(1e-9).sqrt()
            similarity = (dot[ids] @ weight) / denominator
            loss = -F.log_softmax(similarity / 0.065, dim=1)[:, 0].mean() + 0.075 * centered.square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch in (0, 9, 19, 34):
            print(f"SALAD channel training epoch {epoch + 1}/35, loss {loss.item():.4f}", flush=True)
    weights = (logits - logits.mean()).detach().exp().clamp(0.40, 2.50).numpy()
    return weights, dict(pairs=len(left), verified_by_source=source_counts)
