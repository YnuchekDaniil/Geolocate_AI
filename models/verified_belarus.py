import torch
from torch import nn
from torch.nn import functional as F


class PairDescriptor(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Dropout(0.10), nn.Linear(256, 128))
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)

    def forward(self, base):
        return F.normalize(base + self.project(base), dim=-1)


def adapted_scores(raw, old, new, weight, baseline_weight):
    return (1 - baseline_weight) * raw + (baseline_weight - weight) * old + weight * new


def descriptors(model, inputs):
    model.eval()
    with torch.inference_mode():
        return model(torch.from_numpy(inputs)).numpy()


def pair_loss(embedding, teacher, positive, eligible, confidence):
    logits = (embedding[:len(positive)] @ embedding.T) / 0.055
    target = confidence * positive
    target /= target.sum(dim=1, keepdim=True).clamp_min(1e-12)
    contrast = -(target * F.log_softmax(logits.masked_fill(~eligible, -1e4), dim=1)).sum(dim=1).mean()
    stability = (1 - (teacher * embedding).sum(-1)).mean()
    return contrast + 0.55 * stability
