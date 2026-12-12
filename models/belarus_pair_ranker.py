import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from models.dense_belarus import distance_matrix_m


def rank_features(points, source, proposal_scores, photo_scores, products, city_codes, city_evidence):
    """One feature row per location, including the original prediction at index zero."""
    pairwise = distance_matrix_m(points)
    values = [source, city_evidence[city_codes], np.log1p(pairwise[0])]
    weights = np.exp((photo_scores[:, 0] - photo_scores[:, 0].max()) / 0.045)
    for radius in (100, 300, 700, 1500):
        close = pairwise[:, 1:] <= radius
        values.extend((close.sum(axis=1), close @ weights))
    for channel in range(photo_scores.shape[1]):
        scores = photo_scores[:, channel]
        values.extend((proposal_scores[:, channel], proposal_scores[:, channel] - scores.max()))
        for code in range(len(city_evidence)):
            city_mask = city_codes[1:] == code
            values.extend((np.full(len(points), scores[city_mask].max()),
                           np.full(len(points), scores[city_mask].mean())))
    return np.column_stack((*values, products)).astype(np.float32)


class PairRanker(nn.Module):
    def __init__(self, features, width):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(features, width), nn.LayerNorm(width), nn.GELU(),
                                     nn.Dropout(0.15), nn.Linear(width, width), nn.GELU())
        self.head = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, features):
        encoded = self.encoder(features)
        context = encoded.mean(dim=1, keepdim=True).expand_as(encoded)
        return self.head(torch.cat((encoded, context), dim=-1)).squeeze(-1)


def ranking_loss(scores, utility, errors):
    # Mine the highest-scoring genuinely inferior location for each query.
    best = utility.max(dim=1, keepdim=True).values
    positive = (utility >= best - 0.07) & (errors <= 2000)
    hardest = scores.masked_fill(utility >= best - 0.20, -100).max(dim=1, keepdim=True).values
    pair_weights = positive * (0.3 + best)
    pair_loss = (F.softplus(hardest - scores) * pair_weights).sum() / pair_weights.sum().clamp_min(1)
    # Prefer the existing point when all proposals are poor or equivalent.
    target = utility.clone()
    target[:, 0] += 0.045
    target[:, 0] += (best[:, 0] < 0.10) * 0.6
    target = F.softmax(target / 0.12, dim=1)
    list_loss = -(target * F.log_softmax(scores, dim=1)).sum(dim=1).mean()
    return list_loss + 0.35 * pair_loss


def select(scores, cities, protected, margin, cross_city):
    alternatives = scores.copy()
    alternatives[:, 0] = -np.inf
    alternatives[cities != cities[:, :1]] -= cross_city
    best = np.argmax(alternatives, axis=1)
    gain = alternatives[np.arange(len(best)), best] - scores[:, 0]
    return np.where((gain > margin) & ~protected, best, 0)
