"""Compare the initial location with districts supported by other reference drives."""
import numpy as np

from models.dense_belarus import nearby_candidates


def describe(gallery, index, coordinates, city, base, dino, salad, ranked):
    points = [np.asarray(base)]
    memberships = []
    meters = np.linalg.norm((coordinates - base) * index.scale, axis=1)
    same = gallery["cities"] == city
    sources = tuple(index.normalize(score[index.source]) for score in (dino, salad))
    combined = np.full(len(coordinates), -np.inf)
    combined[index.source] = .35 * sources[0] + .65 * sources[1]
    normalized = np.zeros((2, len(coordinates)))
    normalized[:, index.source] = sources
    for point in (base, *(v.point for v in ranked)):
        distance = np.linalg.norm((coordinates - point) * index.scale, axis=1)
        memberships.append(nearby_candidates(gallery, combined, same & (distance <= 650))[:8])
    points.extend(v.point for v in ranked)
    features = []
    for i, rows in enumerate(memberships):
        strengths = normalized[:, rows]
        top = np.full((2, 3), -2.)
        if len(rows):
            use = min(3, len(rows))
            top[:, :use] = np.sort(strengths, axis=1)[:, -use:][:, ::-1]
        dist = 0. if i == 0 else ranked[i - 1].move_m
        nearby = meters[rows] < 650
        agreement = np.minimum(top[0], top[1])
        features.append(np.r_[top[:, 0], top.mean(axis=1), agreement.mean(), agreement.max(),
                              np.count_nonzero(strengths.min(axis=0) >= .9) if len(rows) else 0,
                              np.log1p(len(rows)), np.log1p(dist / 300),
                              (float(np.mean(nearby)) if len(rows) else 0.), i == 0])
    return np.asarray(points), np.asarray(features), memberships


def select(features, weights, scale, minimum, limit):
    if len(features) < 2:
        return 0
    advantage = ((features[1:] - features[0]) / scale) @ weights
    distance = np.expm1(features[1:, 8]) * 300
    advantage[distance > limit] = -np.inf
    index = int(advantage.argmax())
    return index + 1 if advantage[index] >= minimum else 0
