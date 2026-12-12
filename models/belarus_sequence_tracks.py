"""Use mutually compatible hypotheses across ordered frames."""
from dataclasses import replace
from itertools import product

import numpy as np

from models.dense_belarus import distance_matrix_m


def tracks(locations):
    """Keep proposals backed by a compatible place in every photo."""
    if len({place.city for place in locations}) != 1:
        return
    for ranks in product(*(range(1 + len(place.alternative_areas)) for place in locations)):
        points = np.asarray([place.alternative_areas[rank - 1] if rank else (place.latitude, place.longitude)
                             for place, rank in zip(locations, ranks, strict=True)])
        pairs = distance_matrix_m(points)
        closest = float(pairs.max())
        verified = np.array([not rank and place.geometrically_verified
                             for place, rank in zip(locations, ranks, strict=True)])
        yield ranks, points, closest, verified


def propose(locations, baseline, options, *, radius, verified_bonus, min_verified, cap, first_weight):
    first = locations[0]
    if first.geometrically_verified or len({place.city for place in locations}) != 1:
        return baseline
    valid = []
    for ranks, points, spread, verified in options:
        if spread > radius or verified.sum() < min_verified:
            continue
        confidence = np.where(np.asarray(ranks) == 0, 1., .55)
        confidence += verified * verified_bonus
        score = confidence.sum() - spread / radius
        if ranks[0]:
            score -= .25
        score += .20 * sum(rank == 0 for rank in ranks[1:])
        averaged = np.average(points, weights=confidence, axis=0)
        point = first_weight * points[0] + (1 - first_weight) * averaged
        distance = distance_matrix_m(np.vstack((point, (baseline.latitude, baseline.longitude))))[0, 1]
        if distance <= cap:
            valid.append((score, -distance, point, ranks, confidence))
    if not valid:
        return baseline
    _, _, point, ranks, confidence = max(valid, key=lambda row: row[:2])
    representative = locations[int(confidence.argmax())]
    # Keep only results that have a photo set for the selected primary hypothesis.
    if ranks[int(confidence.argmax())]:
        representative = baseline
    return replace(representative, latitude=float(point[0]), longitude=float(point[1]), geometrically_verified=False)
