import numpy as np

from models.dense_belarus import distance_matrix_m, nearby_candidates


def make_stream(scores, index, mask):
    cities = index["cities"]
    picks = np.concatenate([nearby_candidates(index, scores, mask & (cities == city))[:30]
                            for city in np.unique(cities)])
    values = scores[picks]
    scale = max(float(np.max(values) - np.median(values)), 0.04)
    return picks, np.exp(3.2 * (values - values.max()) / scale)


def candidate_streams(index, coordinates, base, city, dino, eigen, eigen_mask):
    eigen_scores = np.full(len(coordinates), -np.inf)
    eigen_scores[eigen_mask] = eigen
    group = [make_stream(dino, index, np.ones(len(coordinates), dtype=bool)),
             make_stream(eigen_scores, index, eigen_mask)]
    rows = np.unique(np.concatenate([picks for picks, _ in group]))
    streams = np.zeros((2, len(rows) + 1), dtype=float)
    for j, (picks, weights) in enumerate(group):
        streams[j, 1 + np.searchsorted(rows, picks)] = weights
    points = np.vstack((base, coordinates[rows]))
    _, series = np.unique(np.r_[[-1], index["sequence_ids"][rows]], return_inverse=True)
    cities = np.concatenate(([city], index["cities"][rows]))
    return points, cities, series, streams


def accepts(gain, eigen_gain, dino_gain, other_city, mass_margin, distance, config):
    agreement = (eigen_gain >= config["agreement"]) & (dino_gain >= config["agreement"])
    return agreement & (gain > config["gain"]) & np.where(other_city, mass_margin > config["cross"], distance <= config["cap"])


def spatial_votes(points, sequence, streams, radius, boost):
    """Compare spatial support, with at most one vote per series in each stream."""
    kernel = np.maximum(0, 1 - distance_matrix_m(points) ** 2 / radius**2)
    maps = []
    for weights in streams:
        local = kernel * weights
        by_sequence = np.zeros((len(points), int(sequence.max()) + 1), dtype=float)
        np.maximum.at(by_sequence.T, sequence, local.T)
        total = np.zeros(by_sequence.shape[1], dtype=float)
        np.maximum.at(total, sequence, weights)
        maps.append(by_sequence.sum(axis=1) / max(total.sum(), 1e-8))
    dino, eigen = maps
    combined = (1 - boost) * dino + boost * eigen
    return combined, dino, eigen, kernel


def propose(points, cities, sequence, streams, radius, boost, centroid_blend=0.5):
    """Return the best local mode in each city and its support over the original point."""
    combined, dino, eigen, proximity = spatial_votes(points, sequence, streams, radius, boost)
    return strongest_modes(points, cities, streams, combined, dino, eigen, proximity, centroid_blend)


def strongest_modes(points, cities, streams, combined, first, second, proximity, centroid_blend):
    choices = []
    for city in np.unique(cities):
        valid = np.flatnonzero(cities[1:] == city) + 1
        if not len(valid):
            continue
        best = valid[np.argmax(combined[valid])]
        match = ((1 - centroid_blend) * streams[0] + centroid_blend * streams[1]) * proximity[best]
        position = np.average(points, axis=0, weights=match)
        choices.append((position, city, combined[best],
                        combined[best] - combined[0], second[best] - second[0], first[best] - first[0]))
    return sorted(choices, key=lambda item: -item[2])
