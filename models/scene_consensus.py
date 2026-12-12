import numpy as np

from models.dense_belarus import distance_matrix_m


def extra_candidates(index, tree, meters, rows, evidence, scores, limit=46):
    considered = set(rows)
    selected = []
    covered = []
    strongest = rows[np.argsort(-evidence[:, 0], kind="stable")]
    for seed in strongest:
        if covered and np.min(np.linalg.norm(meters[covered] - meters[seed], axis=1)) < 245:
            continue
        covered.append(seed)
        if len(covered) == 5:
            break
    for region in tree.query_ball_point(meters[covered], 245):
        ids = np.asarray(region, dtype=int)
        used = set()
        for i in ids[np.argsort(-scores[ids], kind="stable")]:
            seq = index["sequence_ids"][i]
            if i in considered or seq in used:
                continue
            selected.append(i)
            considered.add(i)
            used.add(seq)
            if len(used) == 6:
                break
    used = set()
    for i in np.argsort(-scores, kind="stable"):
        seq = index["sequence_ids"][i]
        if seq in used:
            continue
        used.add(seq)
        if i not in considered:
            selected.append(i)
        if len(selected) >= limit:
            break
    return np.asarray(selected[:limit], dtype=int)


def scene_proposals(rows, evidence, gallery_points, sequences, cities, radius, minimum):
    strong = (evidence[:, 0] >= minimum) & (evidence[:, 4] >= 32)
    order = np.flatnonzero(strong)
    if not len(order):
        return []
    rows, evidence = rows[order], evidence[order]
    points = gallery_points[rows]
    distance = distance_matrix_m(points)
    rankings = np.argsort(-evidence[:, 0], kind="stable")
    proposals = []
    for anchor in rankings:
        kept = []
        seen = set()
        for i in rankings[(distance[anchor, rankings] <= radius) & (cities[rows[rankings]] == cities[rows[anchor]])]:
            capture = sequences[rows[i]]
            if capture not in seen:
                kept.append(i)
                seen.add(capture)
        if not kept:
            continue
        weights = evidence[kept, 0] ** 1.6
        point = np.average(points[kept], axis=0, weights=weights)
        second = float(evidence[kept[1], 0]) if len(kept) > 1 else 0.0
        proposals.append((float(weights.sum()), float(evidence[kept[0], 0]), second, point,
                          cities[rows[anchor]], rows[kept]))
    return sorted(proposals, key=lambda item: item[0], reverse=True)


def choose_scene(proposals, baseline_city, settings):
    if not proposals:
        return None
    weight, peak, second, point, city, rows = proposals[0]
    two_views = second >= settings["pair"]
    if (peak < settings["single"] and not two_views) or (city != baseline_city and not two_views):
        return None
    for rival in proposals[1:]:
        point_distance = np.linalg.norm((point - rival[3]) * [111195, 65300])
        if point_distance >= 320 and weight < rival[0] * settings["rival"]:
            return None
    return city, point, rows
