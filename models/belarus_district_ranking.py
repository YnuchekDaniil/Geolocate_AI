"""Rank geographic neighborhoods before selecting a specific reference point."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class DistrictVote:
    center: np.ndarray
    point: np.ndarray
    advantage: float
    margin: float
    support: int
    move_m: float
    rows: np.ndarray


class DistrictIndex:
    """Use at most one vote per capture series inside each overlapping district."""

    def __init__(self, gallery, city, radius):
        source = np.flatnonzero(gallery["cities"] == city)
        coordinates = np.column_stack((gallery["latitudes"][source], gallery["longitudes"][source]))
        sequences = gallery["sequence_ids"][source]
        self.scale = np.array([111195., 111195. * np.cos(np.radians(coordinates[:, 0].mean()))])
        self.points = coordinates
        self.source = source
        self.radius = radius
        self.series_order = np.argsort(sequences, kind="stable")
        _, self.series_start = np.unique(sequences[self.series_order], return_index=True)
        xy = coordinates * self.scale
        spacing = radius / 2
        cells = np.unique(np.rint(xy / spacing), axis=0).astype(float) * spacing
        neighborhoods = cKDTree(xy).query_ball_point(cells, radius)
        members, groups, cells_kept = [], [], []
        for cell, rows in zip(cells, neighborhoods, strict=True):
            ids = np.asarray(rows, dtype=int)
            seq, group = np.unique(sequences[ids], return_inverse=True)
            if len(seq) >= 3:
                order = np.argsort(group, kind="stable")
                members.extend(ids[order])
                cells_kept.append(cell)
                groups.append(np.bincount(group[order]))
        if not groups:
            raise ValueError(f"No districts with three capture series in {city}")
        self.cells = np.asarray(cells_kept)
        self.members = np.asarray(members)
        sizes = np.concatenate(groups)
        self.offset = np.r_[0, np.cumsum(sizes)[:-1]]
        self.end = np.cumsum(sizes)
        self.group_cell = np.repeat(np.arange(len(groups)), [len(g) for g in groups])
        self.slot = np.concatenate([np.arange(len(g)) for g in groups])
        self.width = max(map(len, groups))

    def normalize(self, scores):
        anchors = np.maximum.reduceat(scores[self.series_order], self.series_start)
        low, high = np.quantile(anchors, (.89, .985))
        return np.clip((scores - low) / max(float(high - low), .025), -2.0, 3.5)

    def rank(self, base, dino, salad, blend, width=3):
        raw = np.stack((self.normalize(dino[self.source]), self.normalize(salad[self.source])))
        joint = (1 - blend) * raw[0] + blend * raw[1]
        evidence = np.stack((raw[0], raw[1], joint))[:, self.members]
        maxima = np.maximum.reduceat(evidence, self.offset, axis=1)
        matrix = np.full((3, len(self.cells), self.width), -2.0)
        matrix[:, self.group_cell, self.slot] = maxima
        top = np.partition(matrix, -width, axis=2)[:, :, -width:]
        # A district needs both strong matches and agreement across encoders.
        score = .7 * top[2].mean(axis=1) + .3 * top[:2].mean(axis=2).min(axis=0)
        origin = np.asarray(base) * self.scale
        delta = np.linalg.norm(self.cells - origin, axis=1)
        anchored = score[delta <= self.radius].max(initial=-2.0)
        ranked = np.argsort(-score, kind="stable")
        selected = []
        for i in ranked:
            if any(np.linalg.norm(self.cells[i] - self.cells[j]) < self.radius * 1.4 for j in selected):
                continue
            selected.append(i)
            if len(selected) == 3:
                break
        rivals = np.linalg.norm(self.cells[ranked[0]] - self.cells, axis=1) >= self.radius * 1.4
        margin = score[ranked[0]] - score[rivals].max(initial=-2.0)
        out = []
        for i in selected:
            groups = np.flatnonzero(self.group_cell == i)
            best = groups[np.argsort(-maxima[2, groups], kind="stable")[:width]]
            refs = np.asarray([self.members[self.offset[g] + np.argmax(evidence[2, self.offset[g]:self.end[g]])]
                               for g in best])
            weights = np.exp(1.8 * (joint[refs] - joint[refs].max()))
            point = np.average(self.points[refs], axis=0, weights=weights)
            support = int((maxima[2, groups] >= .9).sum())
            out.append(DistrictVote(self.cells[i] / self.scale, point, float(score[i] - anchored), float(margin),
                                    support, float(np.linalg.norm(point * self.scale - origin)), self.source[refs]))
        return out


def propose(base, ranked, settings):
    if not ranked:
        return base, ()
    best = ranked[0]
    advantage, margin, support, cap, fraction = settings
    if (best.advantage < advantage or best.margin < margin
            or best.support < support or best.move_m > cap):
        return base, ()
    return base + fraction * (best.point - base), best.rows
