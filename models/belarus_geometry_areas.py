"""Preserve spatial hypotheses supported by separate capture drives."""

import numpy as np

from models.dense_belarus import distance_matrix_m


def supported_areas(points, series, support, radius=240., minimum=7.):
    eligible = support >= minimum
    points, support, series = points[eligible], support[eligible], series[eligible]
    if not len(points):
        return []
    distances = distance_matrix_m(points)
    mass = support * np.maximum(0., 1 - (distances / radius) ** 2)
    areas = []
    for weights in mass:
        order = np.argsort(-weights, kind="stable")
        active = order[weights[order] > 0]
        _, first = np.unique(series[active], return_index=True)
        unique = active[np.sort(first)]
        strongest = float(support[unique].max())
        center = np.average(points[unique], weights=weights[unique], axis=0)
        areas.append((center, float(weights[unique].sum()), len(unique), strongest))
    return sorted(areas, key=lambda a: -a[1])


def merge_geometry_areas(base, visual, geometric, reach=14000., spacing=750.):
    """Keep the best geometry-backed area and fill from the visual shortlist."""
    scale = np.array([111195., 111195. * np.cos(np.radians(base[0]))])
    visual = tuple(visual)
    for point, mass, independent, peak in geometric:
        move = np.linalg.norm((point - base) * scale)
        if spacing <= move <= reach and (peak >= 18. or (independent >= 2 and mass >= 19.)):
            if any(np.linalg.norm((point - prior) * scale) < spacing for prior in visual):
                continue
            return (tuple(map(float, point)), *visual[:1])
    return visual


def refine(base, areas, settings):
    if not areas:
        return base
    minimum, advantage, peak, cap, fraction = settings
    strongest, mass, drives, best = areas[0]
    if drives < 2 or mass < minimum or best < peak:
        return base
    comparison = distance_matrix_m(np.vstack((base, *(p for p, *_ in areas))))
    rival = max((area[1] for i, area in enumerate(areas) if comparison[1, i + 1] > 500), default=0.)
    if mass - rival < advantage or comparison[0, 1] > cap:
        return base
    return base + fraction * (strongest - base)
