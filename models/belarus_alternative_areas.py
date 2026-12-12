"""Select separated, supported local hypotheses while keeping the main result."""
import numpy as np

from models.belarus_spatial_ranking import coordinates, hypotheses, stream
from models.dense_belarus import distance_matrix_m, nearby_candidates
from utils import DATASET, sequence_matches

RELEASE = DATASET / "belarus_alternative_areas_v1" / "release.npz"


def area_indices(points, likelihood, minimum, separation, max_distance, limit=2):
    pairwise = distance_matrix_m(points)
    chosen = [0]
    for candidate in np.argsort(-likelihood, kind="stable"):
        if candidate == 0:
            continue
        if likelihood[candidate] < minimum:
            break
        if pairwise[0, candidate] > max_distance or np.any(pairwise[candidate, chosen] < separation):
            continue
        chosen.append(int(candidate))
        if len(chosen) == limit + 1:
            break
    return chosen[1:]


class AlternativeAreas:
    def __init__(self, path=RELEASE):
        with np.load(path, allow_pickle=False) as data:
            self.settings = data["settings"]
        if self.settings.shape != (4,) or not np.isfinite(self.settings).all() or np.any(self.settings <= 0):
            raise ValueError("Invalid alternative-area settings")

    def propose(self, base, city, gallery, points, dino, salad, extra, xpoints, additional):
        radius, minimum, spacing, cap = self.settings
        streams = (stream(gallery, points, dino, city), stream(gallery, points, salad, city),
                   stream(extra, xpoints, additional, city))
        locations, evidence = hypotheses(base, streams, radius)
        likelihood = evidence[:, :3].mean(axis=1)
        return tuple((float(locations[i, 0]), float(locations[i, 1]))
                     for i in area_indices(locations, likelihood, minimum, spacing, cap))


def area_matches(areas, city, gallery, points, dino, salad, extra, xpoints, additional):
    seen = set()
    result = []
    sources = ((gallery, points, salad), (gallery, points, dino), (extra, xpoints, additional))
    for area in areas:
        candidates = []
        scale = np.array([111195., 111195. * np.cos(np.radians(area[0]))])
        for index, coordinates_, scores in sources:
            meters = np.linalg.norm((coordinates_ - area) * scale, axis=1)
            rows = nearby_candidates(index, scores, (index["cities"] == city) & (meters <= 1000))[:6]
            candidates.extend((float(meters[i]) + rank * 40, index, i) for rank, i in enumerate(rows))
        match = None
        for _, index, row in sorted(candidates, key=lambda entry: entry[0]):
            photo = sequence_matches(index, (row,), limit=1)
            if photo and photo[0].image_id not in seen:
                match = photo[0]
                seen.add(match.image_id)
                break
        result.append(match)
    return tuple(result)
