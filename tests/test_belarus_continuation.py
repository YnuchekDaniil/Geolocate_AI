from types import SimpleNamespace
import unittest

import numpy as np

from evaluation.benchmark_continuation import case, suggested


class ContinuationTests(unittest.TestCase):
    def test_existing_geometric_match_freezes_the_point_during_checkpoint_comparison(self):
        index = {"latitudes": np.array([53.9]), "longitudes": np.array([27.5])}
        point = np.array([53.92, 27.53])
        previous = SimpleNamespace(geometry_verified=True, city="Minsk", old_point=point)
        cities, locations = suggested(index, [(None, previous)], np.array([[0.9]]), [None], {})
        np.testing.assert_array_equal(cities, ["Minsk"])
        np.testing.assert_allclose(locations[0], point)

    def test_large_within_city_movement_uses_original_point(self):
        cities = np.array(["Minsk", "Grodno"])
        existing = np.array([[53.9, 27.55], [53.68, 23.83]])
        proposed = existing + [0.04, 0]
        _, error, result = case(existing, cities, (cities, existing), cities, proposed, 1800)
        np.testing.assert_array_equal(result, existing)
        np.testing.assert_array_equal(error, [0, 0])
