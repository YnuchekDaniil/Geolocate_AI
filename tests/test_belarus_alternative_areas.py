import unittest

import numpy as np

from models.belarus_alternative_areas import area_indices


class BelarusAlternativeAreasTests(unittest.TestCase):
    def test_selects_two_separated_areas_within_the_search_distance(self):
        points = np.array([[54, 27], [54.002, 27], [54.012, 27], [54.014, 27], [54.028, 27], [54.12, 27]])
        scores = np.array([.87, .86, .45, .40, .38, .95])
        self.assertEqual(area_indices(points, scores, .2, 800, 7000), [2, 4])

    def test_can_omit_unsupported_areas(self):
        points = np.array([[54, 27], [54.014, 27], [54.033, 27]])
        self.assertEqual(area_indices(points, np.array([.85, .09, .11]), .12, 800, 7000), [])
