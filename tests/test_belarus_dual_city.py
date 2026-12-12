import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from models.belarus_dual_city import choose, describe
from models.belarus_geometry import street_support


class DualCityTests(unittest.TestCase):
    def test_comparison_builds_a_compact_hypothesis_in_each_city(self):
        points = np.array([[53.68, 23.82], [53.681, 23.821], [53.9, 27.5], [53.901, 27.501]])
        index = dict(cities=np.array(["Grodno", "Grodno", "Minsk", "Minsk"]),
                     sequence_ids=np.array(["A", "B", "C", "D"]))
        same = (index, points, np.array([.5, .47, .8, .79]))
        sources = (same,) * 4
        features, districts = describe(sources, "Grodno", points[2:3], np.array([12.]))
        self.assertEqual(features.shape, (25,))
        self.assertGreater(features[-2], 0.)
        self.assertEqual(features[-1], -1.)
        np.testing.assert_allclose(districts[:, 1], (23.82, 27.5), atol=.002)

    def test_city_changes_only_with_clear_advantage(self):
        districts = np.array([[53.68, 23.82], [53.9, 27.5]])
        features = (np.array([.8]), districts)
        self.assertIsNone(choose(features, "Grodno", np.array([1.]), np.array([1.]), 0., .9))
        self.assertIsNone(choose(features, "Minsk", np.array([1.]), np.array([1.]), 0., .7))
        chosen = choose(features, "Grodno", np.array([1.]), np.array([1.]), 0., .7)
        self.assertEqual(chosen[0], "Minsk")
        np.testing.assert_array_equal(chosen[1], districts[1])

    def test_dashboard_pixels_are_excluded_from_both_images(self):
        image = Image.new("RGB", (40, 30))
        with (patch("models.belarus_geometry.Image.open") as opened,
              patch("models.belarus_geometry.local_features", return_value=()) as features,
              patch("models.belarus_geometry.geometric_support", return_value=0.)):
            opened.return_value.__enter__.return_value = image
            self.assertFalse(street_support(image, ("reference.jpg",), 16.))
        self.assertEqual([call.kwargs["bottom_margin"] for call in features.call_args_list], [.06, .06])
