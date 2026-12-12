import unittest

import numpy as np

from models.belarus_geometry_areas import merge_geometry_areas, refine, supported_areas


class GeometryAreasTests(unittest.TestCase):
    def test_duplicates_from_one_drive_do_not_form_a_consensus(self):
        points = np.array([[53.9, 27.5], [53.9001, 27.5001]])
        support = np.array([14., 12.])
        one = supported_areas(points, np.array(["drive-a", "drive-a"]), support)
        both = supported_areas(points, np.array(["drive-a", "drive-b"]), support)
        self.assertEqual(one[0][2], 1)
        self.assertAlmostEqual(one[0][1], 14.)
        self.assertEqual(both[0][2], 2)
        base = np.array([53.92, 27.5])
        np.testing.assert_array_equal(refine(base, one, (19, 4, 8, 4000, 1)), base)

    def test_alternative_needs_separation_and_credible_evidence(self):
        base = (53.9, 27.5)
        visual = ((53.91, 27.5), (53.92, 27.5))
        close = (np.array([53.9101, 27.5]), 55., 2, 30.)
        weak = (np.array([53.94, 27.5]), 15., 1, 15.)
        strong = (np.array([53.95, 27.5]), 21., 2, 13.)
        self.assertEqual(merge_geometry_areas(base, visual, [close, weak]), visual)
        self.assertEqual(merge_geometry_areas(base, visual, [close, weak, strong]), ((53.95, 27.5), visual[0]))
