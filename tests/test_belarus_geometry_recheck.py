import unittest

import numpy as np

from models.belarus_geometry_recheck import dense_match, rejects_earlier_match
from models.belarus_reverse_geometry import choose


class BelarusGeometryRecheckTests(unittest.TestCase):
    def setUp(self):
        self.gallery = dict(latitudes=np.array([53.9, 53.94, 53.9004]), longitudes=np.array([27.5, 27.5, 27.5]),
                            cities=np.array(["Minsk"] * 3))

    def test_late_distant_rival_invalidates_earlier_confirmation(self):
        self.assertFalse(rejects_earlier_match(self.gallery, np.array([0, 2]), np.array([20., 12.])))
        self.assertTrue(rejects_earlier_match(self.gallery, np.array([0, 2, 1]), np.array([20., 12., 18.])))

    def test_dense_recheck_requires_an_original_gallery_reference(self):
        options = (16., 4., 12000., True)
        base = np.array([53.93, 27.5])
        rows = np.array([0, 1])
        found = dense_match(self.gallery, 1, rows, np.array([18., 2.]), base, "Minsk", options)
        self.assertEqual(found[2].tolist(), [0])
        self.assertIsNone(dense_match(self.gallery, 1, rows, np.array([2., 18.]), base, "Minsk", options))

    def test_reverse_pass_must_add_support_for_the_winner(self):
        settings = (16., 4., 12000., 2.)
        base = np.array([53.93, 27.5])
        rows = np.array([0, 1])
        values = np.array([11., 4.])
        self.assertIsNotNone(choose(self.gallery, base, "Minsk", rows, values, np.array([0]), np.array([20.]), settings))
        self.assertIsNone(choose(self.gallery, base, "Minsk", rows, values, np.array([1]), np.array([5.]), settings))
