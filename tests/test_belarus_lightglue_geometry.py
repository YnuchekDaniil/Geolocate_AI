import unittest

import numpy as np

from models.belarus_lightglue import geometry


class LightGlueGeometryTests(unittest.TestCase):
    def test_accepts_well_spread_planar_correspondences(self):
        x, y = np.meshgrid(np.linspace(32, 255, 6), np.linspace(40, 211, 6))
        origins = np.column_stack((x.ravel(), y.ravel())).astype(np.float32)
        targets = origins @ np.array([[.9, .07], [-.02, .87]], dtype=np.float32) + np.array([14, 8], np.float32)
        self.assertGreater(geometry(origins, targets, np.full(len(origins), .9)), 20)

    def test_rejects_matches_confined_to_a_small_overlay(self):
        x, y = np.meshgrid(np.linspace(5, 24, 6), np.linspace(255, 268, 6))
        origins = np.column_stack((x.ravel(), y.ravel())).astype(np.float32)
        targets = origins + np.array([12, 14], np.float32)
        self.assertEqual(geometry(origins, targets, np.full(len(origins), .9)), 0.)
