import unittest

import numpy as np

from models.belarus_spatial_fusion import accepts, spatial_votes


class SpatialFusionTest(unittest.TestCase):
    def test_duplicate_frames_do_not_add_votes(self):
        points = np.asarray([[53.9, 27.55], [53.9, 27.55], [53.9, 27.55], [53.91, 27.55]])
        streams = np.asarray([[0, 2, 2, 1], [0, 1, 0, 2]])
        ids = np.asarray([0, 1, 1, 2])
        keep = np.asarray([0, 1, 3])
        expected, *_ = spatial_votes(points[keep], ids[keep], streams[:, keep], 400, 0.5)
        result, *_ = spatial_votes(points, ids, streams, 400, 0.5)
        np.testing.assert_allclose(result[keep], expected)

    def test_switch_city_requires_support_over_rival(self):
        config = {"agreement": -0.035, "gain": 0.01, "cross": 0.035, "cap": 1500}
        self.assertFalse(accepts(0.15, 0.1, 0.1, True, 0.02, 232000, config))
        self.assertTrue(accepts(0.15, 0.1, 0.1, True, 0.06, 232000, config))
        self.assertFalse(accepts(0.15, 0.1, 0.1, False, 0.06, 2000, config))
