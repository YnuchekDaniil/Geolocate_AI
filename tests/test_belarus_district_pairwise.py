import unittest

import numpy as np

from models.belarus_district_pairwise import select


class BelarusDistrictPairwiseTests(unittest.TestCase):
    def test_promotes_the_best_supported_district_inside_the_move_limit(self):
        features = np.zeros((3, 11))
        features[:, 0] = [0., 2., 4.]
        features[1:, 8] = np.log1p(np.array([900., 4000.]) / 300.)
        weights = np.eye(11)[0]
        self.assertEqual(select(features, weights, np.ones(11), .5, 2000.), 1)

    def test_keeps_the_first_point_if_the_margin_is_too_small(self):
        features = np.zeros((2, 11))
        features[1, 0] = .2
        self.assertEqual(select(features, np.eye(11)[0], np.ones(11), .5, 2000.), 0)
