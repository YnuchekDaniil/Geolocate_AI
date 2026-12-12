import unittest

import numpy as np
from PIL import Image

from models.eigenplaces_belarus import EigenPlaces, WEIGHTS, combine_scores, score_against_gallery


class EigenPlacesScoringTests(unittest.TestCase):
    def test_trained_similarity_reweights_query_and_gallery(self):
        query = np.array([0.6, 0.0, 0.8])
        gallery = np.array([[0.0, 0.6, 0.8], [0.6, 0.0, 0.8]])
        weights = np.array([2.0, 1.0, 0.5])
        expected = [(query * weights) @ (row * weights) /
                    (np.linalg.norm(query * weights) * np.linalg.norm(row * weights)) for row in gallery]
        np.testing.assert_allclose(score_against_gallery(query, gallery * weights, weights, {"trained": True}), expected)

    def test_flat_score_distribution_remains_finite(self):
        result = combine_scores(np.ones(100), np.zeros(100), {"blend": .4, "scale": True})
        np.testing.assert_array_equal(result, np.zeros(100))


@unittest.skipUnless(WEIGHTS.is_file(), "EigenPlaces weights are not installed")
class EigenPlacesRuntimeTests(unittest.TestCase):
    def test_official_state_loads_and_encodes_rgb(self):
        model = EigenPlaces()
        features = model.encode([Image.new("RGB", (100, 120), (160, 30, 90))])
        self.assertEqual(features.shape, (1, 512))
        np.testing.assert_allclose(np.linalg.norm(features, axis=1), [1.0], atol=1e-5)
