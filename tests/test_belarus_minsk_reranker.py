import unittest

import numpy as np

from models.belarus_minsk_reranker import describe, select


class MinskRerankerTests(unittest.TestCase):
    def test_selected_district_must_clear_margin_and_distance(self):
        points = np.array([[53.9, 27.5], [53.91, 27.5], [53.97, 27.5]])
        features = np.array([[.3], [.65], [.99]])
        meters = np.array([0., 1112., 7784.])
        example = points, features, meters
        np.testing.assert_array_equal(select(example, [1.], [1.], .36, 2000, 1.), points[0])
        np.testing.assert_array_equal(select(example, [1.], [1.], .34, 2000, 1.), points[1])
        np.testing.assert_allclose(select(example, [1.], [1.], .34, 2000, .5), (points[0] + points[1]) / 2)

    def test_geometry_is_assigned_to_the_region_around_its_reference(self):
        points = np.array([[53.9, 27.5], [53.92, 27.5], [53.921, 27.501]])
        index = dict(cities=np.array(["Minsk"] * 3), sequence_ids=np.array(["A", "B", "C"]))
        scores = np.array([.6, .9, .8])
        sources = [(index, points, scores)] * 3
        candidates, features, meters = describe(points[0], sources, points[1:2], np.array([18.]))
        self.assertEqual(features.shape, (len(candidates), 16))
        self.assertEqual(meters[0], 0.)
        self.assertEqual(features[0, 12], 0.)
        self.assertGreater(features[1, 12], 2.)
        self.assertEqual(features[0, -1], 1.)
        self.assertEqual(features[1, -1], 0.)
