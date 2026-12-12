import unittest

import numpy as np

from models.belarus_spatial_cells import proposal, spatial_shortlist
from models.dense_belarus import nearby_candidates


class BelarusSpatialCellTests(unittest.TestCase):
    def test_long_drive_can_supply_candidates_in_two_distinct_places(self):
        index = dict(cities=np.array(["Minsk", "Minsk", "Minsk", "Grodno"]),
                     sequence_ids=np.array(["same", "same", "same", "other"]))
        points = np.array([[53.9, 27.5], [53.9, 27.50001], [53.93, 27.5], [53.68, 23.8]])
        scores = np.array([.99, .98, .9, 1.])
        self.assertEqual(nearby_candidates(index, scores, index["cities"] == "Minsk").tolist(), [0])
        self.assertEqual(spatial_shortlist(index, points, scores, "Minsk").tolist(), [0, 2])

    def test_replacement_needs_two_streams_and_respects_distance_cap(self):
        points = np.array([[53.9, 27.5], [53.91, 27.5], [53.96, 27.5]])
        masses = np.array([[.15, .15, .2], [.4, .14, .2], [.4, .4, .4]])
        weights = np.array([[0., 0.], [1., 0.], [0., 1.]])
        distances = np.array([0., 1112., 6672.])
        unchanged, gain = proposal((points, masses, weights, distances), .01, 4000)
        np.testing.assert_array_equal(unchanged, points[0])
        self.assertEqual(gain, 0.)
        masses[1, 1] = .25
        revised, gain = proposal((points, masses, weights, distances), .01, 4000)
        np.testing.assert_array_equal(revised, points[1])
        self.assertGreater(gain, 0.)
