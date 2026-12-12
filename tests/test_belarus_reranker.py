import unittest

import numpy as np

from models.belarus_geometry import nearest_sift_pair
from models.belarus_reranker import BASELINE_DISTANCE_COLUMN, CandidateSet, pick_location
from models.dense_belarus import distance_matrix_m


class CandidateRankingTests(unittest.TestCase):
    def setUp(self):
        self.index = {
            "cities": np.array(["Minsk", "Minsk", "Minsk", "Grodno"]),
            "sequence_ids": np.array(["first", "first", "independent", "other-city"]),
        }
        points = np.array([[53.900, 27.550], [53.901, 27.550], [53.940, 27.55], [53.650, 23.82]])
        self.query = CandidateSet(np.arange(4), np.zeros((4, 1)), points, distance_matrix_m(points),
                                  "Minsk", points[0], np.array([0, 2]), False)
        self.config = dict(radius=200, power=1.6, neighbor_weight=0.5, min_probability=0.0, keep_verified=False)

    def test_repeated_sequence_cannot_outvote_the_best_candidate(self):
        point, ranking = pick_location(self.index, self.query, np.array([0.55, 0.54, 0.68, 0.99]), self.config)
        np.testing.assert_allclose(point, self.query.points[2])
        self.assertEqual(ranking[0], 2)
        self.assertNotIn(3, ranking)

    def test_keep_a_verified_point_when_calibrated_to_do_so(self):
        self.query.geometry_verified = True
        config = dict(self.config, keep_verified=True)
        point, ranking = pick_location(self.index, self.query, np.array([0, 0, 1, 0]), config)
        np.testing.assert_array_equal(point, self.query.old_point)
        np.testing.assert_array_equal(ranking, self.query.old_ranked)

    def test_batched_sift_distances_match_opencv(self):
        rng = np.random.default_rng(320)
        query = rng.integers(0, 256, (40, 128), dtype=np.uint8)
        reference = np.vstack((query[:5], query[:5], rng.integers(0, 256, (60, 128), dtype=np.uint8)))
        original = nearest_sift_pair(query, reference, use_blas=False)
        accelerated = nearest_sift_pair(query, reference, use_blas=True)
        for old, new in zip(original, accelerated, strict=True):
            np.testing.assert_array_equal(old, new)

    def test_gain_selection_limits_moves_and_keeps_verified_points(self):
        self.query.features = np.zeros((4, BASELINE_DISTANCE_COLUMN + 1))
        self.query.features[:, BASELINE_DISTANCE_COLUMN] = np.log1p(self.query.distances[0])
        config = dict(method="gain", max_move=1500, min_gain=0.17, fraction=0.55)
        scores = np.array([0.0, 0.20, 0.45, 0.60])
        point, rank = pick_location(self.index, self.query, scores, config)
        np.testing.assert_allclose(point, self.query.old_point + 0.55 * (self.query.points[1] - self.query.old_point))
        self.assertEqual(rank[0], 1)
        self.query.geometry_verified = True
        np.testing.assert_array_equal(pick_location(self.index, self.query, scores, config)[0], self.query.old_point)
