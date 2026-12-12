import unittest

import numpy as np

from evaluation.benchmark_long_training import candidate_distances, correlation


class LongTrainingMetricsTests(unittest.TestCase):
    def test_retrieval_metric_checks_distinct_capture_sequences(self):
        index = {"latitudes": np.array([53.96, 53.90, 53.9005, 53.65]),
                 "longitudes": np.array([27.55, 27.55, 27.55, 23.84]),
                 "cities": np.array(["Minsk", "Minsk", "Minsk", "Grodno"]),
                 "sequence_ids": np.array(["duplicate", "duplicate", "separate", "other"])}
        result = candidate_distances(index, np.array([[.9, .8, .7, 1.0]]), ["Minsk"], np.array([[53.90, 27.55]]), limit=2)
        self.assertGreater(result[0], 50)
        self.assertLess(result[0], 60)

    def test_correlation_is_missing_for_invariant_accuracy(self):
        self.assertIsNone(correlation([1, 2, 3], [20, 20, 20]))
        self.assertAlmostEqual(correlation([1, 2, 3], [20, 10, 0]), -1.0)
