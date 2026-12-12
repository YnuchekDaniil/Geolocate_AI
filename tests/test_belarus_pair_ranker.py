import unittest

import numpy as np
import torch

from models.belarus_pair_ranker import ranking_loss, select


class PairRankerTest(unittest.TestCase):
    def test_training_promotes_near_match_over_hard_negative(self):
        score = torch.tensor([[0.3, -0.2, 1.7, -1.4]], requires_grad=True)
        utility = torch.tensor([[0.2, 1.0, 0.0, 0.1]])
        error = torch.tensor([[1750.0, 50.0, 8500.0, 3500.0]])
        ranking_loss(score, utility, error).backward()
        self.assertLess(score.grad[0, 1], 0)
        self.assertGreater(score.grad[0, 2], score.grad[0, 3])


    def test_ranker_respects_existing_geometry_and_cross_city_penalty(self):
        scores = np.asarray([[0.0, 0.7, 1.3], [0.0, 0.7, 1.3], [0.5, 0.7, 0.9]])
        cities = np.tile(["Minsk", "Minsk", "Grodno"], (3, 1))
        protected = np.asarray([True, False, False])
        self.assertEqual(select(scores, cities, protected, margin=0.3, cross_city=0.8).tolist(), [0, 1, 0])
        self.assertEqual(select(scores, cities, protected, margin=0.3, cross_city=0.0).tolist(), [0, 2, 2])
