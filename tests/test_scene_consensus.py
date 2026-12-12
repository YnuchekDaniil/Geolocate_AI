import unittest

import numpy as np
import torch

from evaluation.mine_geometric_pairs import confirmed
from models.scene_consensus import choose_scene, scene_proposals
from models.verified_belarus import PairDescriptor


class SceneEvidenceTests(unittest.TestCase):
    def test_unreliable_inlier_support_does_not_label_training_positives(self):
        evidence = [[14, 25, 16, 0, 64, .65], [14, 25, 16, 0, 24, .65], [14, 50, 16, 0, 80, .32]]
        np.testing.assert_array_equal(confirmed(evidence), [True, False, False])

    def test_city_correction_requires_an_independent_second_sequence(self):
        position = np.asarray([[53.90, 27.55], [53.9001, 27.55], [53.9002, 27.5502]])
        evidence = np.asarray([[19, 25, 22, 0, 70, .8], [15, 20, 17, 0, 61, .8], [14, 20, 16, 0, 64, .8]])
        city = np.array(["Minsk"] * 3)
        settings = dict(pair=13, single=17, rival=1.3)
        proposals = scene_proposals(np.arange(3), evidence, position, ["same"] * 3, city, 150, 8)
        self.assertIsNone(choose_scene(proposals, "Grodno", settings))
        proposals = scene_proposals(np.arange(3), evidence, position, ["same", "same", "different"], city, 150, 8)
        selected_city, _, rows = choose_scene(proposals, "Grodno", settings)
        self.assertEqual(selected_city, "Minsk")
        self.assertEqual(list(rows), [0, 2])

    def test_untrained_adapter_starts_with_the_existing_similarity_space(self):
        generator = torch.Generator().manual_seed(3)
        source = torch.nn.functional.normalize(torch.randn(5, 128, generator=generator), dim=1)
        torch.testing.assert_close(PairDescriptor().eval()(source), source)
