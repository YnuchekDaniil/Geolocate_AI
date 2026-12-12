import unittest

import numpy as np

from models.patch_consensus import choose_patch_location, geometrical_support, prepare_tokens


class PatchConsensusTests(unittest.TestCase):
    def test_token_grid_recovers_a_shifted_scene(self):
        rng = np.random.default_rng(21)
        source = rng.normal(size=(16, 16, 384)).astype(np.float32)
        translated = rng.normal(size=source.shape).astype(np.float32)
        translated[1:, 2:] = source[:-1, :-2]
        query = prepare_tokens(source.reshape(256, 384))
        aligned = geometrical_support(query, prepare_tokens(translated.reshape(256, 384)))
        unrelated = geometrical_support(query, prepare_tokens(rng.normal(size=(256, 384))))
        self.assertGreater(aligned[1], 150)
        self.assertLess(unrelated[1], 12)

    def test_consensus_requires_two_sequences_and_rejects_a_competing_place(self):
        points = np.array([[53.9, 27.55], [53.9002, 27.55], [53.92, 27.6], [53.9202, 27.6]])
        quality = np.array([[9, 20, 8, .5, 30]] * 4)
        config = dict(minimum_score=6, minimum_inliers=14, radius=120, margin=1.12)
        ids = np.arange(4)
        self.assertIsNone(choose_patch_location(points, quality, ids, ["a", "b", "c", "d"], config))
        with self.assertRaises(ValueError):
            choose_patch_location(points[:2], quality[:2], ids[:2], ["a", "a"], config)
        winner = choose_patch_location(points[:2], quality[:2], ids[:2], ["a", "b"], config)
        np.testing.assert_allclose(winner.coordinates, [53.9001, 27.55])
        np.testing.assert_array_equal(winner.rows, [0, 1])
