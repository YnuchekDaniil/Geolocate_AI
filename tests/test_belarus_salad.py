import unittest

import numpy as np
from PIL import Image

from evaluation.adapt_belarus_salad import group_sum
from models.belarus_multiview import query_views
from models.belarus_salad_similarity import scaled


class BelarusSaladTest(unittest.TestCase):
    def test_group_weighted_similarity_matches_scaled_descriptor(self):
        rng = np.random.default_rng(71)
        query, reference = rng.normal(size=(2, 8448)).astype(np.float32)
        weights = np.linspace(0.5, 2, 65, dtype=np.float32)
        dot = group_sum(query * reference) @ weights
        q_energy = group_sum(query**2) @ weights
        r_energy = group_sum(reference**2) @ weights
        first, second = scaled(np.stack((query, reference)), weights)
        np.testing.assert_allclose(first @ second, dot / np.sqrt(q_energy * r_energy), atol=1e-6)

    def test_views_keep_different_sides_of_a_wide_photo(self):
        pixels = np.zeros((100, 280, 3), dtype=np.uint8)
        pixels[:, :95, 0] = 255
        pixels[:, 190:, 2] = 255
        crops = query_views(Image.fromarray(pixels))
        self.assertEqual([crop.size for crop in crops], [(80, 80)] * 3)
        self.assertEqual([crop.getpixel((40, 40)) for crop in crops], [(255, 0, 0), (0, 0, 0), (0, 0, 255)])
