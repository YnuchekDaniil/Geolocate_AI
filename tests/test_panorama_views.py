import unittest

import numpy as np

from models.panorama_views import perspective


class PanoramaViewTests(unittest.TestCase):
    def test_heading_changes_the_direction_of_the_center_pixel(self):
        bands = np.tile(np.arange(200, dtype=np.uint8), (100, 1))
        self.assertAlmostEqual(int(perspective(bands, 0, size=(5, 5))[2, 2]), 100, delta=1)
        self.assertAlmostEqual(int(perspective(bands, 90, size=(5, 5))[2, 2]), 150, delta=1)

    def test_vertical_tilt_moves_the_center_toward_the_sky(self):
        bands = np.repeat(np.arange(100, dtype=np.uint8)[:, None], 200, axis=1)
        self.assertAlmostEqual(int(perspective(bands, 0, pitch=36, size=(5, 5))[2, 2]), 30, delta=1)

    def test_heading_wraps_at_the_panorama_seam(self):
        source = np.arange(20000, dtype=np.uint16).reshape(100, 200)
        np.testing.assert_array_equal(perspective(source, -180, size=(21, 21)),
                                      perspective(source, 180, size=(21, 21)))

    def test_rejects_regular_photos(self):
        with self.assertRaises(ValueError):
            perspective(np.zeros((400, 640), dtype=np.uint8), 0)
