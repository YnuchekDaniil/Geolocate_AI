import unittest

import numpy as np

from evaluation.build_repeat_drives import new_pair_candidates
from evaluation.repeat_drives import angular_difference
from models.repeat_drives import geometry_update, shortlist


class RepeatDriveTests(unittest.TestCase):
    def test_bearings_wrap_around_north(self):
        np.testing.assert_array_equal(angular_difference(np.array([350, 42, 185]), 10), [20, 32, 175])

    def test_pair_mining_retains_anchor_and_excludes_its_capture_sequence(self):
        index = {
            "image_ids": np.array(["old-1", "old-2", "new-1", "new-2"]),
            "sequence_ids": np.array(["a", "b", "b", "c"]),
            "cities": np.array(["Grodno"] * 4),
            "latitudes": np.array([53.6, 53.6001, 53.60015, 53.6002]),
            "longitudes": np.full(4, 23.85),
        }
        pairs = set(map(tuple, new_pair_candidates(index, [{"anchor_id": "old-1"}, {"anchor_id": "old-2"}])))
        self.assertIn((0, 2), pairs)
        self.assertIn((1, 3), pairs)
        self.assertNotIn((1, 2), pairs)
        self.assertTrue(all(first < second and second >= 2 for first, second in pairs))

    def test_geometry_update_requires_the_top_match_to_be_a_new_frame(self):
        gallery = {"latitudes": np.array([53.9, 53.91]), "longitudes": np.array([27.55, 27.55]),
                   "cities": np.array(["Minsk", "Minsk"]), "sequence_ids": np.array(["old", "new"])}
        self.assertIsNone(geometry_update(gallery, 1, np.arange(2), np.array([32, 23]), 21, 4))
        _, coordinates, _ = geometry_update(gallery, 1, np.arange(2), np.array([19, 30]), 21, 4)
        np.testing.assert_allclose(coordinates, [53.91, 27.55])
        np.testing.assert_array_equal(shortlist(gallery, 1, np.array([.9, .8]), np.array([.7, .6])), [1])
