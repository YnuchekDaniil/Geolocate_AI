import unittest

import numpy as np

from models.belarus_district_ranking import DistrictIndex, DistrictVote, propose


class BelarusDistrictRankingTests(unittest.TestCase):
    def test_many_frames_from_one_drive_do_not_outvote_independent_drives(self):
        false = [53.8 + i * .00002 for i in range(12)]
        latitudes = np.array([*false, 53.8005, 53.8006, 53.84, 53.8405, 53.841, 53.8415])
        gallery = dict(latitudes=latitudes, longitudes=np.full(len(latitudes), 27.5),
                       cities=np.full(len(latitudes), "Minsk"),
                       sequence_ids=np.array(["same"] * 12 + [f"drive{i}" for i in range(6)]))
        score = np.array([.92] * 12 + [.3, .32, .89, .88, .86, .87])
        choice = DistrictIndex(gallery, "Minsk", 500).rank(np.array([53.8, 27.5]), score, score, .5)[0]
        self.assertAlmostEqual(choice.point[0], 53.84, delta=.002)
        self.assertEqual(len(set(gallery["sequence_ids"][choice.rows])), 3)

    def test_requires_advantage_over_current_district(self):
        point = np.array([53.8, 27.5])
        candidate = DistrictVote(np.array([53.81, 27.5]), np.array([53.811, 27.5]), .08, .3, 5, 1200, np.array([3]))
        revised, matches = propose(point, [candidate], (.1, .2, 3, 3000, 1.))
        np.testing.assert_array_equal(revised, point)
        self.assertEqual(matches, ())
