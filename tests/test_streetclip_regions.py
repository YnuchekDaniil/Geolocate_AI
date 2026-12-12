import unittest

import numpy as np

from models.streetclip_regions import RegionRanking
from utils import Location


class StreetClipRegionTests(unittest.TestCase):
    settings = dict(temperature=1.15, density=0., direct_weight=.8, margin=.5, max_city_lead=1.1)

    def test_suggests_region_without_moving_the_city_marker(self):
        primary = Location("City", "Country", 40., 20., region="First")
        evidence = (("First", "Second"), [np.array([0]), np.array([1, 2])],
                    np.array([-1., 0.]), np.array([0., -.2, -.3]), .25)
        result = RegionRanking.rank(primary, evidence, **self.settings)
        self.assertEqual((result.region, result.region_estimate), ("First", "Second"))
        self.assertEqual((result.city, result.latitude, result.longitude), (primary.city, 40., 20.))

    def test_respects_a_large_city_score_margin(self):
        primary = Location("City", "Country", 40., 20., region="First")
        evidence = (("First", "Second"), [np.array([0]), np.array([1, 2])],
                    np.array([-1., 0.]), np.array([0., -.2, -.3]), 1.8)
        self.assertIs(RegionRanking.rank(primary, evidence, **self.settings), primary)
