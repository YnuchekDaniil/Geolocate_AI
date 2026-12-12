import unittest

import numpy as np

from models.streetclip_country_ranking import CountryRanking
from utils import Location


class CountryRankingTests(unittest.TestCase):
    def test_change_needs_a_country_in_the_existing_alternatives_and_a_weak_city_lead(self):
        rival = Location("Portland", "United States", 45.5, -122.6)
        settings = dict(city_weight=1, centering=.35, margin=.65, max_lead=1,
                        require_alternative=True, max_city_lead=1.4)
        previous = Location("Nāblus", "West Bank", 32.2, 35.3,
                            alternatives=("Seattle, United States", "Haifa, Israel"))
        scores = ([previous, rival], np.array([-.7, -1.]), np.zeros(2), np.array([10., 12.]))
        result = CountryRanking.rank(previous, (*scores, .8), **settings)
        self.assertEqual((result.city, result.country), ("Portland", "United States"))
        self.assertEqual(result.alternatives, ("Nāblus, West Bank", "Seattle, United States"))
        self.assertIs(CountryRanking.rank(previous, (*scores, 1.8), **settings), previous)
        unsupported = Location("Nāblus", "West Bank", 32.2, 35.3, alternatives=("Haifa, Israel",))
        self.assertIs(CountryRanking.rank(unsupported, (*scores, .8), **settings), unsupported)
