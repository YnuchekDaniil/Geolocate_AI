import unittest
from dataclasses import replace

import numpy as np

from models.streetclip_alternatives import AlternativeRanking
from models.streetclip_geographic_city import pairwise_km
from utils import Location


class StreetClipAlternativeTests(unittest.TestCase):
    def test_distance_penalty_diversifies_alternatives_and_preserves_primary(self):
        primary = Location("Primary", "Country", 41., 25., alternatives=("Near, Country",))
        near = Location("Near", "Country", 41.05, 25.)
        far = Location("Far", "Country", 44., 25.)
        other = Location("Other", "Country", 47., 25.)
        places = (primary, near, far, other)
        evidence = places, np.array([[0, 0, 0, 0], [0, -.2, -.2, 1], [0, -.5, -.5, 0],
                                     [0, -.7, -.7, 0]]), pairwise_km(places)
        result = AlternativeRanking.rank(primary, evidence, city_weight=1, normalize=0, keep=0, distance_penalty=1)
        self.assertEqual(result.alternatives, ("Far, Country", "Other, Country"))
        self.assertEqual(replace(result, alternatives=primary.alternatives), primary)

    def test_keeps_confirmed_results_without_scanning_the_catalog(self):
        primary = Location("Primary", "Country", 41., 25., method="SIFT")
        ranker = AlternativeRanking(None)
        signal = ranker.evidence(None, primary)
        self.assertIs(ranker.rank(primary, signal, city_weight=1, normalize=0, keep=0, distance_penalty=1), primary)

    def test_retains_a_reference_city_even_if_its_text_score_is_lower(self):
        primary = Location("Primary", "Country", 41., 25., alternatives=("Visual, Country",),
                           reference_alternatives=("Visual, Country",))
        visual = Location("Visual", "Country", 41.05, 25.)
        far = Location("Far", "Country", 44., 25.)
        other = Location("Other", "Country", 47., 25.)
        places = (primary, visual, far, other)
        evidence = places, np.array([[0, 0, 0, 0], [0, -4., -4., 1], [0, -.5, -.5, 0],
                                     [0, -.7, -.7, 0]]), pairwise_km(places)
        result = AlternativeRanking.rank(primary, evidence, city_weight=1, normalize=0, keep=0,
                                         distance_penalty=0, protect=True)
        self.assertEqual(result.alternatives, ("Visual, Country", "Far, Country"))
