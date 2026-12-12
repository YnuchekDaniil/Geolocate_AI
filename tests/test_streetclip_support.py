import unittest

import numpy as np

from models.streetclip_support import classify, lead, score_margins
from utils import Location


class StreetClipSupportTests(unittest.TestCase):
    def test_selected_answer_margin_can_be_negative(self):
        self.assertAlmostEqual(lead(np.array([1., 2.8, 2.4]), 2), -.4)

    def test_country_and_city_use_their_own_calibrated_thresholds(self):
        settings = {"country": (1.2,), "city": (.7, .25)}
        self.assertEqual(classify((1.5, .15), settings), {"country": True, "city": False})
        self.assertEqual(classify((.9, .8), settings), {"country": False, "city": True})

    def test_geometric_confirmation_keeps_its_own_status(self):
        confirmed = Location("Minsk", "Belarus", 53.9, 27.5, method="SIFT")
        self.assertIsNone(score_margins(None, None, confirmed))
