import unittest
from dataclasses import replace

from models.belarus_sequence_search import combine_locations
from utils import Location


class BelarusSequenceSearchTests(unittest.TestCase):
    settings = {"2": dict(radius=850, alternative_weight=.68, margin=.15, cap=6000,
                          cross_city_penalty=.8, blend=.5)}

    def setUp(self):
        self.first = Location("Minsk", "Belarus", 53.91, 27.5, alternative_areas=((53.94, 27.5),))
        self.second = Location("Minsk", "Belarus", 53.9406, 27.501)

    def test_second_photo_confirms_an_alternative_from_the_first(self):
        result = combine_locations((self.first, self.second), self.settings)
        self.assertAlmostEqual(result.latitude, 53.94, places=2)
        self.assertEqual(result.city, "Minsk")

    def test_unrelated_frames_keep_first_location(self):
        distant = Location("Grodno", "Belarus", 53.69, 23.8)
        self.assertIs(combine_locations((self.first, distant), self.settings), self.first)

    def test_preserves_an_already_verified_first_frame(self):
        verified = replace(self.first, geometrically_verified=True)
        self.assertIs(combine_locations((verified, self.second), self.settings), verified)
