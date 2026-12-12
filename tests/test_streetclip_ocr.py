import unittest
from dataclasses import replace

from models.streetclip_ocr import OCRPlaceLookup
from utils import Location


class OCRPlaceLookupTests(unittest.TestCase):
    def setUp(self):
        self.paris = Location("Paris", "France", 48.8, 2.3)
        self.warsaw = Location("Warsaw", "Poland", 52.23, 21.01)
        self.krakow = Location("Kraków", "Poland", 50.1, 19.9)
        self.lookup = OCRPlaceLookup({"France": {"Paris": self.paris},
                                     "Poland": {"Warsaw": self.warsaw, "Kraków": self.krakow}})

    def test_station_name_can_refine_city_within_country(self):
        prediction = self.lookup.rank(["WARSZAWA CENTRAL STATION"], self.krakow)
        self.assertEqual(prediction.city, "Warsaw")
        self.assertEqual(prediction.alternatives, ("Kraków, Poland",))

    def test_destination_does_not_change_country(self):
        prediction = self.lookup.rank(["Warszawa"], self.paris)
        self.assertEqual(prediction.country, "France")
        self.assertEqual(prediction.alternatives, ("Warsaw, Poland",))

    def test_an_unrelated_sentence_does_not_count_as_place_evidence(self):
        self.assertEqual(self.lookup.rank(["Hotel Paris welcomes you"], self.krakow), self.krakow)

    def test_station_name_cannot_replace_regionally_retrieved_city(self):
        found = replace(self.krakow, regional_retrieval=True)
        self.assertEqual(self.lookup.rank(["WARSZAWA CENTRAL STATION"], found), found)

    def test_promoted_city_keeps_reference_for_remaining_alternative(self):
        reference = "Paris, France"
        found = replace(self.krakow, alternatives=(reference,), reference_alternatives=(reference,))
        prediction = self.lookup.rank(["WARSZAWA CENTRAL STATION"], found)
        self.assertEqual(prediction.alternatives, ("Kraków, Poland", reference))
        self.assertEqual(prediction.reference_alternatives, (reference,))
