import unittest
from unittest.mock import patch

from models.finetuned_retrieval import LearnedBelarusGeolocator
from models.fused_belarus_geolocator import FusedBelarusGeolocator
from utils import Location


class GuidedLocalSearchTests(unittest.TestCase):
    def setUp(self):
        self.engine = FusedBelarusGeolocator.__new__(FusedBelarusGeolocator)
        self.minsk = Location("Minsk", "Belarus", 53.9, 27.5)
        self.hrodna = Location("Grodno", "Belarus", 53.7, 23.8)

    @patch.dict("os.environ", {"GEOLOCATE_GUIDED_REFINEMENT": "1"})
    def test_return_full_search_when_it_agrees_with_city(self):
        with patch.object(LearnedBelarusGeolocator, "locate_encoded", return_value=self.minsk) as search:
            self.assertIs(self.engine.locate_encoded(None, None, None, "Minsk"), self.minsk)
            search.assert_called_once_with(None, None, None)

    @patch.dict("os.environ", {"GEOLOCATE_GUIDED_REFINEMENT": "1"})
    def test_rerun_in_requested_city_when_automatic_result_disagrees(self):
        with patch.object(LearnedBelarusGeolocator, "locate_encoded", side_effect=[self.minsk, self.hrodna]) as search:
            self.assertIs(self.engine.locate_encoded(None, None, None, "Grodno"), self.hrodna)
            self.assertEqual(search.call_count, 2)
            search.assert_called_with(None, None, None, "Grodno")
