import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image, ImageOps

from utils import Location, StreetGeolocator, reference_path


class GlobalCandidateTests(unittest.TestCase):
    def test_only_confirmed_reference_overrides_text_result(self):
        image_id = "1395642024471015"
        model = StreetGeolocator.__new__(StreetGeolocator)
        place = Location("Minsk", "Belarus", 53.9, 27.5)
        model.catalog = {"Belarus": {"Minsk": place}}
        model.visual_index = dict(cities=np.array(["Minsk"]), image_ids=np.array([image_id]),
                                  sequence_ids=np.array([1]), embeddings=np.ones((1, 1)),
                                  latitudes=np.array([53.92]), longitudes=np.array([27.61]))
        initial = Location("Paris", "France", 48.8, 2.3)
        with Image.open(reference_path("Minsk", image_id)) as image:
            result = model.verify_image(ImageOps.exif_transpose(image), np.ones(1), initial)
        self.assertEqual((result.city, result.latitude), ("Minsk", 53.92))
        self.assertEqual(result.alternatives, ("Paris, France",))
        self.assertTrue(result.matches)
        blank = Image.new("RGB", (240, 240))
        self.assertEqual(model.verify_image(blank, np.ones(1), initial), initial)

    @patch.dict("os.environ", {"GEOLOCATE_STREETCLIP_SEMANTICS": "off"})
    def test_city_evidence_can_recover_second_country(self):
        model = StreetGeolocator.__new__(StreetGeolocator)
        model.countries = ("First", "Second", "Third")
        model.catalog = {c: {"Centre": Location("Centre", c, 0, 0)} for c in model.countries}
        model.country_features = torch.tensor([[0.7], [0.6], [0.1]])
        model.legacy_countries, model.legacy_features = model.countries, model.country_features
        model.semantic_features = {}
        model.logit_scale = 1
        city_features = {"First": [[0.1]], "Second": [[0.9]], "Third": [[0.0]]}
        model.city_features = lambda country: torch.tensor(city_features[country])
        model.names_features = model.city_features
        query = torch.ones(1, 1)
        default = model.rank_query(query)
        self.assertEqual(default.country, "First")
        self.assertIn("Centre, Second", default.alternatives)
        result = model.rank_query(query, promote_joint=True)
        self.assertEqual(result.country, "Second")
        self.assertEqual(result.alternatives, ("Centre, First", "Centre, Third"))

    @patch.dict("os.environ", {"GEOLOCATE_STREETCLIP_SEMANTICS": "off"})
    def test_context_can_select_country_without_overriding_city_names(self):
        model = StreetGeolocator.__new__(StreetGeolocator)
        model.countries = ("Country",)
        model.catalog = {"Country": {name: Location(name, "Country", 0, 0) for name in ("Capital", "Suburb")}}
        model.country_features = torch.ones(1, 1)
        model.legacy_countries, model.legacy_features = model.countries, model.country_features
        model.semantic_features = {}
        model.logit_scale = 1
        model.city_features = lambda country: torch.tensor([[0.3], [0.8]])
        model.names_features = lambda country: torch.tensor([[0.9], [0.2]])
        result = model.rank_query(torch.ones(1, 1))
        self.assertEqual(result.city, "Capital")
        self.assertEqual(result.alternatives, ("Suburb, Country",))
