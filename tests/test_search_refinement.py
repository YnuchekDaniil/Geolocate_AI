import unittest
from unittest.mock import patch

import numpy as np

from models.belarus_scale_consensus import refine_scales
from models.streetclip_regional import regional_city, regional_scores
from utils import Location, StreetGeolocator


class RefinementTests(unittest.TestCase):
    def test_duplicates_from_one_series_cannot_dominate_regional_score(self):
        index = dict(cities=np.array(["A"] * 4 + ["B"] * 3),
                     sequence_ids=np.array([1, 1, 2, 3, 4, 5, 6]),
                     embeddings=np.array([[.99], [.99], [.60], [.60], [.82], [.82], [.82]]))
        names, _, _ = regional_scores(index, np.array([1.]))
        self.assertEqual(list(names), ["B"])
        self.assertEqual(regional_city(index, np.array([1.])), "B")
        self.assertIsNone(regional_city(index, np.array([.5])))

    def test_scale_consensus_refines_nearby_but_preserves_large_jumps(self):
        base = np.array([53.9, 27.5])
        points = base + np.array([[.004, 0], [.004, 0], [.004, 0], [.004, 0]])
        settings = dict(radius=900, votes=2, gain=0, cap=2500, shrink=.5)
        np.testing.assert_allclose(refine_scales(base, points, np.ones(4), **settings), base + [.002, 0])
        np.testing.assert_allclose(refine_scales(base, points + [.1, 0], np.ones(4), **settings), base)

    def test_regional_hypothesis_preserves_foreign_primary_by_default(self):
        model = StreetGeolocator.__new__(StreetGeolocator)
        model.visual_index = None
        model.catalog = {"Belarus": {"Minsk": Location("Minsk", "Belarus", 53.9, 27.5)}}
        foreign = Location("Warsaw", "Poland", 52.23, 21.01)
        with patch("models.streetclip_regional.regional_city", return_value="Minsk"):
            with patch.dict("os.environ", {"GEOLOCATE_STREETCLIP_REGIONAL": "1"}):
                result = model.regional_location(np.ones(1), foreign)
                self.assertEqual(result.country, "Poland")
                self.assertEqual(result.alternatives, ("Minsk, Belarus",))
            with patch.dict("os.environ", {"GEOLOCATE_STREETCLIP_REGIONAL": "force"}):
                self.assertEqual(model.regional_location(np.ones(1), foreign).country, "Belarus")

    def test_multinational_gallery_uses_supported_place_within_country(self):
        model = StreetGeolocator.__new__(StreetGeolocator)
        model.multinational_index = {"cities": np.array(["Warsaw"]), "countries": np.array(["Poland"])}
        warsaw = Location("Warsaw", "Poland", 52.23, 21.01)
        model.catalog = {"Poland": {"Warsaw": warsaw}}
        with patch("models.streetclip_regional.regional_city", return_value="Warsaw"):
            result = model.multinational_location(np.ones(1), Location("Paris", "France", 48.8, 2.3))
            self.assertEqual(result.city, "Paris")
            self.assertEqual(result.alternatives, ("Warsaw, Poland",))
            result = model.multinational_location(np.ones(1), Location("Kraków", "Poland", 50.1, 19.9))
            self.assertEqual(result.city, "Warsaw")
            self.assertEqual(result.alternatives, ("Kraków, Poland",))
