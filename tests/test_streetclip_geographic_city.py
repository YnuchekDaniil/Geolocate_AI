import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from models.streetclip_geographic_city import GeographicCityRanking
from utils import Location


class GeographicCityTests(unittest.TestCase):
    def setUp(self):
        self.center = Location("Centre", "Country", 40, -74, population=8_000_000)
        self.ward = Location("District", "Country", 40.035, -74, population=250_000)
        self.distant = Location("Distant", "Country", 45, -74, population=400_000)
        catalog = {place.city: place for place in (self.center, self.ward, self.distant)}
        self.ranker = GeographicCityRanking(SimpleNamespace(catalog={"Country": catalog}))

    def test_population_can_break_a_close_city_tie(self):
        settings = dict(population=.25, radius=35, caption=0., margin=.12)
        evidence = (np.array([.92, 1., .4]), None)
        self.assertEqual(self.ranker.select("Country", "District", evidence, settings), self.center)

    def test_nearby_evidence_excludes_distant_cities(self):
        kernel = self.ranker.kernel("Country", 35)
        self.assertGreater(kernel[0, 1], 0.)
        self.assertEqual(kernel[0, 2], 0.)

    def test_confirmed_result_keeps_its_coordinates(self):
        confirmed = replace(self.ward, method="SIFT", latitude=40.055)
        self.assertIs(self.ranker.rank(None, confirmed, {}), confirmed)
        regional = replace(self.ward, regional_retrieval=True)
        self.assertIs(self.ranker.rank(None, regional, {}), regional)
