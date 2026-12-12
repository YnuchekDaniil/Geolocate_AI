import unittest

import numpy as np

from models.belarus_street_text import ROUTE_NUMBER, StreetGazetteer, select


class BelarusStreetTextTests(unittest.TestCase):
    def setUp(self):
        self.street = [{"type": "way", "tags": {"name": "вуліца Янкі Купалы", "name:ru": "улица Янки Купалы"},
                        "geometry": [{"lat": 53.9, "lon": 27.56}, {"lat": 53.92, "lon": 27.56}]}]
        self.points = np.asarray([[53.91, 27.58], [53.91, 27.561], [53.91, 27.53]])

    def test_explicit_street_promotes_the_only_matching_visual_point(self):
        catalog = StreetGazetteer(self.street)
        clue, = catalog.clues(["вул. Янкі Купалы 16"])
        self.assertTrue(clue.explicit)
        meters = catalog.distances(clue, self.points)
        self.assertLess(meters[1], 100)
        self.assertEqual(select([(clue, meters)], near=150, far=550, explicit_only=True), 1)

    def test_conflicting_clues_keep_primary_point(self):
        catalog = StreetGazetteer(self.street)
        clue, = catalog.clues(["ул. Янки Купалы"])
        self.assertEqual(select([(clue, np.array([800, 40, 350])), (clue, np.array([700, 400, 60]))],
                                near=150, far=550, explicit_only=True), 0)

    def test_a_plain_number_is_not_a_route(self):
        self.assertIsNone(ROUTE_NUMBER.search("00047"))
        self.assertEqual(ROUTE_NUMBER.search("маршрут № 27а").group(1), "27а")
