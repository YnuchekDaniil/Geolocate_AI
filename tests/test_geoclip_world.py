import unittest
from types import SimpleNamespace

import numpy as np
import torch

from models.geoclip_world import GeoCLIPWorld, guarded_prediction
from models.streetclip_semantics import SCRIPT_CUES
from utils import Location


class GeoCLIPFusionTests(unittest.TestCase):
    def test_requires_city_agreement_and_preserves_a_belarus_result(self):
        paris = Location("Paris", "France", 48.8, 2.3, alternatives=("Rome, Italy", "Berlin, Germany"))
        tokyo = Location("Tokyo", "Japan", 35.6, 139.7)
        osaka = Location("Osaka", "Japan", 34.7, 135.5)
        minsk = Location("Minsk", "Belarus", 53.9, 27.5)
        self.assertEqual(guarded_prediction(paris, tokyo, osaka), paris)
        self.assertEqual(guarded_prediction(minsk, tokyo, tokyo), minsk)
        changed = guarded_prediction(paris, tokyo, tokyo)
        self.assertEqual(changed.city, "Tokyo")
        self.assertEqual(changed.alternatives, ("Paris, France", "Rome, Italy"))

    def test_world_evidence_can_change_country_and_reorder_cities(self):
        geo = GeoCLIPWorld.__new__(GeoCLIPWorld)
        geo.places = (Location("Paris", "France", 48.8, 2.3), Location("Tokyo", "Japan", 35.6, 139.7),
                      Location("Osaka", "Japan", 34.7, 135.5))
        geo.groups = {"France": slice(0, 1), "Japan": slice(1, 3)}
        street = SimpleNamespace(
            country_features=torch.tensor([[.7], [.6]]), countries=("France", "Japan"), logit_scale=10,
            script_features=lambda: torch.zeros((len(SCRIPT_CUES), 1)),
            names_features=lambda country: torch.tensor([[.6]]) if country == "France" else torch.tensor([[.6], [.5]]),
        )
        query = torch.ones((1, 1))
        evidence = np.array([3., 3., 7.], dtype=np.float32)
        self.assertEqual(geo.rank(street, query, evidence, 0., 0.).city, "Paris")
        prediction = geo.rank(street, query, evidence, .65, .65)
        self.assertEqual(prediction.city, "Osaka")
