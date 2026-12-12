import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from models.belarus_geometry import LOCAL, local_features
from models.streetclip_country_confirmation import confirm_country
from models.streetclip_regional import regional_scores
from utils import Location


class StreetClipCalibrationTests(unittest.TestCase):
    def test_reference_scoring_excludes_the_whole_query_sequence(self):
        index = dict(
            cities=np.array(["A"] * 5 + ["B"] * 4),
            sequence_ids=np.array(["same", "same", "a1", "a2", "a3", "b1", "b2", "b3", "b4"]),
            embeddings=np.array([[.99, 0], [.98, 0], [.56, 0], [.55, 0], [.54, 0],
                                 [.72, 0], [.70, 0], [.68, 0], [.67, 0]]),
        )
        query = np.array([[1., 0.]])
        self.assertEqual(regional_scores(index, query)[0][0], "A")
        cities, scores, margins = regional_scores(index, query, exclude_sequences=["same"])
        self.assertEqual(cities[0], "B")
        self.assertAlmostEqual(scores[0], .70)
        self.assertAlmostEqual(margins[0], .15)

    def test_country_confirmation_preserves_old_answer_and_geometry_priority(self):
        old = Location("Oulu", "Finland", 65, 25.5)
        candidate = Location("Tallinn", "Estonia", 59.4, 24.7)
        settings = (.765, .035, "gallery")
        self.assertIs(confirm_country(old, old, candidate, .78, .02, *settings), old)
        self.assertEqual(confirm_country(old, old, candidate, .78, .04, *settings).alternatives, ("Oulu, Finland",))
        verified = replace(old, method="SIFT")
        self.assertIs(confirm_country(old, verified, candidate, .78, .04, *settings), verified)

    def test_lower_edge_of_query_does_not_contribute_geometry(self):
        points = [SimpleNamespace(pt=(10, 25)), SimpleNamespace(pt=(10, 97))]
        detector = SimpleNamespace(detectAndCompute=lambda *_: (points, np.ones((2, 128), np.float32)))
        with patch.object(LOCAL, "detector", detector, create=True):
            coordinates, descriptors = local_features(Image.new("RGB", (200, 100)), bottom_margin=.06)
        self.assertEqual(coordinates.tolist(), [[10., 25.]])
        self.assertEqual(descriptors.shape, (1, 128))
