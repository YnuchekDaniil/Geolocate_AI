import csv
import unittest

import numpy as np
from PIL import Image, ImageOps

from models.belarus_v2 import BelarusGeolocator, RELEASE, neighbor_point, normalized_mean
from utils import ROOT, reference_path


class LocalScoringTests(unittest.TestCase):
    def test_duplicate_sequence_does_not_get_two_votes(self):
        point = neighbor_point(
            np.array([0.9, 0.89, 0.7]), np.array(["same", "same", "other"]),
            np.array([[53, 23], [90, 180], [53, 25]]), count=2, temperature=0.1,
        )
        self.assertAlmostEqual(point[0], 53)
        self.assertTrue(23 < point[1] < 25)

    def test_mean_descriptor_is_unit_length(self):
        point = normalized_mean(np.array([[1., 0.], [0., 1.]]))
        self.assertAlmostEqual(np.linalg.norm(point), 1)
        self.assertAlmostEqual(point[0], point[1])


@unittest.skipUnless(RELEASE.is_file(), "Expanded model has not been released")
class ExpandedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = BelarusGeolocator()

    def test_live_model_matches_reported_test_predictions(self):
        file = ROOT / "output" / "belarus_v2" / "test_predictions.csv"
        with file.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        for city in ("Minsk", "Grodno"):
            row = next(row for row in rows if row["true_city"] == city)
            with self.subTest(city=city), Image.open(reference_path(city, row["image_id"])) as source:
                result = self.engine.locate(ImageOps.exif_transpose(source).convert("RGB"))
                self.assertEqual(result.city, row["predicted_city"])
                self.assertAlmostEqual(result.latitude, float(row["predicted_latitude"]), places=4)
                self.assertAlmostEqual(result.longitude, float(row["predicted_longitude"]), places=4)
                self.assertEqual(len(result.matches), 6)
                self.assertTrue(all(match.path.is_file() for match in result.matches))
