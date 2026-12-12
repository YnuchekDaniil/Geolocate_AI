import unittest

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from shapely.geometry import box

from evaluation.city_coverage import REPORT, city_grid, prioritize, read_rows
from models.dense_belarus import DenseBelarusGeolocator, RELEASE, distance_matrix_m, refine_location
from utils import reference_path


class CoverageTests(unittest.TestCase):
    def test_grid_counts_partial_and_full_cells(self):
        self.assertEqual(city_grid(box(0, 0, 1250, 1000)), {"0_0": 1, "1_0": 0.25})

    def test_plan_prefers_new_series_and_spreads_coordinates(self):
        existing = pd.DataFrame([dict(grid_cell_1km="0_0", sequence_id="old", subcell=0)])
        candidates = pd.DataFrame([
            dict(image_id="1", grid_cell_1km="0_0", sequence_id="old", subcell=1),
            dict(image_id="2", grid_cell_1km="0_0", sequence_id="new", subcell=0),
            dict(image_id="3", grid_cell_1km="0_0", sequence_id="new2", subcell=2),
        ])
        selected = list(prioritize(candidates, existing, 2))
        self.assertEqual([(position, row["image_id"]) for position, row in selected], [(1, "3")])

    def test_spatial_consensus_selects_two_nearby_candidates(self):
        coords = np.array([[54., 27.], [53.9, 27.0], [53.901, 27.0]])
        scores = np.array([0.8, 0.79, 0.79])
        point = refine_location(
            coords, scores, distance_matrix_m(coords), np.array([53.0, 27.0]),
            dict(neighbors=3, temperature=0.08, radius_m=300, anchor_fraction=0),
        )
        np.testing.assert_allclose(point, [53.9005, 27.0])


@unittest.skipUnless(RELEASE.is_file(), "Dense model has not been released")
class DenseInferenceTests(unittest.TestCase):
    def test_live_prediction_matches_benchmark_for_each_city(self):
        locator = DenseBelarusGeolocator()
        rows = read_rows(REPORT / "test_predictions.csv")
        sequences = dict(zip(locator.dense["image_ids"], locator.dense["sequence_ids"], strict=True))
        for city in ("Minsk", "Grodno"):
            row = next(row for row in rows if row["true_city"] == city)
            with self.subTest(city=city), Image.open(reference_path(city, row["image_id"])) as image:
                prediction = locator.locate(ImageOps.exif_transpose(image).convert("RGB"))
                self.assertEqual(prediction.city, row["predicted_city"])
                self.assertAlmostEqual(prediction.latitude, float(row["predicted_latitude"]), places=4)
                self.assertAlmostEqual(prediction.longitude, float(row["predicted_longitude"]), places=4)
                self.assertEqual(len(prediction.matches), 6)
                self.assertTrue(all(match.path.is_file() for match in prediction.matches))
                self.assertEqual(len({sequences[match.image_id] for match in prediction.matches}), 6)


if __name__ == "__main__":
    unittest.main()
