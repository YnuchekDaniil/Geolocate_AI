import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from evaluation.street_gaps import select


class StreetGapPlanningTests(unittest.TestCase):
    def test_spreads_new_photos_before_selecting_a_second_sequence(self):
        index = {
            "image_ids": np.array(["anchor"]),
            "cities": np.array(["Minsk"]),
            "sequence_ids": np.array(["baseline"]),
            "latitudes": np.array([53.8]),
            "longitudes": np.array([25.0]),
        }
        positions = [52, 78, 154, 175, 167]
        candidate = pd.DataFrame({
            "image_id": ["a", "b", "c", "d", "same"],
            "sequence_id": ["route-a", "route-b", "route-c", "route-d", "baseline"],
            "latitude": [53.8 + n / 111195 for n in positions],
            "longitude": [25.0] * len(positions),
        })
        with patch.dict("evaluation.street_gaps.GOALS", {"Minsk": 3}):
            result = select(index, "Minsk", candidate)
        self.assertEqual(len(result), 3)
        self.assertEqual(len({r["street_patch"] for r in result[:2]}), 2)
        self.assertIn(result[2]["street_patch"], {r["street_patch"] for r in result[:2]})
        self.assertEqual(len({r["sequence_id"] for r in result}), 3)
        self.assertNotIn("same", {r["image_id"] for r in result})
