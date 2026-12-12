import unittest

import numpy as np

from models.belarus_balanced_geometry import BalancedGeometry, FIELDS


class BalancedGeometryTests(unittest.TestCase):
    def test_equal_budgets_include_expansion_and_skip_already_tested_frames(self):
        gallery = {key: np.arange(16) for key in FIELDS}
        gallery["cities"] = np.repeat(["Grodno", "Minsk"], 8)
        expansion = {**gallery, "sequence_ids": np.arange(16, 32)}
        geometry = BalancedGeometry(gallery, expansion)
        scores = np.arange(16)
        rows = geometry.candidates(scores, scores, scores, seen=(7, 15))
        self.assertNotIn(7, rows)
        self.assertNotIn(15, rows)
        self.assertEqual(len(set(rows)), len(rows))
        for city in ("Grodno", "Minsk"):
            same = rows[geometry.gallery["cities"][rows] == city]
            self.assertEqual(len(same), 11)
            self.assertEqual(np.count_nonzero(same >= 16), 6)
