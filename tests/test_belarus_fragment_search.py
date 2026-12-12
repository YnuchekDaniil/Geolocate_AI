import unittest

import numpy as np

from models.belarus_fragment_search import FragmentSearch, append_areas, offer_area, project, relocate, windows


class FragmentSearchTests(unittest.TestCase):
    def test_windows_keep_local_changes_and_project_to_unit_length(self):
        grid = np.zeros((16, 16, 384), dtype=np.float32)
        grid[:8, :8, 0] = 2.
        grid[8:, 8:, 1] = 2.
        regions = windows(grid)[0]
        self.assertGreater(regions[0, 0], regions[-1, 0])
        self.assertGreater(regions[-1, 1], regions[0, 1])
        reduced = project(regions, np.zeros(384), np.eye(384, 2))
        np.testing.assert_allclose(np.linalg.norm(reduced, axis=1), 1.)

    def test_missing_gallery_frame_cannot_win(self):
        random = np.random.default_rng(42)
        tokens = random.normal(size=(256, 384)).astype(np.float32)
        tool = FragmentSearch.__new__(FragmentSearch)
        tool.mean = np.zeros(384)
        tool.basis = np.eye(384, 6)
        tool.points = np.zeros((3, 2))
        tool.present = np.array([True, True, False])
        correct = project(windows(tokens), tool.mean, tool.basis)[0]
        empty = np.zeros_like(correct)
        tool.matrix = np.vstack((correct, empty, correct)).T
        values = tool.scores(tokens)
        self.assertGreater(values[0], values[1])
        self.assertEqual(values[2], -np.inf)

    def test_district_must_clear_its_rival_to_change_the_main_point(self):
        base = np.array([53.9, 27.5])
        peers = np.array([1, 2])
        point = np.array([53.92, 27.5])
        areas = [(point, 3.2, 1.0, 2224., peers), (np.array([53.94, 27.5]), 2.8, 1., 4448., peers)]
        np.testing.assert_array_equal(relocate(base, areas, (.4, .35, 4500., 1.)), base)
        np.testing.assert_array_equal(relocate(base, areas, (.4, .1, 4500., 1.)), point)
        self.assertEqual(offer_area(base, (), areas, .4, 4500.), ((53.92, 27.5),))

    def test_expanded_list_keeps_old_zones_and_avoids_overlapping_centers(self):
        areas = ((np.array([53.92, 27.5]),), (np.array([53.95, 27.5]),))
        old = ((53.921, 27.5),)
        self.assertEqual(append_areas((53.9, 27.5), old, areas), (*old, (53.95, 27.5)))
