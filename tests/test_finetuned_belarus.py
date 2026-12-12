import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from evaluation.benchmark_finetuning import REPORT, read_rows
from evaluation.finetune_belarus import loss_for_batch
from models.belarus_geometry import geometric_support
from models.finetuned_retrieval import LearnedBelarusGeolocator, RELEASE, verified_position
from models.learned_belarus import GeoDescriptor
from utils import reference_path


class DescriptorTests(unittest.TestCase):
    def test_cross_sequence_loss_trains_the_projection(self):
        torch.manual_seed(11)
        torch.set_num_threads(2)
        model = GeoDescriptor()
        vlad, mean = torch.rand(6, 12288), torch.rand(6, 384)
        xy = torch.tensor([[0, 0], [2000, 0], [20, 0], [2020, 0], [5000, 0], [-4000, 0.0]])
        loss = loss_for_batch(
            model, np.arange(6), vlad, mean, xy, torch.arange(6),
            torch.tensor([0, 1, 0, 1, 1, 0]), xy / 6000, anchor_count=2,
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(model.encoder[0].weight.grad.abs().sum()), 0)
        vectors, _, _ = model(vlad, mean)
        torch.testing.assert_close(vectors.norm(dim=1), torch.ones(6))

    def test_geometry_rejects_competing_locations(self):
        index = {"latitudes": np.array([53.9, 53.9001, 53.65]), "longitudes": np.array([27.55, 27.55, 23.82]),
                 "cities": np.array(["Minsk", "Minsk", "Grodno"])}
        indices = np.arange(3)
        self.assertIsNone(verified_position(index, indices, np.array([22.0, 17.0, 20.0]), 12, 4))
        city, _, confirmed = verified_position(index, indices, np.array([22.0, 17.0, 12.0]), 12, 4)
        self.assertEqual(city, "Minsk")
        np.testing.assert_array_equal(confirmed, [0, 1])

    def test_geometric_support_accepts_consistent_features(self):
        rng = np.random.default_rng(51)
        coordinates = rng.uniform(0, 500, size=(20, 2)).astype(np.float32)
        descriptors = rng.integers(0, 255, size=(20, 128), dtype=np.uint8)
        cv2.setNumThreads(1)
        self.assertGreaterEqual(geometric_support((coordinates, descriptors),
                                                  (coordinates + 25, descriptors)), 18)
        with patch("models.belarus_geometry.cv2.findFundamentalMat", side_effect=cv2.error("degenerate")):
            self.assertGreaterEqual(geometric_support((coordinates, descriptors),
                                                     (coordinates + 25, descriptors)), 18)


@unittest.skipUnless(RELEASE.is_file(), "Fine-tuned model has not been released")
class FineTunedRuntimeTests(unittest.TestCase):
    def test_runtime_matches_a_geometrically_verified_test_photo(self):
        rows = read_rows(REPORT / "test_predictions.csv")
        row = next(row for row in rows if row["geometrically_verified"] == "True")
        locator = LearnedBelarusGeolocator()
        with Image.open(reference_path(row["true_city"], row["image_id"])) as image:
            result = locator.locate(ImageOps.exif_transpose(image).convert("RGB"))
        self.assertEqual(result.city, row["predicted_city"])
        self.assertAlmostEqual(result.latitude, float(row["latitude"]), places=4)
        self.assertAlmostEqual(result.longitude, float(row["longitude"]), places=4)
        self.assertEqual(len(result.matches), 6)
