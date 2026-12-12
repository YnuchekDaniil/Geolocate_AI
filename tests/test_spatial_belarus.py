import unittest

import numpy as np
import torch

from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
from evaluation.train_patch_belarus import PatchAdapter
from evaluation.train_spatial_belarus import spatial_loss, training_targets
from models.belarus_v2 import CITIES, normalized_mean
from models.spatial_belarus import SpatialDescriptor


class SpatialLearningTests(unittest.TestCase):
    def test_region_targets_exclude_other_city_and_sum_to_one(self):
        index = {
            "cities": np.asarray([CITIES[0], CITIES[0], CITIES[1]]),
            "latitudes": np.asarray([53.69, 53.70, 53.95]),
            "longitudes": np.asarray([23.83, 23.85, 27.58]),
        }
        _, _, assigned, target = training_targets(index)
        np.testing.assert_allclose(target.sum(axis=1), 1.0)
        self.assertEqual(target[0, assigned[2]], 0)
        self.assertEqual(target[2, assigned[0]], 0)

    def test_geographic_loss_updates_encoder_and_regional_head(self):
        torch.manual_seed(38)
        model = SpatialDescriptor(3)
        vlad = torch.nn.functional.normalize(torch.randn((6, 12288)), dim=1)
        mean = torch.nn.functional.normalize(torch.randn((6, 384)), dim=1)
        xy = torch.tensor([[0, 0], [1500, 0], [45, 0], [1510, 0], [2300, 0], [4000, 0.0]])
        cities = torch.tensor([0, 0, 0, 0, 1, 1])
        regions = torch.eye(3)[torch.tensor([0, 1, 0, 1, 2, 2])]
        with torch.no_grad():
            teacher, _, _ = model.metric.eval()(vlad, mean)
        model.train()
        loss = spatial_loss(model, vlad, mean, xy, torch.arange(6), cities, regions, teacher, np.arange(6), 2,
                            torch.ones(6))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(model.metric.encoder[0].weight.grad.norm()), 0)
        self.assertGreater(float(model.region.weight.grad.norm()), 0)

    def test_untrained_patch_adapter_reproduces_frozen_vlad(self):
        torch.manual_seed(8)
        centers = torch.nn.functional.normalize(torch.randn(32, 384), dim=1).numpy()
        tokens = torch.nn.functional.normalize(torch.randn(256, 384), dim=1)
        with torch.inference_mode():
            vlad, mean = PatchAdapter(centers).eval()(tokens[None])
        np.testing.assert_allclose(vlad[0], aggregate_vlad(tokens.numpy(), centers), atol=2e-7)
        np.testing.assert_allclose(mean[0], normalized_mean(tokens.numpy()), atol=2e-7)
