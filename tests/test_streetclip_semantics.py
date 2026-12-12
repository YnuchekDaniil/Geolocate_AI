import unittest
from types import SimpleNamespace

import torch

from models.streetclip_semantics import SCRIPT_CUES, script_country_scores


class StreetClipSemanticsTests(unittest.TestCase):
    def test_independent_script_can_change_country_shortlist(self):
        country_features = torch.tensor([[0.7], [0.65]])
        cue_features = torch.zeros((len(SCRIPT_CUES), 1))
        cue_features[0] = 4
        scores = script_country_scores(SimpleNamespace(logit_scale=10), torch.ones((1, 1)),
                                       country_features, ("France", "Japan"), cue_features=cue_features)
        self.assertEqual(int(scores.argmax()), 1)

    def test_no_clear_writing_preserves_country_scores(self):
        country_features = torch.tensor([[0.7], [0.65]])
        cue_features = torch.zeros((len(SCRIPT_CUES), 1))
        cue_features[-1] = 4
        scores = script_country_scores(SimpleNamespace(logit_scale=10), torch.ones((1, 1)),
                                       country_features, ("France", "Japan"), cue_features=cue_features)
        torch.testing.assert_close(scores, (country_features[:, 0] * 10).softmax(0))
