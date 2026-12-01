"""Playback edits on known contours; held-out v11 rarely produces a within-vowel spike."""
import math
from types import SimpleNamespace

import torch

from pizza.model import Voca


def test_spike_threshold_depends_on_phone_ownership():
    model = SimpleNamespace(voiced_tokens=torch.tensor([False, True]))
    tokens = torch.tensor([[1, 1, 0]])
    owner = torch.tensor([[0, 0, 0, 0, 1, 1, 2, 2, 2]])
    p = torch.zeros(1, 9, 3)
    p[0, [1, 3, 7], 0] = torch.tensor([4., 4., 10.]) * math.log(2) / 12
    expected = p.clone()
    expected[0, [1, 7], 0] = 0
    torch.testing.assert_close(Voca.remove_pitch_spikes(model, p, tokens, owner), expected)
