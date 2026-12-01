"""Cycle jitter defaults to zero in both training and playback."""

import torch

from pizza.config import Config
from pizza.wavehax import Wavehax


def test_default_source_equals_zero_jitter():
    torch.manual_seed(42)
    generator = Wavehax(Config(generator_channels=8))
    f0 = torch.linspace(25, 500, 24)[None]
    voice = torch.linspace(1, 0, 24)[None]
    features = torch.randn(1, 8, 24)
    noise = torch.randn(1, 1, 24 * generator.hop)
    with torch.no_grad():
        regular = generator.excitation(f0, voice, features, white=noise)
        explicit = generator.excitation(f0, voice, features, white=noise, jitter=torch.zeros_like(f0))
        irregular = generator.excitation(f0, voice, features, white=noise, jitter=torch.full_like(f0, 0.2))
    assert torch.equal(regular, explicit)
    assert not torch.equal(regular, irregular)
