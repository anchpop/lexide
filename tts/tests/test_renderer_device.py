"""Catch implicit CPU training allocations even on a CPU-only test machine."""

import unittest
from unittest.mock import patch

import torch

from pizza import losses
from pizza.augment import corrupt
from pizza.train import crop, reconstruction
from pizza.v33_renderer import Renderer


class RendererDevice(unittest.TestCase):
    def test_explicit_batch_device(self):
        # If an operation forgets device=..., it will allocate a meta tensor,
        # which cannot be combined with our real CPU (or CUDA) batch.
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = Renderer(("a",)).to(device)
        mel = losses.PhonationMel(24000).to(device)
        window = torch.hann_window(512, device=device)
        controls = torch.zeros(2, 36, 4, device=device)
        controls[..., 1] = 1
        batch = dict(controls=controls, wave=torch.randn(2, 36 * 256, device=device),
                     state=torch.ones(2, 36, device=device), frame_lengths=torch.full((2,), 36, device=device))
        text = torch.randn(2, 32, 192, device=device)
        style = model.style.expand(2, -1)
        # No network access or downloaded mHuBERT weights in the unit test.
        with patch("pizza.train.slm_feature_loss", return_value=(0., None)), torch.device("meta"):
            _, clean, state, real = crop(batch, 32, 256)
            loss, wave, _, _ = reconstruction(model, text, corrupt(clean), clean[..., 0], state,
                                               style, real, mel, window)
        self.assertEqual(wave.device, controls.device)
        self.assertTrue(loss.isfinite())
        loss.backward()
        self.assertTrue(model.style.grad.isfinite().all())
