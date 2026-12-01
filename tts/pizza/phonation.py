import hashlib
import numpy as np
import torch
from torch.nn import functional as F
from pizza.losses import MelConvergenceLoss, magnitude
from pizza.data import AnnotatedDataset


class LabelledDataset(AnnotatedDataset):
    def __init__(self, manifest, config, labels):
        super().__init__(manifest, config)
        self.labels = labels
        identity = hashlib.sha256(self.fingerprint.encode())
        for row in self.rows:
            identity.update(hashlib.sha256((labels / row["path"]).with_suffix(".npz").read_bytes()).digest())
        self.fingerprint = identity.hexdigest()

    def load_item(self, index):
        item = super().load_item(index)
        with np.load((self.labels / self.rows[index]["path"]).with_suffix(".npz")) as side:
            state = torch.from_numpy(side["state"])
            item["prosody"] = torch.cat((item["prosody"], torch.from_numpy(side["jitter"])[:, None]), 1)
            item["prosody"][:, 0] = torch.from_numpy(side["pitch"])
            item["prosody"][:, 1] = torch.from_numpy(side["voice"])
        # Reuse the trainer's frame mask slot. The frozen predictor has no loss.
        item["pitch_trusted"] = state
        return item


class PhonationMel(MelConvergenceLoss):
    def forward(self, predicted, target, state):
        uncertain = (state >= 3).float()
        total = 0.0
        for fft, hop, width in self.resolutions:
            window, bank = getattr(self, f"window_{fft}"), getattr(self, f"filters_{fft}")
            spectra = [bank @ magnitude(w, fft, hop, window).square() for w in (predicted, target)]
            # Blend by overlap with the actual analysis window.
            kernel = window.square()[None, None]
            weight = (
                F.conv1d(uncertain.repeat_interleave(256, 1)[:, None], kernel, stride=hop, padding=fft // 2)
                / kernel.sum()
            )
            fine = [(x.clamp_min(0).add(1e-5).log() + 4) / 4 for x in spectra]
            coarse = [(x.unflatten(1, (8, 16)).mean(2).clamp_min(0).add(1e-5).log() + 4) / 4 for x in spectra]
            error = (fine[0] - fine[1]).abs().mean(1) * (1 - 0.85 * weight[:, 0])
            error += (coarse[0] - coarse[1]).abs().mean(1) * (0.85 * weight[:, 0])
            total += error.mean() / fine[1].abs().mean().clamp_min(1e-5)
        return total / len(self.resolutions)
