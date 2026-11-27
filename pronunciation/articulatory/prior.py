"""A prior on how mouths move, learned from real articulator trajectories.

A small network is trained to remove Gaussian noise from windows of real
trajectories. A fit is then charged for how far it sits from its own denoised
version: little where it moves like the data, more where it jumps, thrashes
or leaves the shapes real mouths take. Nothing about phones or audio enters,
so the direct fit stays free to report what a speaker did.

Trajectories are [frames, channels] at 100 Hz, each channel centred and in
standard deviations of real movement.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

LOW, HIGH = .1, 1.5  # noise levels, in standard deviations of real movement


class Denoiser(nn.Module):
    """Dilated convolutions over time: 0.6 s of context around each frame."""

    def __init__(self, channels, width=128):
        super().__init__()
        self.enter = nn.Conv1d(channels+1, width, 3, padding=1)
        self.blocks = nn.ModuleList(nn.Conv1d(width, width, 3, dilation=d, padding=d) for d in (1, 2, 4, 8)*2)
        self.leave = nn.Conv1d(width, channels, 1)

    def forward(self, noisy, sigma):
        """noisy [batch, frames, channels], sigma [batch] → the clean trajectories."""
        level = sigma.log()[:, None, None].expand(-1, noisy.shape[1], 1)
        h = self.enter(torch.cat((noisy, level), -1).transpose(1, 2))
        for block in self.blocks:
            h = h + block(F.silu(h))
        return noisy - sigma[:, None, None]*self.leave(F.silu(h)).transpose(1, 2)

    def energy(self, x, sigma=None):
        """Squared distance of x [frames, channels] from its denoised self, in units of the noise, per frame.

        The denoiser is held fixed, so the gradient pulls x toward likelier
        trajectories (the score of the noised data density). sigma is drawn
        log-uniformly if not given.
        """
        if sigma is None:
            sigma = torch.empty(1, device=x.device).uniform_(math.log(LOW), math.log(HIGH)).exp()
        with torch.no_grad():
            clean = self((x + sigma*torch.randn_like(x))[None], sigma)[0]
        return ((x-clean)/sigma).square().mean(-1)


def train(trajectories, steps=20000, window=96, batch=256, device='cuda'):
    """Denoiser for a list of [frames, channels] tensors; frames with a NaN are never used."""
    starts = [(i, t) for i, x in enumerate(trajectories) for t in range(0, len(x)-window+1, 8)
              if not x[t:t+window].isnan().any()]
    model = Denoiser(trajectories[0].shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for step in range(steps):
        clean = torch.stack([trajectories[i][t:t+window] for i, t in (starts[k] for k in torch.randint(len(starts), (batch,)))]).to(device)
        sigma = torch.empty(batch, device=device).uniform_(math.log(LOW), math.log(HIGH)).exp()
        loss = ((model(clean + sigma[:, None, None]*torch.randn_like(clean), sigma) - clean)/sigma[:, None, None]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 1000 == 0:
            print('prior', step, round(float(loss.detach()), 4), flush=True)
    return model.eval()


def controls(raw):
    """Raw Maeda fit parameters [..., 8] → six factors in sd scores (±3) and the velum (0..1).

    The larynx is left out: MRI outlines stop above it, so there is no real movement to learn.
    """
    return torch.cat((6*raw[..., :6].sigmoid()-3, raw[..., 7:].sigmoid()), -1)


class Movement(nn.Module):
    """The prior for one clip of Maeda controls.

    state: a trained denoiser (`model`) with the statistics of its data: the
    `centre` and `sd` of each control, and `anatomy_sd`, the spread of
    speakers' mean factors. A speaker's own mean posture is anatomy and
    habit, not movement, so it is fitted with the clip. The larynx, which
    the data does not cover, is held near one height per clip.
    """

    def __init__(self, state):
        super().__init__()
        self.denoiser = Denoiser(len(state['sd']))
        self.denoiser.load_state_dict(state['model'])
        self.denoiser.requires_grad_(False)
        for name in ('centre', 'sd', 'anatomy_sd'):
            self.register_buffer(name, state[name])
        self.anatomy = nn.Parameter(torch.zeros_like(state['anatomy_sd']))

    def standardised(self, raw):
        return (controls(raw) - self.centre - F.pad(self.anatomy*self.anatomy_sd, (0, 1))) / self.sd

    def forward(self, raw):
        return (self.denoiser.energy(self.standardised(raw)).mean() + self.anatomy.square().sum()/raw.numel()
                + (6*raw[:, 6].sigmoid()).var())
