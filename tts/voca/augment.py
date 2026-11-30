"""Brief conditioning errors during training. The target and clean pitch stay intact."""

import math

import torch


def corrupt(control):
    batch, frames, _ = control.shape
    device = control.device

    def uniform():
        return torch.rand(batch, 1, device=device)

    # Prefer voiced material for pitch errors while retaining onset/offset examples.
    voice = control[..., 1]
    start = torch.multinomial(0.15 + voice, 1)
    width = torch.randint(2, 8, (batch, 1), device=device)
    index = torch.arange(frames, device=device)
    mask = (uniform() < 0.35) & (index >= start) & (index < start + width)
    kind = torch.randint(5, (batch, 1), device=device)
    pitch = control[..., 0]
    sign = torch.where(uniform() < 0.5, -1.0, 1.0)
    offset = torch.where(kind == 1, (2 + uniform() * 3) / 12, 1.0) * sign * math.log(2)
    changed = torch.where(
        mask & ((kind == 1) | (kind == 2)),
        (pitch + offset).clamp(math.log(25 / 200), math.log(1000 / 200)),
        pitch,
    )
    changed = torch.where(
        mask & ((kind == 3) | (kind == 4)), pitch.gather(1, start), changed
    )
    mixed = torch.where(mask & (kind == 0), 1 - voice, voice)
    mixed = torch.where(mask & (kind == 4), 0.5, mixed)
    return torch.stack((changed, mixed, control[..., 2], control[..., 3]), -1)
