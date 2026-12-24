"""Pizza v20. Spectral controls inspired by sahilmahendrakar/paradee's
training/scripts/vhead.py (SourceFilterHead2), with v17y irregular phonation.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F


def cycle_phase(hz, depth, rate, seed=0, state=None):
    # Cells span [-.5, .5) nominal cycles around each pulse. Latch the
    # irregularity control on cell entry so a changed frame cannot split a pulse.
    if state is None:
        start = torch.full_like(hz[:, :1], 0.5, dtype=torch.float64)
        prior_cell = torch.full_like(start, -1, dtype=torch.long)
        prior_depth = torch.zeros_like(hz[:, :1])
    else:
        start, prior_cell, prior_depth = state
    increments = hz.double() / rate
    end = start + increments.cumsum(1)
    pos = torch.cat((start, end[:, :-1]), 1)
    cell = pos.long()
    fraction = (pos - cell).float()
    changed = cell != torch.cat((prior_cell, cell[:, :-1]), 1)
    entry = torch.where(changed, torch.arange(1, hz.shape[1] + 1, device=hz.device), 0).cummax(1).values
    strength = torch.cat((prior_depth, depth), 1).gather(1, entry)
    # Independent deterministic period-offset and amplitude variates, keyed by
    # cycle number. Integer arithmetic gives the same sequence across chunks.
    key = (cell + seed) & 0x7FFFFFFF
    mix = ((key ^ (key >> 16)) * 0x45D9F3B) & 0x7FFFFFFF
    mix = ((mix ^ (mix >> 16)) * 0x45D9F3B) & 0x7FFFFFFF
    offset = ((mix & 32767) / 16384.0 - 1.0) * strength
    peak = 0.5 + offset
    before = fraction < peak
    speed = 0.5 / torch.where(before, peak, 1.0 - peak)
    phase = (fraction - peak) * speed
    amplitude = 1.0 + (((mix >> 15) & 32767) / 16384.0 - 1.0) * strength
    return phase, speed, amplitude, (end[:, -1:], cell[:, -1:], strength[:, -1:])


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.temporal = nn.Conv1d(d, d, 7, padding=3, groups=d)
        self.mix = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.GELU(), nn.Linear(3 * d, d))
        self.scale = nn.Parameter(torch.full((d,), 0.01))

    def forward(self, x):
        h = self.temporal(x.transpose(1, 2)).transpose(1, 2)
        return x + self.scale * self.mix(h)


class Grid(nn.Module):
    """Half-hop centred windows. Predict exactly samples/hop frames.
    Zero padding and exact overlap normalization also work for one token.
    """

    def __init__(self, fft, hop, bands):
        super().__init__()
        self.hop, self.fft, self.pad = hop, fft, (fft - hop) // 2
        mel = torch.linspace(0, 12000, fft // 2 + 1).div(700).log1p()
        position = mel[:, None] * ((bands - 1) / mel[-1])
        self.register_buffer("expand", (1 - (position - torch.arange(bands)).abs()).relu().T, persistent=False)
        self.register_buffer("win", torch.hann_window(fft), persistent=False)

    def analyze(self, x):
        frames = F.pad(x, (self.pad, self.pad)).unfold(-1, self.fft, self.hop)
        return torch.fft.rfft(frames * self.win)

    def inverse(self, spectrum):
        frames = torch.fft.irfft(spectrum) * self.win
        count = frames.shape[1]

        def add(x):
            y = F.fold(x.transpose(1, 2), (1, count * self.hop + 2 * self.pad), (1, self.fft), stride=(1, self.hop))
            return y[:, 0, 0, self.pad : -self.pad]

        return add(frames) / add(self.win.square().expand(1, count, -1))


class Paradee(nn.Module):
    def __init__(self, c, dim=160):
        super().__init__()
        self.hop = c.hop
        assert (c.sample_rate, self.hop) == (24000, 256)
        self.main = Grid(512, 128, 80)
        self.burst = Grid(128, 64, 24)
        self.register_buffer("angle", torch.linspace(0, math.pi * 48, 257), persistent=False)
        self.input = nn.Conv1d(c.generator_channels, dim, 7, padding=3)
        self.blocks = nn.Sequential(nn.LayerNorm(dim), *(Block(dim) for _ in range(4)), nn.LayerNorm(dim))
        self.controls = nn.Linear(dim, 2 * 641)
        self.short = nn.Linear(dim, 4 * 24)
        with torch.no_grad():
            a, b = self.initial(1, 1)
            for layer, target in ((self.controls, a), (self.short, b)):
                nn.init.trunc_normal_(layer.weight, std=0.02)
                layer.bias.copy_(target.flatten())
            self.controls.weight[640::641].zero_()  # start with aligned pulses

    def initial(self, B, T):
        a = self.angle.new_zeros(B, 2 * T, 641)
        a[..., :80], a[..., 80:160], a[..., 240:320] = -3.0, 1.0, -6.0
        return a, a.new_full((B, 4 * T, 24), -6.5)

    @torch.no_grad()
    def excitation(self, f0, voicing, x, jitter=None, seed=0):
        with torch.autocast(f0.device.type, enabled=False):

            def up(y):
                return F.interpolate(y[:, None].float(), scale_factor=self.hop, mode="linear", align_corners=False)[
                    :, 0
                ]

            hz = up(f0.float().clamp_min(1).log()).exp()
            depth = (
                torch.zeros_like(hz) if jitter is None else jitter.float().clamp(0, 0.35).repeat_interleave(self.hop, 1)
            )
            phase, speed, amp, _ = cycle_phase(hz, depth, 24000, seed)
            n = (12000 / (hz * speed)).floor().clamp_min(1)
            bank = n * torch.sinc(n * phase) / torch.sinc(phase) * ((n + 1) * phase * math.pi).sin()
            voice = up(voicing).clamp(0, 1)
            # Suppress buzz across unvoiced consonants without irreversibly
            # muting tracker dropouts. Retain a higher floor on jittered creak.
            floor = 0.015 if jitter is None else 0.015 + 0.135 * up((jitter.float() / 0.05).clamp(0, 1))
            harmonic = bank * (2 / n).sqrt() * amp * (floor + (1 - floor) * voice)
            noise = torch.randn_like(hz)
            locked = noise * voice
            p = phase * (2 * math.pi)
            return torch.stack(
                [
                    harmonic,
                    noise,
                    locked * p.cos(),
                    locked * p.sin(),
                    locked * (2 * p).cos(),
                    locked * (2 * p).sin(),
                    torch.randn_like(hz),
                ],
                1,
            )

    def analyze(self, source):
        return self.main.analyze(source[:, :6]), self.burst.analyze(source[:, 6])

    def synthesize(self, a, b, spec, return_parts=False):
        with torch.autocast(a.device.type, enabled=False):
            sources, transient = spec
            params = a.float()[..., :640].unflatten(-1, (8, 80)) @ self.main.expand
            gain, re, im, noise_gain = params[:, :, :4].unbind(2)
            phase = torch.complex(re, im)
            unit = phase / phase.abs().clamp_min(0.01)
            # Bounded ±2 ms all-pass tilt, not a fraction of a creaky period.
            angle = self.angle * a.float()[..., 640:].tanh()
            harmonic = sources[:, 0] * unit * torch.polar(gain.clamp_max(5).exp(), angle)
            noise = sources[:, 1] + (sources[:, 2:] * params[:, :, 4:].transpose(1, 2)).sum(1)
            noise = noise * noise_gain.clamp_max(5).exp()
            if b is not None:
                burst = self.burst.inverse(transient * (b.float() @ self.burst.expand).clamp_max(5).exp())
            if return_parts:
                h = self.main.inverse(harmonic)
                return h, self.main.inverse(noise), burst if b is not None else torch.zeros_like(h)
            main = self.main.inverse(harmonic + noise)
            return main + burst if b is not None else main

    def render(self, x, style, source, delay=None, return_parts=False):
        if delay is not None:
            index = (torch.arange(source.shape[-1], device=x.device) - delay).clamp_min(0)
            source = source[..., index]
            f = delay.float() / self.hop
            x = x * (1 - f) + F.pad(x, (1, 0), mode="replicate")[..., :-1] * f
        h = self.blocks(self.input(x).transpose(1, 2))
        a = self.controls(h).reshape(len(x), -1, 641)
        # Condition the steep phase derivative (up to 151 radians at Nyquist).
        a = torch.cat((a[..., :640], 0.025 * a[..., 640:]), -1)
        b = self.short(h).reshape(len(x), -1, 24)
        result = self.synthesize(a, b, self.analyze(source), return_parts)
        if delay is not None:
            from .styletts import delayed

            result = delayed(result, -delay)
        return result
