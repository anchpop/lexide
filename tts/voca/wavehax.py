"""Wavehax v1 complex STFT head, adapted from chomeyama/wavehax (LICENSE-wavehax)."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .styletts import SourceModule, delayed


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.depthwise = nn.Conv2d(32, 32, 7, padding=3, padding_mode="reflect", groups=32, bias=False)
        self.norm = nn.GroupNorm(1, 32, eps=1e-6)
        self.expand = nn.Conv2d(32, 64, 1)
        self.contract = nn.Conv2d(64, 32, 1)
        self.scale = nn.Parameter(torch.full((1, 32, 1, 1), 1 / 8))

    def forward(self, x):
        y = self.norm(self.depthwise(x))
        y = self.contract(self.expand(y).relu())
        return x + y * self.scale.to(y.dtype)


class Wavehax(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.rate, self.hop, self.fft = c.sample_rate, c.generator_hop, c.generator_fft
        self.register_buffer("window", torch.hann_window(self.fft), persistent=False)
        self.prior = nn.Conv1d(257, 257, 7, padding=3, padding_mode="reflect")
        self.condition = nn.Conv1d(c.generator_channels, 257, 7, padding=3, padding_mode="reflect")
        self.head = nn.Sequential(nn.Conv2d(5, 32, 1, bias=False), nn.GroupNorm(1, 32, eps=1e-6),
                                  *(Block() for _ in range(8)), nn.GroupNorm(1, 32, eps=1e-6), nn.Conv2d(32, 2, 1))
        if c.style_generator != "wavehax":
            self.head[0] = nn.Conv2d(5, 32, 1)
            self.head[1] = self.head[-2] = nn.Identity()
            for block in self.head[2:-2]:
                block.norm = nn.Identity()
        self.packed = c.style_generator == "wavehax_pack4_fixed"
        if self.packed:
            from .pack4 import SplitHead
            self.head = SplitHead(self.head)
        self.head.to(memory_format=torch.channels_last)
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d)):
                nn.init.trunc_normal_(m.weight, std=.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        self.register_buffer("noise_bands", SourceModule.filterbank(self.rate), persistent=False)
        self.source_gains = nn.Conv1d(c.generator_channels + 1, 1 + len(self.noise_bands), 3, padding=1)
        nn.init.zeros_(self.source_gains.weight)
        nn.init.zeros_(self.source_gains.bias)
        with torch.no_grad():
            self.source_gains.weight[0, -1, 1] = 1
            self.source_gains.weight[1:, -1, 1] = math.log(.1)

    def interpolated_gains(self, x, voicing):
        gains = self.source_gains(torch.cat((x.float(), voicing.float()[:, None]), dim=1))
        if self.packed:
            floor = .2 * voicing.float()[:, None]
            periodic = floor + F.softplus(gains[:, :1] - floor, beta=16)
            gains = torch.cat((periodic, gains[:, 1:]), dim=1)
        return F.interpolate(gains, scale_factor=self.hop, mode="linear")

    def excitation(self, f0, voicing, x, jitter=None, seed=0):
        if jitter is not None:
            return self.excitation_chunk(f0,voicing,x,jitter,seed=seed)[0]
        # Continuous log-F0 through unvoiced frames, with soft frame-centred voicing.
        with torch.autocast(x.device.type, enabled=False):
            hz = F.interpolate(f0.float().clamp_min(1).log()[:, None], scale_factor=self.hop, mode="linear")[:, 0].exp()
            increment = (hz / self.rate).reshape(*f0.shape, self.hop)
            advance = increment.sum(-1).remainder(1)
            starts = (advance.cumsum(-1) - advance).remainder(1)
            cycles = (starts[..., None] + increment.cumsum(-1) - increment).flatten(1).remainder(1)
            half_phase = (cycles - cycles.round()) * math.pi
            n = (self.rate / (2 * hz)).floor().clamp_min(1)
            # sin(n*u) sin((n+1)*u) / sin(u), with the removable singularity handled by sinc.
            harmonic = n * torch.sinc(n * half_phase / math.pi) / torch.sinc(half_phase / math.pi) * ((n+1)*half_phase).sin()
            gains = self.interpolated_gains(x, voicing)
            noise = F.conv1d(torch.randn_like(hz[:, None]), self.noise_bands, padding=SourceModule.TAPS // 2)
            return torch.tanh(.1 * (2 / n).sqrt() * gains[:, 0] * harmonic
                              + .02 * (gains[:, 1:].exp() * noise).sum(1))

    def excitation_chunk(self, f0, voicing, x, jitter, seed=0, state=None, white=None, lo=0, hi=None):
        """Emit [lo, hi) frames and return oscillator state for the next chunk.

        Supply two context frames on each available side for gain interpolation,
        and the corresponding white-noise samples from a continuous seeded stream.
        Utterance edges use the ordinary whole-source padding.
        """
        from v17y.source import cycle_phase
        samples = slice(lo*self.hop, hi*self.hop if hi is not None else None)
        with torch.autocast(x.device.type, enabled=False):
            log_hz = f0.float().clamp_min(1).log()[:, None]
            hz = F.interpolate(log_hz,scale_factor=self.hop,mode="linear")[:,0].exp()
            if white is None:
                white = torch.randn_like(hz[:,None])
            noise = F.conv1d(white,self.noise_bands,padding=SourceModule.TAPS//2)[...,samples]
            hz = hz[:,samples]
            depth = jitter[:,lo:hi].float().clamp(0,.35).repeat_interleave(self.hop,1)
            phase,speed,amp,state = cycle_phase(hz,depth,self.rate,seed,state)
            n = (self.rate/(2*hz*speed)).floor().clamp_min(1)
            harmonic = n*torch.sinc(n*phase)/torch.sinc(phase)*((n+1)*phase*math.pi).sin()
            gains = self.interpolated_gains(x,voicing)[...,samples]
            source = .1*(2/n).sqrt()*gains[:,0]*harmonic*amp + .02*(gains[:,1:].exp()*noise).sum(1)
        return source, state

    def render(self, x, style, source, delay=None):
        if delay is not None:
            source = delayed(source, delay)
            frac = delay.float() / self.hop
            x = (1-frac)*x + frac*F.pad(x, (1, 0), mode="replicate")[..., :-1]
        pad = self.hop // 2
        with torch.autocast(x.device.type, enabled=False):
            spec = torch.stft(F.pad(source.float(), (pad, pad)), self.fft, self.hop, window=self.window,
                              center=False, return_complex=True)
        real, imag = spec.real, spec.imag
        # Reflect padding needs at least four frames, including for single-phone inference.
        extra = max(0, 4 - x.size(-1))
        if extra:
            x, real, imag = (F.pad(t, (0, extra), mode="replicate") for t in (x, real, imag))
        planes = torch.stack((real, imag, self.prior(real), self.prior(imag), self.condition(x)), dim=1)
        output = self.head(planes.contiguous(memory_format=torch.channels_last))[..., :spec.size(-1)].float()
        with torch.autocast(x.device.type, enabled=False):
            frames = torch.fft.irfft(torch.complex(output[:, 0], output[:, 1]), dim=1) * self.window[:, None]
            # Exactly two overlapping half-windows, including one-sided boundary envelopes.
            def overlap(frames):
                return F.pad(frames[:, :self.hop], (0, 1)) + F.pad(frames[:, self.hop:], (1, 0))
            samples = overlap(frames).transpose(1, 2).flatten(1)[:, pad:-pad]
            env = overlap(self.window.square()[None, :, None].expand(1, -1, frames.size(-1))).transpose(1, 2).flatten(1)[:, pad:-pad]
            wave = samples / env
        return wave if delay is None else delayed(wave, -delay)
