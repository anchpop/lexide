"""Wavehax v1 complex STFT head, adapted from chomeyama/wavehax (LICENSE-wavehax)."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .styletts import delayed
from .source import cycle_phase
from .pack4 import SplitHead


def sinc(x):
    if torch.onnx.is_in_onnx_export():
        radians = x * torch.pi
        zero = radians == 0
        return torch.where(zero, 1., radians.sin() / torch.where(zero, 1., radians))
    return torch.sinc(x)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.depthwise = nn.Conv2d(32, 32, 7, padding=3, padding_mode="reflect", groups=32, bias=False)
        self.expand = nn.Conv2d(32, 64, 1)
        self.contract = nn.Conv2d(64, 32, 1)
        self.scale = nn.Parameter(torch.full((1, 32, 1, 1), 1 / 8))

    def forward(self, x):
        y = self.depthwise(x)
        y = self.contract(self.expand(y).relu())
        return x + y * self.scale.to(y.dtype)


class Wavehax(nn.Module):
    BAND_EDGES = (1500, 3000, 6000)     # Hz
    TAPS = 65

    @classmethod
    def filterbank(cls, sample_rate):
        """Band-pass filters [bands, 1, TAPS] (differences of windowed-sinc low-passes) that add up to an impulse."""
        n = torch.arange(cls.TAPS, dtype=torch.float64) - cls.TAPS // 2
        window = torch.hamming_window(cls.TAPS, periodic=False, dtype=torch.float64)
        low = [torch.sinc(2 * edge / sample_rate * n) * window for edge in cls.BAND_EDGES]
        low = torch.stack([torch.zeros_like(n), *(h / h.sum() for h in low), (n == 0).double()])
        return low.diff(dim=0).float()[:, None]

    def __init__(self, c):
        super().__init__()
        self.rate, self.hop, self.fft = c.sample_rate, c.hop, 2 * c.hop
        self.register_buffer("window", torch.hann_window(self.fft), persistent=False)
        self.prior = nn.Conv1d(257, 257, 7, padding=3, padding_mode="reflect")
        self.condition = nn.Conv1d(c.generator_channels, 257, 7, padding=3, padding_mode="reflect")
        low = nn.Sequential(nn.Conv2d(5, 32, 1), nn.Identity(), *(Block() for _ in range(8)),
                            nn.Identity(), nn.Conv2d(32, 2, 1))
        self.head = SplitHead(low)
        self.head.to(memory_format=torch.channels_last)
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d)):
                nn.init.trunc_normal_(m.weight, std=.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        self.register_buffer("noise_bands", self.filterbank(self.rate), persistent=False)
        self.source_gains = nn.Conv1d(c.generator_channels + 1, 1 + len(self.noise_bands), 3, padding=1)
        nn.init.zeros_(self.source_gains.weight)
        nn.init.zeros_(self.source_gains.bias)
        with torch.no_grad():
            self.source_gains.weight[0, -1, 1] = 1
            self.source_gains.weight[1:, -1, 1] = math.log(.1)

    def interpolated_gains(self, x, voicing):
        gains = self.source_gains(torch.cat((x.float(), voicing.float()[:, None]), dim=1))
        floor = .2 * voicing.float()[:, None]
        periodic = floor + F.softplus(gains[:, :1] - floor, beta=16)
        gains = torch.cat((periodic, gains[:, 1:]), dim=1)
        return F.interpolate(gains, scale_factor=self.hop, mode="linear")

    def excitation(self, f0, voicing, x, jitter=None, seed=0, white=None):
        return self.excitation_chunk(f0, voicing, x, jitter, seed=seed, white=white)[0]

    def excitation_chunk(self, f0, voicing, x, jitter, seed=0, state=None, white=None, lo=0, hi=None):
        """Emit [lo, hi) frames and return oscillator state for the next chunk.

        Supply two context frames on each available side for gain interpolation,
        and the corresponding white-noise samples from a continuous seeded stream.
        Utterance edges use the ordinary whole-source padding.
        """
        samples = slice(lo*self.hop, hi*self.hop if hi is not None else None)
        with torch.autocast(x.device.type, enabled=False):
            log_hz = f0.float().clamp_min(1).log()[:, None]
            hz = F.interpolate(log_hz,scale_factor=self.hop,mode="linear")[:,0].exp()
            if white is None:
                white = torch.randn_like(hz[:,None])
            noise = F.conv1d(white,self.noise_bands,padding=self.TAPS//2)[...,samples]
            hz = hz[:,samples]
            depth = None if jitter is None else jitter[:,lo:hi].float().clamp(0,.35).repeat_interleave(self.hop,1)
            phase,speed,amp,state = cycle_phase(hz,depth,self.rate,seed,state)
            n = (self.rate/(2*hz*speed)).floor().clamp_min(1)
            harmonic = n*sinc(n*phase)/sinc(phase)*((n+1)*phase*math.pi).sin()
            gains = self.interpolated_gains(x,voicing)[...,samples]
            source = .1*(2/n).sqrt()*gains[:,0]*harmonic*amp + .02*(gains[:,1:].exp()*noise).sum(1)
        return source, state

    def coefficients(self, x, real, imag):
        # Reflect padding needs four frames. Keep the extent dynamic in exported graphs.
        frames = x.shape[-1]
        if torch.onnx.is_in_onnx_export():
            index = torch.arange(torch.as_tensor(frames).clamp_min(4)).clamp_max(frames - 1)
            x, real, imag = (v.index_select(-1, index) for v in (x, real, imag))
        elif frames < 4:
            x, real, imag = (F.pad(v, (0, 4 - frames), mode="replicate") for v in (x, real, imag))
        planes = torch.stack((real, imag, self.prior(real), self.prior(imag), self.condition(x)), dim=1)
        return self.head(planes.contiguous(memory_format=torch.channels_last))[..., :frames].float()

    def render(self, x, style, source, delay=None):
        if delay is not None:
            source = delayed(source, delay)
            frac = delay.float() / self.hop
            x = (1-frac)*x + frac*F.pad(x, (1, 0), mode="replicate")[..., :-1]
        pad = self.hop // 2
        with torch.autocast(x.device.type, enabled=False):
            spec = torch.stft(F.pad(source.float(), (pad, pad)), self.fft, self.hop, window=self.window,
                              center=False, return_complex=True)
        output = self.coefficients(x, spec.real, spec.imag)
        with torch.autocast(x.device.type, enabled=False):
            frames = torch.fft.irfft(torch.complex(output[:, 0], output[:, 1]), dim=1) * self.window[:, None]
            # Exactly two overlapping half-windows, including one-sided boundary envelopes.
            def overlap(frames):
                return F.pad(frames[:, :self.hop], (0, 1)) + F.pad(frames[:, self.hop:], (1, 0))
            samples = overlap(frames).transpose(1, 2).flatten(1)[:, pad:-pad]
            env = overlap(self.window.square()[None, :, None].expand(1, -1, frames.size(-1))).transpose(1, 2).flatten(1)[:, pad:-pad]
            wave = samples / env
        return wave if delay is None else delayed(wave, -delay)
