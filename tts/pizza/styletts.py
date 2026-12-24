"""StyleTTS 2's style-conditioned blocks and waveform decoder. See LICENSE-styletts2."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm


class AdaIN1d(nn.Module):
    def __init__(self, style_dim, channels):
        super().__init__()
        self.norm = nn.InstanceNorm1d(channels, affine=False)
        self.fc = nn.Linear(style_dim, channels * 2)

    def forward(self, x, s):
        gamma, beta = self.fc(s)[..., None].chunk(2, dim=1)
        return (1 + gamma) * self.norm(x) + beta


class StyleModulation(nn.Module):
    def __init__(self, style_dim, channels):
        super().__init__()
        self.fc = nn.Linear(style_dim, 2 * channels)

    def forward(self, x, style):
        scale, bias = self.fc(style)[..., None].chunk(2, dim=1)
        return x * (1 + scale) + bias


class AdainResBlk1d(nn.Module):
    """StyleTTS 2's decoder / F0 / energy block (without its x2 upsampling option). The decoder's version has no
    weight or instance normalization."""

    def __init__(self, dim_in, dim_out, style_dim, dropout=0.0, *, decoder=False):
        super().__init__()
        conv = nn.Conv1d if decoder else lambda *args, **kw: weight_norm(nn.Conv1d(*args, **kw))
        modulation = StyleModulation if decoder else AdaIN1d
        self.conv1 = conv(dim_in, dim_out, 3, 1, 1)
        self.conv2 = conv(dim_out, dim_out, 3, 1, 1)
        self.norm1, self.norm2 = modulation(style_dim, dim_in), modulation(style_dim, dim_out)
        self.conv1x1 = conv(dim_in, dim_out, 1, 1, 0, bias=False) if dim_in != dim_out else None
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, s):
        y = self.conv1(self.dropout(F.leaky_relu(self.norm1(x, s), 0.2)))
        y = self.conv2(self.dropout(F.leaky_relu(self.norm2(y, s), 0.2)))
        return (y + (x if self.conv1x1 is None else self.conv1x1(x))) * math.sqrt(0.5)


def delayed(wave, delay):
    """wave [B, S] moved ``delay`` samples later (earlier if negative; a [1] tensor), the edge sample repeated."""
    index = (torch.arange(wave.shape[-1], device=wave.device) - delay).clamp(0, wave.shape[-1] - 1)
    return wave[:, index]


class Decoder(nn.Module):
    """StyleTTS 2's AdaIN decoder: text features with F0 and energy, re-injected before every block."""

    def __init__(self, c, generator=None):
        super().__init__()
        h, s = c.decoder_channels, c.style_dim
        self.encode = AdainResBlk1d(c.channels + 2, h, s, decoder=True)
        self.decode = nn.ModuleList([AdainResBlk1d(h + 2 + 64, h, s, decoder=True) for _ in range(3)] + [AdainResBlk1d(h + 2 + 64, c.generator_channels, s, decoder=True)])
        self.F0_conv = nn.Conv1d(1, 1, 3, padding=1)
        self.N_conv = nn.Conv1d(1, 1, 3, padding=1)
        self.asr_res = nn.Conv1d(c.channels, 64, 1)
        if generator is None:
            from .wavehax import Wavehax
            generator = Wavehax(c)
        self.generator = generator

    def features(self, text, condition, style):
        """text [B, F, C], condition [B, F, 3] (log pitch, voiced, energy) -> generator input [B, G, F]."""
        f0 = self.F0_conv((torch.exp(condition[..., 0]) * condition[..., 1])[:, None])
        n = self.N_conv(condition[:, None, :, 2])
        asr = text.transpose(1, 2)
        x = self.encode(torch.cat((asr, f0, n), dim=1), style)
        residual = self.asr_res(asr)
        for block in self.decode:
            x = block(torch.cat((x, residual, f0, n), dim=1), style)
        return x
