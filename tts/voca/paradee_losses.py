"""Voiced harmonic balance and envelope modulation from Paradee's train_vhead.py."""
import torch
from torch.nn import functional as F


def buzz_losses(wave, real, f0, voiced, hop, rate):
    # Keep the tiny power floors and narrow harmonic masks in float32 under AMP.
    with torch.autocast(wave.device.type, enabled=False):
        def spectrum(audio, size, stride):
            window = torch.hann_window(size, device=audio.device)
            return torch.stft(audio.float(), size, stride, window=window, return_complex=True).abs()

        device = wave.device
        centers = torch.arange(wave.shape[1] // 512 + 1, device=device) * 512
        idx = (centers // hop).clamp_max(f0.shape[1] - 1)
        # A centered 2048-sample window touches eight conditioning hops.
        offsets = torch.arange(-4, 4, device=device)
        support = idx[:, None] + offsets
        steady = voiced[:, support.clamp(0, f0.shape[1]-1)].all(-1) & ((support >= 0) & (support < f0.shape[1])).all(-1)
        freq = torch.arange(1025, device=device) * (rate / 2048)
        ratio = freq[None, :, None] / f0[:, None, idx].clamp_min(60)
        distance = (ratio - ratio.round()).abs()
        bands = torch.stack([(freq >= b*1000) & (freq < (b+1)*1000) for b in range(1, 9)]).float()

        def balance(audio):
            power = spectrum(audio, 2048, 512).square()
            harmonic = bands @ (power * (distance < .15))
            between = bands @ (power * (distance > .35))
            return (harmonic + 1e-8).log() - (between + 1e-8).log()

        harmonic = ((balance(wave) - balance(real)).abs() * steady[:, None]).sum() / (8 * steady.sum()).clamp_min(1)

        # Use the same frame-centered, log-linear F0 interpolation as v16's source.
        hz = F.interpolate(f0.log()[:, None], scale_factor=hop, mode="linear")[:, 0].exp()
        phase = F.pad(hz.cumsum(1)[:, 15::16] * (2 * torch.pi / rate), (1, 0))
        carriers = torch.stack((phase.cos(), phase.sin(), (2*phase).cos(), (2*phase).sin()), 1)
        keep = F.pad(voiced.repeat_interleave(hop//16, dim=1), (0, 1)).float()
        pool = lambda x: F.avg_pool1d(x, 75, 37)
        full = (F.max_pool1d(F.pad(1 - keep[:, None], (2, 2), value=1.), 79, 37) == 0)[:, :, None]

        def modulation(audio):
            mag = spectrum(audio, 64, 16)
            envelope = torch.stack([mag[:, lo:hi].sum(1) for lo, hi in ((4,8),(8,12),(12,16),(16,21),(21,29))], 1)
            coeff = pool((envelope[:, :, None] * carriers[:, None]).flatten(1, 2)).unflatten(1, (5, 4))
            return 2 * coeff / pool(envelope)[:, :, None].clamp_min(1e-5)

        mod = ((modulation(wave) - modulation(real)).abs() * full).sum() / (20 * full.sum()).clamp_min(1)
        return harmonic, mod
