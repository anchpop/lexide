"""Reconstruction losses and StyleTTS 2's critics for the decoder."""

import functools
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm


def magnitude(wave, fft, hop, window):
    spectrum = torch.stft(wave.float(), fft, hop, window=window, center=True, pad_mode="constant", return_complex=True)
    # sqrt(re^2 + im^2 + eps): finite gradient at exact zeros (padding, silence).
    return torch.view_as_real(spectrum).square().sum(-1).add(1e-9).sqrt()


def mel_filterbank(sample_rate, fft, n_mels):
    """Slaney-scale triangular filters with area normalisation, [n_mels, bins]."""
    step, knee, slope = 200.0 / 3, 1000.0, math.log(6.4) / 27

    def to_hz(mel):
        return torch.where(mel < knee / step, mel * step, knee * torch.exp((mel - knee / step) * slope))
    top = knee / step + math.log(sample_rate / 2 / knee) / slope if sample_rate / 2 > knee else sample_rate / 2 / step
    points = to_hz(torch.linspace(0, top, n_mels + 2, dtype=torch.float64))
    bins = torch.linspace(0, sample_rate / 2, fft // 2 + 1, dtype=torch.float64)
    rising = (bins[None] - points[:-2, None]) / (points[1:-1] - points[:-2])[:, None]
    falling = (points[2:, None] - bins[None]) / (points[2:] - points[1:-1])[:, None]
    weights = torch.minimum(rising, falling).clamp_min(0) * (2.0 / (points[2:] - points[:-2]))[:, None]
    return weights.float()


class MelConvergenceLoss(nn.Module):
    """StyleTTS 2's ``MultiResolutionSTFTLoss``: spectral convergence
    ||Y - X||_1 / ||Y||_1 of normalized log-mel spectrograms at three
    resolutions. (Their torchaudio MelSpectrogram, 128 HTK mels, is replaced by
    the Slaney filterbank above.)"""

    def __init__(self, sample_rate, resolutions=((1024, 120, 600), (2048, 240, 1200), (512, 50, 240)), mels=128):
        super().__init__()
        self.resolutions = resolutions
        for fft, _, window in resolutions:
            self.register_buffer(f"window_{fft}", F.pad(torch.hann_window(window), ((fft - window) // 2, (fft - window + 1) // 2)), persistent=False)
            self.register_buffer(f"filters_{fft}", mel_filterbank(sample_rate, fft, mels), persistent=False)

    def forward(self, predicted, target):
        total = 0.0
        for fft, hop, _ in self.resolutions:
            window, filters = getattr(self, f"window_{fft}"), getattr(self, f"filters_{fft}")
            x, y = ((torch.log(1e-5 + filters @ magnitude(wave, fft, hop, window).square()) + 4) / 4 for wave in (predicted, target))
            total = total + (y - x).abs().sum() / y.abs().sum()
        return total / len(self.resolutions)


class DiscriminatorP(nn.Module):
    """HiFi-GAN period discriminator, StyleTTS 2 sizes."""

    def __init__(self, period, kernel=5, stride=3):
        super().__init__()
        self.period = period
        channels = (1, 32, 128, 512, 1024)
        self.convs = nn.ModuleList([weight_norm(nn.Conv2d(a, b, (kernel, 1), (stride, 1), padding=(2, 0))) for a, b in zip(channels, channels[1:])]
                                   + [weight_norm(nn.Conv2d(1024, 1024, (kernel, 1), 1, padding=(2, 0)))])
        self.conv_post = weight_norm(nn.Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, wave):
        x = F.pad(wave[:, None], (0, (-wave.shape[-1]) % self.period), "reflect")
        x = x.view(x.shape[0], 1, -1, self.period)
        features = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            features.append(x)
        x = self.conv_post(x)
        features.append(x)
        return x.flatten(1), features


class SpecDiscriminator(nn.Module):
    """StyleTTS 2's linear-spectrogram discriminator (one resolution of the MRD)."""

    def __init__(self, fft, hop, window):
        super().__init__()
        self.fft, self.hop = fft, hop
        self.register_buffer("window", F.pad(torch.hann_window(window), ((fft - window) // 2, (fft - window + 1) // 2)), persistent=False)
        self.discriminators = nn.ModuleList([
            weight_norm(nn.Conv2d(1, 32, (3, 9), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, (3, 3), padding=(1, 1))),
        ])
        self.out = weight_norm(nn.Conv2d(32, 1, 3, 1, 1))

    def forward(self, wave):
        x = magnitude(wave, self.fft, self.hop, self.window).transpose(1, 2)[:, None]   # [B, 1, frames, bins]
        features = []
        for conv in self.discriminators:
            x = F.leaky_relu(conv(x), 0.1)
            features.append(x)
        x = self.out(x)
        features.append(x)
        return x.flatten(1), features


class SpeechModelDiscriminator(nn.Module):
    """StyleTTS 2's SLM critic head over all hidden states of a frozen speech model (``speech_model``)."""

    def __init__(self, hidden=768, layers=13, channels=64):
        super().__init__()
        self.pre = weight_norm(nn.Conv1d(hidden * layers, channels, 1))
        self.convs = nn.ModuleList([weight_norm(nn.Conv1d(channels, channels * 2, 5, padding=2)),
                                    weight_norm(nn.Conv1d(channels * 2, channels * 4, 5, padding=2)),
                                    weight_norm(nn.Conv1d(channels * 4, channels * 4, 5, padding=2))])
        self.conv_post = weight_norm(nn.Conv1d(channels * 4, 1, 3, padding=1))

    def forward(self, states):
        """All hidden states [B, 13, frames, 768] -> per-frame scores."""
        x = self.pre(states.transpose(-1, -2).flatten(1, 2))
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
        return self.conv_post(x).flatten(1)


@functools.cache
def speech_model(device):
    """Frozen mHuBERT-147 (utter-project; StyleTTS 2 uses WavLM-base-plus, which is trained on English only; this
    covers yap's languages), loaded once per device. Kept outside every module so it is in no state dict,
    checkpoint or optimizer. 768-wide, 12 layers, as WavLM-base-plus."""
    from transformers import AutoModel
    return AutoModel.from_pretrained("utter-project/mHuBERT-147").to(device).eval().requires_grad_(False)


def resample(wave, source, target):
    """Band-limited resampling by truncating (or zero-padding) the spectrum; differentiable."""
    size = wave.shape[-1] * target // source
    return torch.fft.irfft(torch.fft.rfft(wave.float())[..., :size // 2 + 1], size) * (size / wave.shape[-1])


def slm_states(wave, sample_rate):
    """All 13 hidden states of 24 kHz audio, as [B, 13, frames, 768]."""
    wave = resample(wave, sample_rate, 16000)
    wave = (wave - wave.mean(-1, keepdim=True)) / (wave.var(-1, keepdim=True, unbiased=False) + 1e-7).sqrt()     # as mHuBERT's feature extractor
    states = speech_model(wave.device)(input_values=wave, output_hidden_states=True).hidden_states
    return torch.stack(states, dim=1)


def slm_feature_loss(predicted, target, sample_rate):
    """StyleTTS 2's ``WavLMLoss.forward``: L1 between the speech model's layers of recording
    and output. Also returns both states: the model is frozen, so the critics reuse
    them instead of running it again on the same audio (same values, same gradient)."""
    with torch.no_grad():
        real = slm_states(target, sample_rate)
    fake = slm_states(predicted, sample_rate)
    return (real - fake).abs().mean((0, 2, 3)).sum(), {"real": real, "fake": fake}


def relativistic_loss(real, fake):
    """StyleTTS 2's truncated pointwise relativistic LS loss (TPRLS); the generator
    side calls it with the arguments swapped."""
    total = 0.0
    for r, f in zip(real, fake):
        # The median is a constant here (StyleTTS 2 differentiates it, which puts most of the gradient on the one
        # score it picks: 91% on 1% of the samples on one clip, Codex).
        median = torch.median(r - f).detach()
        below = (r < f + median).float()   # a masked mean, not boolean indexing: no GPU wait
        spread = ((((r - f) - median).square()) * below).sum() / below.sum().clamp_min(1)
        total = total + 0.04 - F.relu(0.04 - spread)
    return total


class StyleCritics(nn.Module):
    """StyleTTS 2's critics: multi-period (2, 3, 5, 7, 11), multi-resolution
    spectrogram, and the speech-model head. LSGAN with TPRLS and feature matching."""

    def __init__(self, sample_rate):
        super().__init__()
        self.sample_rate = sample_rate
        self.mpd = nn.ModuleList(DiscriminatorP(p) for p in (2, 3, 5, 7, 11))
        self.mrd = nn.ModuleList(SpecDiscriminator(*r) for r in ((1024, 120, 600), (2048, 240, 1200), (512, 50, 240)))
        self.wd = SpeechModelDiscriminator()

    def outputs(self, wave):
        return [critic(wave) for critic in (*self.mpd, *self.mrd)]

    def waveform_critics(self):
        return (*self.mpd, *self.mrd)

    def joint_backward(self, real, fake, scale, matching_weight):
        """The waveform critics' weight gradients (left in ``.grad``) and the generator's gradient at ``fake``, a leaf,
        from one forward of each critic: the generator learns from the critics as they were before this step's
        update. One critic at a time, so only one's activations are alive. ``scale``: the generator's adversarial
        weight, on MPD + MRD adversarial with TPRLS + ``matching_weight`` x feature matching (StyleTTS 2 adds the
        speech-model term separately). Returns (critic loss, adversarial, matching, gradient at ``fake``)."""
        loss = adversarial = matching = 0.0
        gradient = torch.zeros_like(fake)
        for critic in self.waveform_critics():
            (real_score, real_features), (fake_score, fake_features) = critic(real), critic(fake)
            judged = (1 - real_score).square().mean() + fake_score.square().mean() + relativistic_loss([real_score], [fake_score])
            parameters = list(critic.parameters())
            for parameter, grad in zip(parameters, torch.autograd.grad(judged, parameters, retain_graph=True)):
                parameter.grad = grad
            match = sum((a.detach() - b).abs().mean() for a, b in zip(real_features, fake_features))
            fooled = (1 - fake_score).square().mean() + relativistic_loss([fake_score], [real_score.detach()])
            gradient = gradient + torch.autograd.grad(scale * (fooled + matching_weight * match), fake)[0]
            loss, adversarial, matching = loss + judged.detach(), adversarial + fooled.detach(), matching + match.detach()
        return loss, adversarial, matching, gradient

    def head_backward(self, slm):
        """The speech-model head's own update, from the states {"real", "fake"} of these clips (StyleTTS 2 does it every 10th step)."""
        loss = (1 - self.wd(slm["real"])).square().mean() + self.wd(slm["fake"].detach()).square().mean()
        loss.backward()
        return loss.detach()


class PhonationMel(MelConvergenceLoss):
    """``MelConvergenceLoss`` that compares only the coarse spectral envelope (eight-band groups) where the frame's
    ``pizza.labels`` state is creak or unknown, blended by overlap with each analysis window."""

    def forward(self, predicted, target, state):
        uncertain = (state >= 3).float()
        total = 0.0
        for fft, hop, width in self.resolutions:
            window, bank = getattr(self, f"window_{fft}"), getattr(self, f"filters_{fft}")
            spectra = [bank @ magnitude(w, fft, hop, window).square() for w in (predicted, target)]
            kernel = window.square()[None, None]
            weight = F.conv1d(uncertain.repeat_interleave(256, 1)[:, None], kernel, stride=hop, padding=fft // 2) / kernel.sum()
            fine = [(x.clamp_min(0).add(1e-5).log() + 4) / 4 for x in spectra]
            coarse = [(x.unflatten(1, (8, 16)).mean(2).clamp_min(0).add(1e-5).log() + 4) / 4 for x in spectra]
            error = (fine[0] - fine[1]).abs().mean(1) * (1 - 0.85 * weight[:, 0])
            error += (coarse[0] - coarse[1]).abs().mean(1) * (0.85 * weight[:, 0])
            total += error.mean() / fine[1].abs().mean().clamp_min(1e-5)
        return total / len(self.resolutions)


def grid_consistency(rate, window, generator, wave, features, style, source, voiced, bands=((1000., 4500.),)):
    """The generator's sensitivity to its own output grid, as a loss (Codex, round 5). The first
    two utterances are rendered again from the same excitation and input, delayed by
    a random fraction of the generator's hop, and the delay undone (``Wavehax.render``). A
    voice renders the same either way; images of it around the synthesis frame rate
    move with the grid. Their difference's energy in 1–4.5 kHz over voiced frames, relative to the band's energy."""
    k = min(2, len(wave))
    delay = torch.randint(1, generator.hop, (1,), device=wave.device)
    shifted = generator.render(features[:k], style[:k], source[:k], delay)
    with torch.autocast(wave.device.type, enabled=False):
        a, b = (torch.stft(w.float(), 512, 128, window=window, return_complex=True) for w in (wave[:k], shifted))
    # STFT frames (every 128 samples) over voiced acoustic frames (256), the crop's edge frames left out.
    frame = (torch.arange(a.shape[-1], device=wave.device) // 2).clamp(max=voiced.shape[1] - 1)
    weight = voiced[:k, frame] * F.pad(torch.ones(a.shape[-1] - 4, device=wave.device), (2, 2))

    def relative(lo, hi):
        bins = slice(math.ceil(lo * 512 / rate), math.ceil(hi * 512 / rate))
        power = (a[:, bins].abs().square() * weight[:, None]).sum()
        return ((a[:, bins] - b[:, bins]).abs().square() * weight[:, None]).sum() / (power + 1e-6)
    return sum(relative(lo, hi) for lo, hi in bands) / len(bands)


SLM_EVERY = 10     # the speech-model critic head trains every this many steps


def adversarial(loss, wave, real, slm, critics, critic_optimizer, step, ramp, critic_share=0.5, feature_matching=2.0):
    """StyleTTS 2's GAN step at unit weights, ramped by ``ramp``; runs the generator's backward. The waveform critics
    judge a random ``critic_share`` of the utterances, at full length, once for both sides
    (``StyleCritics.joint_backward``); the speech-model head judges all of them, and trains every ``SLM_EVERY``th step.
    The critics update after both gradients are taken. Returns the total loss and its terms."""
    scale = torch.as_tensor(ramp, device=wave.device)
    count = math.ceil(critic_share * len(wave))
    rows = torch.rand(len(wave), device=wave.device).topk(count).indices
    critic_optimizer.zero_grad(set_to_none=True)
    judged = wave[rows].detach().requires_grad_()
    d_loss, fooled, matching, gradient = critics.joint_backward(real[rows], judged, scale, feature_matching)
    if step % SLM_EVERY == 0:
        d_loss = d_loss + critics.head_backward(slm)
    critics.requires_grad_(False)
    try:
        slm_gan = (1 - critics.wd(slm["fake"])).square().mean()
        loss = loss + ramp * slm_gan
        torch.autograd.backward([loss, wave], [None, torch.zeros_like(wave).index_copy(0, rows, gradient)])
    finally:
        critics.requires_grad_(True)
    critic_grad = nn.utils.clip_grad_norm_(critics.parameters(), 10)
    critic_optimizer.step()
    loss = loss.detach() + scale * (fooled + feature_matching * matching)
    return loss, dict(discriminator=d_loss, adversarial=fooled, feature_matching=matching, slm_adversarial=slm_gan,
                      critic_grad_norm=critic_grad)
