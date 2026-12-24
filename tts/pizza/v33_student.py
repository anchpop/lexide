"""Prosody that varies: the one-pass student that ships, the flow it learns from, and the score that trains it.

Both predict, for every word, a residual of the codec's text-only prior, in units of the prior's deviation.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .encoder import positioned
from .model import gather
from .tiny import WIDTH

LATENT = 32
GAIN = 0.3  # noise at synthesis. 1 is the recordings' own variety; by ear, less sounds better


class Block(nn.Module):
    def __init__(self, d, cond, drop):
        super().__init__()
        self.heads, self.rate = d // 48, drop
        self.n1, self.n2 = (nn.LayerNorm(d, elementwise_affine=False) for _ in range(2))
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.film = nn.Linear(cond, 4 * d)

    def drop(self, x, m):
        # One mask for all m samples of a sentence: dropout must not pass for variety.
        if not self.training:
            return x
        keep = torch.rand(len(x) // m, *x.shape[1:], device=x.device) > self.rate
        return x * keep.repeat_interleave(m, 0) / (1 - self.rate)

    def forward(self, x, keep, cond, m):
        b, w, d = x.shape
        a1, b1, a2, b2 = self.film(cond)[:, None].chunk(4, -1)
        q, k, v = self.qkv(self.n1(x) * (1 + a1) + b1).reshape(b, w, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind()
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=keep[:, None, None])
        x = x + self.drop(self.out(y.transpose(1, 2).reshape(b, w, d)), m)
        return x + self.drop(self.ff(self.n2(x) * (1 + a2) + b2), m)


class Trunk(nn.Module):
    """A transformer over words. ctx is ``v33_predictor.inputs``: 512 text, 65 local, then word features."""

    def __init__(self, d, features, cond, depth=4, drop=0.1):
        super().__init__()
        self.text = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, d))
        self.bert = nn.Sequential(nn.LayerNorm(features), nn.Linear(features, d))
        self.local = nn.Linear(65, d)
        self.cond = nn.Sequential(nn.Linear(cond, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU())
        self.noise = nn.Linear(LATENT, d, bias=False)
        self.blocks = nn.ModuleList(Block(d, 128, drop) for _ in range(depth))
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, LATENT)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def embed(self, ctx):
        return positioned(self.text(ctx[..., :512]) + self.local(ctx[..., 512:577]) + self.bert(ctx[..., 577:]))

    def run(self, h, keep, cond, noise, m=1):
        h, cond = h + self.noise(noise), self.cond(cond)
        for block in self.blocks:
            h = block(h, keep, cond, m)
        return self.head(self.norm(h)).float() * keep[..., None]


class Student(Trunk):
    """One pass. The noise is 32 numbers for the sentence and 32 for each word; it starts as the prior itself."""

    def __init__(self, d=240, features=WIDTH):
        super().__init__(d, features, LATENT)
        self.gate = nn.Parameter(torch.ones(LATENT))

    def draw(self, ctx, keep, m=1, gain=1.0, generator=None):
        """m readings of each sentence: [B * m, W, 32]."""
        h, keep = self.embed(ctx).repeat_interleave(m, 0), keep.repeat_interleave(m, 0)
        sentence, word = (
            gain * torch.randn(*shape, LATENT, device=h.device, generator=generator) for shape in (keep.shape[:1], keep.shape)
        )
        return self.run(h, keep, sentence, word, m) + self.gate * word * keep[..., None]

    def forward(self, ctx, keep, gain=GAIN):
        return self.draw(ctx, keep, gain=gain)


class Flow(Trunk):
    def __init__(self, d=624, features=2048):
        super().__init__(d, features, 64)
        for block in self.blocks:
            nn.init.zeros_(block.film.weight)
            nn.init.zeros_(block.film.bias)

    def velocity(self, h, keep, x, t):
        f = t[:, None] * 1000 * torch.exp(-math.log(1e4) * torch.arange(32, device=t.device) / 32)
        return self.run(h, keep, torch.cat((f.sin(), f.cos()), -1), x)

    def loss(self, ctx, keep, target):
        x = torch.randn_like(target)
        t = torch.randn(len(x), device=x.device).sigmoid()
        v = self.velocity(self.embed(ctx), keep, x + (target - x) * t[:, None, None], t)
        return ((v - (target - x)).square() * keep[..., None]).sum() / (LATENT * keep.sum())

    def draw(self, ctx, keep, m=1, steps=16, generator=None):
        h, keep = self.embed(ctx).repeat_interleave(m, 0), keep.repeat_interleave(m, 0)
        x = torch.randn(*keep.shape, LATENT, device=h.device, generator=generator)
        for i in range(steps):  # midpoint rule
            t = torch.full((len(x),), i / steps, device=h.device)
            middle = x + self.velocity(h, keep, x, t) / (2 * steps)
            x = x + self.velocity(h, keep, middle, t + 1 / (2 * steps)) / steps
        return x


def decode(codec, z, ctx, keep, phone, owner, pool):
    """``Codec.decode``, recomputing activations in the backward pass to save memory."""
    h = (ctx + gather(codec.expand(z), owner)) * keep
    for i in range(0, len(codec.dec), 3):

        def part(h, layers=codec.dec[i : i + 3]):
            for layer in layers:
                h = layer(h, keep)
            return h

        h = checkpoint(part, h, use_reentrant=False, preserve_rng_state=False) if h.requires_grad else part(h)
    y = codec.head(h).float()
    return y[..., 1:].unflatten(-1, (LATENT, 4)), y[..., 0]


SEMITONES = 0.31 * 12 / math.log(2)  # in one deviation of the codec's standardized log pitch
WEIGHTS = {
    "phone pitch": 1, "phone energy": 0.5, "phone voice": 0.5, "phone time": 1, "pause": 0.5, "word": 1,
    "line pitch": 1, "line step": 1, "line energy": 0.5, "line tempo": 1, "line gap": 0.5, "level": 0.5,
}  # fmt: skip


def soft_peak(x, mean, mean_of, owner):
    """Each word's soft maximum around its ``mean``; ``mean_of`` averages over a word."""
    t = 0.5
    return t * mean_of(((x - mean.gather(1, owner)[..., None]) / t).clamp(-20, 20).exp()).clamp_min(1e-6).log() + mean


def audible(x, dt, phone, owner, live, words, pool, frames, voicing):
    """Decoded contours at the scales one hears them at: phones, words, and the sentence's whole line.

    x [N, T, 32, 4] standardized contours and dt [N, T] standardized log durations -> {name: ([N, units, dims], unit
    weights or None)}. ``frames`` and ``voicing`` weight the pitch and energy statistics."""
    pitch, voice, energy, jitter = x.unflatten(2, (8, 4)).mean(3).unbind(-1)
    pitch = pitch * SEMITONES / 5
    word = (pool > 0).float()
    voiced = frames * voicing

    def average(weight):
        total = (word @ weight.sum(-1, keepdim=True)).clamp_min(1e-3)
        return lambda q: (word @ (q * weight).sum(-1, keepdim=True) / total)[..., 0]

    by_voice, by_frame = average(voiced), average(frames.expand_as(energy))
    mean = by_voice(pitch)
    peak = soft_peak(pitch, mean, by_voice, owner)
    loud = soft_peak(energy, by_frame(energy), by_frame, owner)
    span = (dt * torch.where(phone, 0.52, 1.5) + torch.where(phone, 2.22, 1.5)).clamp(max=5.15).expm1()
    tempo = (word @ (span.clamp_min(0.5) * phone)[..., None])[..., 0].clamp_min(1).log()
    gap = (word @ (span * (live & ~phone))[..., None])[..., 0] * 0.0107 * 4  # following pause, in quarter seconds
    one = words.float()
    count = one.sum(1, keepdim=True)
    sung = one * ((word @ voiced.sum(-1, keepdim=True))[..., 0] > 1)  # words with a pitch
    share = (frames / (frames * phone[..., None]).sum((1, 2), keepdim=True).clamp_min(1))[..., 0]

    def centred(q, w):
        return (q - (q * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp_min(1)) * w

    def step(q, w):
        return (q[:, 1:] - q[:, :-1]) * w[:, 1:] * w[:, :-1]

    def line(*q):
        return (torch.cat(q, 1) / count.sqrt())[:, None], None

    level = (
        (mean * sung).sum(1) / sung.sum(1).clamp_min(1),
        (loud * one).sum(1) / count[:, 0],
        6 * (span.clamp_min(0) * live).sum(1).clamp_min(1).log(),
    )
    return {
        "phone pitch": (pitch, (voiced / frames.clamp_min(1e-3)).mean(-1) * share),
        "phone energy": (energy, share),
        "phone voice": (torch.cat((voice, 0.5 * jitter), -1), share),
        "phone time": (dt[..., None], phone.float()),
        "pause": (dt[..., None], (live & ~phone).float()),
        "word": (torch.stack((mean, peak, loud, 3 * tempo), -1), sung),
        "line pitch": line(centred(peak, sung), centred(mean, sung)),
        "line step": line(step(peak, sung), step(mean, sung)),
        "line energy": line(centred(loud, one)),
        "line tempo": line(3 * centred(tempo, one)),
        "line gap": line(gap * one),
        "level": (torch.stack(level, -1)[:, None], None),
    }


def energy_score(codec, z, b, reference):
    """How far m readings per sentence are from the reference ones, less how far they are from each other.

    E|x - y| - E|x - x'| / 2, which only the reference's own distribution minimizes, for each view of ``audible``. ``z``
    is [B * m, W, 32]; ``reference`` is decoded (contours, durations), one or more per sentence. The weights inside the
    views come from the text alone (the prior's mean), so a reading can't score better by changing them."""
    cond = b["cond"]
    _, live, phone, owner, pool = cond
    live = live[..., 0]
    m = len(z) // len(live)
    with torch.no_grad():
        x, dt = decode(codec, b["mu"], *cond)
        frames = ((dt * 0.52 + 2.22).clamp(0, 5.15).expm1()[..., None] * phone[..., None]).float()
        voicing = (x[..., 1] * codec.scale[1] + codec.mean[1]).clamp(0.02, 1).unflatten(-1, (8, 4)).mean(-1).float()
    samples = decode(codec, z, *(q.repeat_interleave(m, 0) for q in cond))

    def views(contours, durations):
        n = len(contours) // len(live)
        text = (q.repeat_interleave(n, 0) for q in (phone, owner, live, b["keep"], pool, frames, voicing))
        return audible(contours.float(), durations.float(), *text)

    scores = {}
    with torch.autocast("cuda", enabled=False):
        ours, theirs = views(*samples), views(*reference)
        for name in WEIGHTS:
            x, y = (v[name][0].unflatten(0, (len(live), -1)) for v in (ours, theirs))

            def distance(q, total=name.startswith("line")):
                square = q.square()
                return ((square.sum(-1) if total else square.mean(-1)) + 1e-6).sqrt()

            score = distance(x[:, :, None] - y[:, None]).mean((1, 2))
            # A sample's distance to itself is sqrt(1e-6), not 0: the constant takes that back out.
            score = score - distance(x[:, :, None] - x[:, None]).sum((1, 2)) / (2 * m * (m - 1)) + 0.0005
            weight = theirs[name][1]
            if weight is None:
                scores[name] = score.mean()
            else:
                weight = weight.unflatten(0, (len(live), -1))[:, 0]
                scores[name] = (score * weight).sum() / weight.sum().clamp_min(1e-6)
    return sum(WEIGHTS[k] * v for k, v in scores.items()), scores
