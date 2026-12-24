"""Text-conditioned priors over the frozen v29d performance representation."""

import torch
from torch import nn
from torch.nn import functional as F

from .encoder import positioned
from .tiny import WIDTH
from .v33_codec import unwarp


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.qkv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3 * d))
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(0.1)

    def forward(self, x, keep, causal=False):
        b, w, d = x.shape
        q, k, v = self.qkv(x).reshape(b, w, 3, 4, d // 4).permute(2, 0, 3, 1, 4).unbind()
        # Only right padding: no valid causal query can attend to it.
        mask = None if causal else keep[:, None, None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
        x = x + self.drop(self.out(y.transpose(1, 2).reshape_as(x)))
        return x + self.drop(self.ff(x))


def text(cond):
    # Mean plus last token (includes following boundary), and group length.
    ctx, keep, _, owner, pool = cond
    count = pool.sum(-1, keepdim=True).square().round()
    end = count.long().cumsum(1) - 1
    last = ctx.gather(1, end.clamp_min(0).expand(-1, -1, ctx.size(-1)))
    return torch.cat(((pool @ ctx) / count.sqrt().clamp_min(1), last, count / 6), -1)


class Generator(nn.Module):
    def __init__(self, d=192):
        super().__init__()
        self.text = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, d))
        self.bert = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, d))
        self.local = nn.Linear(65, d)
        self.blocks = nn.ModuleList(Block(d) for _ in range(4))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 32))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, ctx, keep):
        x = positioned(self.text(ctx[..., :512]) + self.local(ctx[..., 512:577]) + self.bert(ctx[..., 577:]))
        for layer in self.blocks:
            x = layer(x, keep)
        return self.head(x).float() * keep[..., None]


def inputs(codec, cond, features):
    mu, lv = codec.codec.prior(*cond)
    ctx = torch.cat((text(cond), mu, lv, features.float()), -1)
    return ctx, mu, (0.5 * lv).exp()


def huber(x, y):
    return torch.nn.functional.smooth_l1_loss(x, y, reduction="none", beta=0.25)


def average(x, mask):
    return (x * mask).sum() / mask.sum().clamp_min(1)


def objective(model, decoder, data, ids):
    (w, keep), (t, live), (c, real) = [table.get(ids) for table in data]
    target, ctx = w.split([32, 577 + WIDTH], -1)
    pred = model(ctx, keep)
    latent = average((pred - target).square().mean(-1), keep)
    # Same prior parameterization as generator.generate; no teacher z input.
    mu, lv = ctx[..., 513:577].chunk(2, -1)
    z = mu + (0.5 * lv).exp() * pred
    phone, owner, d = t[..., 256:].long().unbind(-1)
    phone = phone.bool()
    grid, u = decoder.decode(z, t[..., :256], live[..., None], phone, owner, None)
    # Supervise controls at their reference phone phase, not an unknown absolute
    # clock. Rounding or searchsorting predicted durations would block gradients.
    ref = torch.cat((c[..., :3], torch.log1p(100 * c[..., 3:])), dim=-1)
    ref = (ref - decoder.mean) / decoder.scale
    y = unwarp(grid, d, c.size(1))
    diff = huber(y, ref)
    pitch = average(diff[..., 0], real & (c[..., 1] > 0.5))
    voice, energy, jitter = (diff[..., 1:] * real[..., None]).sum((0, 1)) / real.sum()
    # Include real token boundaries; exclude the edge into padding.
    delta = average(huber(y[..., 2].diff(dim=1), ref[..., 2].diff(dim=1)), real[:, 1:])
    center = torch.where(phone, 2.22, 1.5)
    scale = torch.where(phone, 0.52, 1.5)
    timing = average(huber(u, (d.log1p() - center) / scale), live)
    # Utterance-rate term complements normalized phone and pause losses.
    soft = ((u * scale + center).clamp(0, 5.15).expm1().maximum(phone.float()) * live).sum(1)
    rate = huber(soft.log1p(), d.sum(1).log1p()).mean()
    acoustic = 0.35 * pitch + 0.15 * voice + 0.30 * energy + 0.05 * jitter + 0.30 * delta + 0.35 * timing + 0.50 * rate
    return torch.stack((latent + acoustic, latent, acoustic, pitch, voice, energy, jitter, delta, timing, rate))
