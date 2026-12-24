"""Word-aligned variational prosody codec."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from .model import gather
from .tiny import WIDTH

SLOTS = 32


def warp(c, dur):
    """Endpoint-aligned grid. Snap nearest slot to each real frame if it fits."""
    j = torch.arange(SLOTS, device=c.device)
    span = (dur[..., None] - 1).clamp_min(0)
    u = j * span / (SLOTS - 1)
    anchor = (u.round() * (SLOTS - 1) / span.clamp_min(1)).round()
    u = torch.where((span < SLOTS) & (anchor == j), u.round(), u)
    offset = (dur.cumsum(1) - dur)[..., None]
    a = (offset + u.long()).flatten(1).clamp_max(c.size(1) - 1)
    b = (offset + u.ceil().long()).flatten(1).clamp_max(c.size(1) - 1)
    return gather(c, a).lerp(gather(c, b), u.frac().flatten(1)[..., None]).view(*dur.shape, SLOTS, 4)


def unwarp(grid, dur, frames=None):
    if frames is None:
        assert len(dur) == 1
        frames = int(dur.sum())
    end = dur.cumsum(1)
    f = torch.arange(frames, device=grid.device)[None].expand(len(dur), -1).contiguous().minimum(end[:, -1:] - 1)
    idx = torch.searchsorted(end, f, right=True)
    span = dur.gather(1, idx) - 1
    u = (f - (end - dur).gather(1, idx)) * (SLOTS - 1) / span.clamp_min(1)
    u = torch.where(span == 0, (SLOTS - 1) // 2, torch.where(span < SLOTS, u.round(), u))
    grid = grid.flatten(1, 2)
    return gather(grid, idx * SLOTS + u.long()).lerp(gather(grid, idx * SLOTS + u.ceil().long()), u.frac()[..., None])


CONTROL_SCALE = 0.15
TIMING_SCALE = 0.09
EDGE_WEIGHT = 0.5


def transitions(pred, ref, real):
    # Signed energy changes at 10.7 and 42.7 ms, including across phone boundaries.
    # Gate only on target magnitude; emphasize fast attacks/releases without
    # encouraging a fixed dip before a particular phoneme.
    aux = 0.0
    for lag in (1, 4):
        delta = ref[:, lag:] - ref[:, :-lag]
        diff = pred[:, lag:] - pred[:, :-lag]
        weight = 1 + 2 * delta.abs().clamp_max(1.0)
        err = F.smooth_l1_loss(diff, delta, beta=CONTROL_SCALE, reduction="none") / CONTROL_SCALE
        aux = aux + (err * weight * real[:, lag:]).sum()
    return EDGE_WEIGHT * aux / 2


def nll(y, x, scale):
    # Unit Huber density: quadratic core, exponential tails.
    normalizer = math.sqrt(2 * math.pi) * math.erf(1 / math.sqrt(2)) + 2 * math.exp(-0.5)
    return F.smooth_l1_loss(y, x, beta=scale, reduction="none") / scale + math.log(normalizer * scale)


def kl(mu, lv, pmu, plv):
    r = lv - plv
    return 0.5 * ((mu - pmu).square() * (-plv).exp() + r.expm1() - r)


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, 2 * d, 3, padding=1)
        self.out = nn.Linear(d, d)

    def forward(self, x, keep):
        y = self.conv((self.norm(x) * keep).transpose(1, 2)).transpose(1, 2)
        return (x + self.out(F.glu(y, -1))) * keep


class Codec(nn.Module):
    def __init__(self, d=256):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.03, 0.61, 0.16, 0.065]))
        self.register_buffer("scale", torch.tensor([0.31, 0.48, 1.21, 0.36]))
        self.text = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, d))
        self.style = nn.Sequential(nn.LayerNorm(16), nn.Linear(16, d))
        self.pos = nn.Linear(5, d)
        self.input = nn.Linear(SLOTS * 4, d)
        self.timing = nn.Linear(1, d)
        self.enc = nn.ModuleList(Block(d) for _ in range(7))
        self.compress = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 32))
        self.expand = nn.Linear(32, d)
        self.dec = nn.ModuleList(Block(d) for _ in range(9))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1 + SLOTS * 4))
        self.logvar = nn.Linear(d, 32)
        nn.init.zeros_(self.logvar.weight)
        nn.init.zeros_(self.logvar.bias)

        self.bert = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, d))
        self.predict = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 64))
        nn.init.normal_(self.predict[-1].weight, std=0.005)
        nn.init.zeros_(self.predict[-1].bias)

    def condition(self, h, s, seq, nwords, features):
        assert features.shape == (len(seq), nwords, WIDTH)
        keep = seq[..., 0] != 0
        phone = seq[..., 1] >= 0
        # Attach all boundaries to preceding word; BOS to word zero.
        owner = seq[..., 1].cummax(1).values.clamp_min(0)
        group = (owner[..., None] == torch.arange(nwords, device=h.device)) & keep[..., None]
        count = group.sum(1)
        rank = group.cumsum(1).gather(2, owner[..., None]).squeeze(-1)
        total = count.gather(1, owner).clamp_min(1)
        pos = torch.stack((phone, rank / total, rank / 6, (total - rank) / 6, seq[..., 0] == 1), -1)
        ctx = self.text(h) + self.style(s[:, None, :16]) + self.pos(pos) + gather(self.bert(features.float()), owner)
        pool = group.transpose(1, 2) / count.clamp_min(1).sqrt()[..., None]
        return ctx, keep[..., None], phone, owner, pool

    def prior(self, ctx, keep, phone, owner, pool):
        # ctx contains text and BERT features plus positions and speaker only.
        valid = pool.sum(-1, keepdim=True) > 0
        pmu, plv = self.predict(pool @ ctx).float().chunk(2, -1)
        return pmu * valid, plv.clamp(-8, 6) * valid

    def targets(self, c, d, phone):
        x = torch.cat((c[:, :, :3], torch.log1p(100 * c[:, :, 3:])), 2)
        grid = warp((x - self.mean) / self.scale, d).masked_fill((d == 0)[..., None, None], 0.0)
        dt = (d.log1p() - torch.where(phone, 2.22, 1.5)) / torch.where(phone, 0.52, 1.5)
        return grid, dt

    def posterior(self, x, dt, ctx, keep, phone, owner, pool):
        h = (ctx + self.input(x.flatten(2)) + self.timing(dt[..., None])) * keep
        for layer in self.enc:
            h = layer(h, keep)
        h = self.compress[0](pool @ h)
        valid = pool.sum(-1, keepdim=True) > 0
        mu = self.compress[1](h).float() * valid
        lv = self.logvar(h).float().clamp(-14, 6) * valid
        return mu, lv

    def decode(self, z, ctx, keep, phone, owner, pool):
        h = (ctx + gather(self.expand(z), owner)) * keep
        for layer in self.dec:
            h = layer(h, keep)
        y = self.head(h).float()
        return y[..., 1:].unflatten(-1, (SLOTS, 4)), y[..., 0]

    def objective(self, c, d, *cond):
        _, keep, phone, _, _ = cond
        x, t = self.targets(c, d, phone)
        mu, lv = self.posterior(x, t, *cond)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        y, u = self.decode(z, *cond)
        # Joint likelihood p(continuous standardized log duration | z, text)
        # times p(real-frame controls | observed duration, z, text).
        target = torch.cat((c[:, :, :3], torch.log1p(100 * c[:, :, 3:])), 2)
        real = torch.arange(c.size(1), device=d.device)[None, :] < d.sum(1, keepdim=True)
        pred = unwarp(y, d, c.size(1))
        ref = (target - self.mean) / self.scale
        err = nll(pred, ref, CONTROL_SCALE)
        edge = transitions(pred[..., 2], ref[..., 2], real)
        controls = (err * real[..., None]).sum((0, 1))
        timing = (nll(u, t, TIMING_SCALE) * keep.squeeze(-1)).sum()
        rate = kl(mu, lv, *self.prior(*cond)).sum()
        words = (cond[-1].sum(-1) > 0).sum()
        # Six summed NLL/KL components in nats per real word. No beta schedule.
        return torch.cat((controls, timing[None], rate[None], edge[None])) / words

    def render(self, z, *cond):
        _, keep, phone, _, _ = cond
        x, dt = self.decode(z, *cond)
        logd = dt * torch.where(phone, 0.52, 1.5) + torch.where(phone, 2.22, 1.5)
        dur = logd.clamp(0, 5.15).expm1().round().long().maximum(phone.long()) * keep.squeeze(-1)
        p, v, e, j = (unwarp(x, dur, int(dur.sum(1).max())) * self.scale + self.mean).unbind(-1)
        return torch.stack(
            (p.clamp(-2.07944, 1.60944), v.clamp(0, 1), e.clamp(-5, 4), j.clamp(0, 3.58352).expm1() / 100), -1
        ), dur
