"""V32: utterance-level frame transformer over frozen decoder predictions."""

from torch.nn.utils.rnn import pad_sequence
import torch
from torch import nn
from torch.nn import functional as F


def frame_map(dur, n):
    # Skip zero-duration tokens. Right padding is never used as an attention key.
    end = dur.cumsum(1)
    t = torch.arange(n, device=dur.device)[None].expand(len(dur), -1)
    valid = t < end[:, -1:]
    owner = torch.searchsorted(end, t.minimum(end[:, -1:] - 1), right=True)
    left = t - (end - dur).gather(1, owner)
    span = dur.gather(1, owner)
    right = (span - 1 - left).clamp_min(0)
    phase = (left + 0.5) / span
    pos = torch.stack((phase, left.log1p(), right.log1p(), span.log1p(), (t + 0.5) / end[:, -1:]), -1)
    return owner, pos, valid


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.qkv = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3 * width))
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 3 * width), nn.GELU(), nn.Linear(3 * width, width)
        )
        self.drop = nn.Dropout(0.1)

    def forward(self, x, valid):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, 4, d // 4).permute(2, 0, 3, 1, 4).unbind()
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :])
        x = x + self.drop(self.out(y.transpose(1, 2).reshape(b, n, d)))
        return x + self.drop(self.ff(x))


class Corrector(nn.Module):
    def __init__(self, vocab, speakers, width=96, depth=3):
        super().__init__()
        self.phone = nn.Embedding(vocab, width)
        self.speaker = nn.Embedding(speakers, width)
        self.continuous = nn.Linear(9, width)
        self.local = nn.Conv1d(width, width, 3, padding=1)
        self.layers = nn.ModuleList(Block(width) for _ in range(depth))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, ids, sp, dur, controls):
        owner, pos, valid = frame_map(dur, controls.size(1))
        x = self.phone(ids.gather(1, owner)) + self.speaker(sp)[:, None]
        x = x + self.continuous(torch.cat((pos, controls), -1))
        x = x + self.local((x * valid[..., None]).transpose(1, 2)).transpose(1, 2)
        for layer in self.layers:
            x = layer(x, valid)
        residual = self.output(x) * valid[..., None]
        voice, energy = (controls[..., 1:3] + residual).unbind(-1)
        # Project to exactly the v29d interface's domain, independent of phone or language.
        return torch.stack((controls[..., 0], voice.clamp(0, 1), energy.clamp(-5, 4), controls[..., 3]), -1)


def align(dur, controls, ref_dur, ref):
    # Interpolate within corresponding tokens only. A predicted pause with no
    # matching recorded interval has no supervised target but remains visible.
    owner, _, valid = frame_map(dur, controls.size(1))
    r = ref_dur.gather(1, owner)
    span = dur.gather(1, owner)
    step = torch.arange(controls.size(1), device=dur.device)[None] - (dur.cumsum(1) - dur).gather(1, owner)
    phase = torch.where(span == 1, 0.5, step / (span - 1).clamp_min(1))
    offset = (ref_dur.cumsum(1) - ref_dur).gather(1, owner)
    pos = (offset + phase * (r - 1)).clamp(0, ref.size(1) - 1)
    rows = torch.arange(len(dur), device=dur.device)[:, None]
    y = ref[rows, pos.long(), 1:3].lerp(ref[rows, pos.ceil().long(), 1:3], pos.frac()[..., None])
    return y, valid & (r > 0)


def collate(rows):
    ids, sp, dur, c, ref, valid = zip(*rows)
    pad = lambda z: pad_sequence(z, batch_first=True)
    return (pad(ids), torch.stack(sp), pad(dur), pad(c)), pad(ref), pad(valid)


def statistics(pred, ref, valid):
    # First differences give the model a language-independent temporal objective.
    v, e = pred[..., 1:3].unbind(-1)
    rv, re = ref.unbind(-1)
    edge = valid[:, 1:] & valid[:, :-1]
    ve = v - rv
    ee = e - re
    de = ee.diff(dim=1)
    return torch.stack(
        (
            valid.sum(),
            edge.sum(),
            (ve.square() * valid).sum(),
            (ee.abs() * valid).sum(),
            (de.abs() * edge).sum(),
            (ve.abs() * valid).sum(),
        )
    )


def metrics(t):
    n, ne, v, e, de, va = t.unbind()
    return dict(
        loss=(v + e) / n + de / ne.clamp_min(1),
        voice_mse=v / n,
        voice_mae=va / n,
        energy_mae=e / n,
        delta_mae=de / ne.clamp_min(1),
    )
