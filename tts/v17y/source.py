"""Causal cycle scheduler on sample-rate F0 and jitter. Chunk state is per utterance."""
import torch


def cycle_phase(hz, depth, rate, seed=0, state=None):
    # Cells span [-.5, .5) nominal cycles around each pulse. Latch the
    # irregularity control on cell entry so a changed frame cannot split a pulse.
    if state is None:
        start = torch.full_like(hz[:,:1], .5, dtype=torch.float64)
        prior_cell = torch.full_like(start, -1, dtype=torch.long)
        prior_depth = torch.zeros_like(hz[:,:1])
    else:
        start, prior_cell, prior_depth = state
    increments = hz.double() / rate
    end = start + increments.cumsum(1)
    pos = torch.cat((start, end[:,:-1]), 1)
    cell = pos.long()
    fraction = (pos - cell).float()
    changed = cell != torch.cat((prior_cell, cell[:,:-1]), 1)
    entry = torch.where(changed, torch.arange(1,hz.shape[1]+1,device=hz.device), 0).cummax(1).values
    strength = torch.cat((prior_depth, depth),1).gather(1,entry)
    # Independent deterministic period-offset and amplitude variates, keyed by
    # cycle number. Integer arithmetic gives the same sequence across chunks.
    key = (cell + seed) & 0x7fffffff
    mix = ((key ^ (key >> 16)) * 0x45d9f3b) & 0x7fffffff
    mix = ((mix ^ (mix >> 16)) * 0x45d9f3b) & 0x7fffffff
    offset = ((mix & 32767) / 16384. - 1.) * strength
    peak = .5 + offset
    before = fraction < peak
    speed = .5 / torch.where(before, peak, 1.-peak)
    phase = (fraction-peak)*speed
    amplitude = 1. + (((mix >> 15) & 32767) / 16384. - 1.) * strength
    return phase, speed, amplitude, (end[:,-1:],cell[:,-1:],strength[:,-1:])
