"""Fuse fixed CREPE with pulse-corroborated Praat estimates on the decoder grid."""

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import parselmouth
import torch
from parselmouth.praat import call
from voca.text import SONORANTS, SYMBOLS, VOWELS

HOP = 256 / 24000
LIMIT = np.log(2) * 2 / 12
OBSTRUENTS = {
    "t",
    "s",
    "d",
    "k",
    "z",
    "ð",
    "h",
    "b",
    "p",
    "f",
    "v",
    "ɡ",
    "ʃ",
    "θ",
    "dʒ",
    "tʃ",
    "ʒ",
    "ʔ",
    "x",
    "ɬ",
}


def spans(mask):
    changes = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(changes[::2], changes[1::2])


def pulse_pitch(wave, n):
    snd = parselmouth.Sound(wave, 24000)
    cc = snd.to_pitch_cc(
        time_step=0.005, pitch_floor=25, pitch_ceiling=650, voicing_threshold=0.4
    )
    times = call(call([snd, cc], "To PointProcess (cc)"), "To Matrix").values.ravel()
    t = np.arange(n) * HOP
    k = np.rint((t - cc.x1) / cc.dx).astype(int)
    cand = cc.selected_array[np.clip(k, 0, cc.nx - 1)]
    hz = cand["frequency"]
    dt = np.diff(times)
    if len(dt) < 2:
        return hz, np.zeros(n, bool)
    j = np.clip(np.searchsorted(times, t) - 1, 1, len(dt) - 1)
    ok = (
        (k >= 0)
        & (k < cc.nx)
        & (t >= times[1])
        & (t <= times[-1])
        & (cand["strength"] >= 0.55)
    )
    for interval in [dt[j], dt[j - 1]]:
        ok &= (interval < 0.042) & (
            np.abs(np.log2(np.maximum(interval * hz, 1e-8))) <= 0.17
        )
    return hz, ok


def label(args):
    row, root, trackroot, old, deepfry, dest = args
    path = Path(row["path"])
    rel = path.with_suffix(".npz")
    deadline = time.monotonic() + 900
    while not (trackroot / rel).exists():
        if time.monotonic() > deadline:
            raise TimeoutError(str(rel))
        time.sleep(1)
    with np.load(trackroot / rel) as z:
        hz, p = z["fix50"], z["fix50_p"]
    with np.load(old / rel) as z:
        prev, jitter, low = z["state"], z["jitter"], z["low"]
    with np.load(deepfry / rel) as z:
        xstate = z["state"]
    n = len(prev)
    assert n == len(hz) == sum(row["durations"])
    phones = np.repeat([SYMBOLS[t] for t in row["tokens"]], row["durations"])
    son = np.isin(phones, VOWELS + SONORANTS)
    obs = np.array([ph.rstrip("ː") in OBSTRUENTS for ph in phones])
    # An aligned consonant onset can precede the acoustic vowel offset.
    edge = np.zeros(n, bool)
    for shift in range(1, 5):
        edge[shift:] |= son[:-shift]
    fixed = p >= 0.30
    singleton = fixed & ~np.r_[False, fixed[:-1]] & ~np.r_[fixed[1:], False] & obs
    fixed[singleton] = False
    hz2, ok = pulse_pitch(
        torch.load(root / path, weights_only=True)["wave"].float().numpy(), n
    )
    proposal = (~fixed) & ok & ~singleton
    source = np.zeros(n, np.uint8)
    source[fixed] = 1
    pitch = np.log(np.maximum(hz, 1) / 200).astype(float)
    fp = np.log(np.maximum(hz2, 1) / 200)
    rejected = 0
    for a, b in spans(proposal):
        if b - a == 1 and obs[a] and not ((a and fixed[a - 1]) or (b < n and fixed[b])):
            continue
        # Bound every implied interpolated step between nearest anchors as
        # well as steps within the proposed run, including across dropouts.
        left = np.flatnonzero(source[:a])
        right = np.flatnonzero(fixed[b:]) + b
        bound = np.r_[left[-1:], np.arange(a, b), right[:1]]
        candidates = np.where((bound >= a) & (bound < b), fp[bound], pitch[bound])
        if np.any(abs(np.diff(candidates)) > LIMIT * np.diff(bound)):
            rejected += b - a
            continue
        source[a:b] = 2
        pitch[a:b] = fp[a:b]
    bridge = np.zeros(n, bool)
    for a, b in spans(source == 0):
        if not (0 < a < b < n and b - a <= 3):
            continue
        if not (son[a:b] | (edge[a:b] & obs[a:b] & (p[a:b] >= 0.08))).all():
            continue
        if abs(pitch[b] - pitch[a - 1]) <= LIMIT * (b - a + 1):
            bridge[a:b] = True
    # Singleton cleanup also covers a pulse-only island.
    voiced = (source > 0) | bridge
    dropped = voiced & ~np.r_[False, voiced[:-1]] & ~np.r_[voiced[1:], False] & obs
    source[dropped] = 0
    bridge[dropped] = False
    anchors = np.flatnonzero(source)
    curve = (
        np.interp(np.arange(n), anchors, pitch[anchors])
        if len(anchors)
        else np.zeros(n)
    )
    state = np.where(xstate > 0, 4, 0).astype(np.uint8)
    state[source == 1] = 1
    state[source == 2] = 2
    state[xstate == 3] = 3
    # Keep pulse-bridged or interpolated frames outside modal-only losses.
    state[bridge | ((source == 2) & low & (prev >= 3) & (xstate != 3))] = 4
    voice = np.choose(state, [0.0, 1.0, 1.0, 0.8, 0.5]).astype("f")
    voice[(source > 0) & (state == 4)] = 0.95
    voice[bridge] = 1
    voice[singleton | dropped] = 0
    state[singleton | dropped] = 0
    jitter[(voice == 0)] = 0
    out = dest / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        pitch=curve.astype("f"),
        state=state,
        voice=voice,
        jitter=jitter,
        source=source,
        bridge=bridge,
    )
    seam = (source[1:] == 2) ^ (source[:-1] == 2)
    jumps = abs(np.diff(curve)[seam]) * 12 / np.log(2)
    assert jumps.max(initial=0) < 2.0001
    counts = Counter(
        {
            "frames": n,
            "crepe": int(fixed.sum()),
            "praat": int((source == 2).sum()),
            "bridge": int(bridge.sum()),
            "dropped": int((singleton | dropped).sum()),
            "rejected": int(rejected),
            "seams": int(seam.sum()),
            "nonzero_jitter": int((jitter > 0).sum()),
        }
    )
    counts.update(
        {f"state_{i}": int(v) for i, v in enumerate(np.bincount(state, minlength=5))}
    )
    return counts, float(jumps.max(initial=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "tracks", "jitter_labels", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("split", choices=("train", "validation"))
    parser.add_argument("--deepfry-labels", type=Path)
    args = parser.parse_args()
    root, trackroot, old, dest = (
        args.features,
        args.tracks,
        args.jitter_labels,
        args.output,
    )
    split = args.split
    deepfry = (
        args.deepfry_labels or old.parents[1] / "eng-decoder-v17x-creak" / "labels"
    )
    rows = list(map(json.loads, (old / f"{split}.jsonl").read_text().splitlines()))
    with ProcessPoolExecutor(8) as pool:
        counts = Counter()
        peak = 0
        for c, m in pool.map(
            label,
            ((row, root, trackroot, old, deepfry, dest) for row in rows),
            chunksize=12,
        ):
            counts.update(c)
            peak = max(m, peak)
    stats = dict(items=len(rows), **counts, max_seam_semitones=peak)
    (dest / f"{split}-stats.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    main()
