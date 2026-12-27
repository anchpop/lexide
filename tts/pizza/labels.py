"""Fuse fixed CREPE with pulse-corroborated Praat estimates on the decoder grid."""

import argparse
import json
import multiprocessing
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import parselmouth
import torch
from parselmouth.praat import call
from scipy.ndimage import median_filter, minimum_filter1d
from scipy.signal import resample_poly
from pizza import filter_reports
from pizza.text import ALWAYS_VOICED, PHONES, SONORANTS, SYMBOL_TO_ID, SYMBOLS, VOWELS

HOP = 256 / 24000
LIMIT = np.log(2) * 2 / 12
OBSTRUENTS = set(PHONES) - set(VOWELS) - set(SONORANTS)


VOICED_IDS = sorted({SYMBOL_TO_ID[v] for v in ALWAYS_VOICED + SONORANTS})


def voiced_like(energy, mel):
    """Frames whose audio could be voicing [T]: louder than ``energy`` -0.3 (normalized; about
    -40 dBFS) and with the low mel bands 2 above the high ones (log units). Vowel and
    sonorant frames pass 94%, voiceless frication 26% (its median tilt is -1.4 against
    vowels' +6), stop closures fail on energy."""
    return (energy > -0.3) & (mel[:, :25].mean(-1) > mel[:, 55:].mean(-1) + 2.0)


def interpolate_pitch(pitch, trusted, default=0.0):
    index = trusted.nonzero().squeeze(1)
    if index.numel() == 0:
        return torch.full_like(pitch, default)
    position = torch.arange(pitch.numel())
    right = torch.searchsorted(index, position).clamp(max=index.numel() - 1)
    left = (torch.searchsorted(index, position, right=True) - 1).clamp(min=0)
    a, b = index[left], index[right]
    span = (b - a).clamp(min=1).float()
    weight = ((position - a).float() / span).clamp(0, 1)
    return pitch[a] * (1 - weight) + pitch[b] * weight


def spans(mask):
    changes = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(changes[::2], changes[1::2])


def pulses(snd, cc):
    """Times of the glottal pulses; a clip without a voiced sound has none."""
    points = call([snd, cc], "To PointProcess (cc)")
    return call(points, "To Matrix").values.ravel() if call(points, "Get number of points") else np.zeros(0)


def pulse_pitch(wave, n):
    snd = parselmouth.Sound(wave, 24000)
    cc = snd.to_pitch_cc(time_step=0.005, pitch_floor=25, pitch_ceiling=650, voicing_threshold=0.4)
    times = pulses(snd, cc)
    t = np.arange(n) * HOP
    k = np.rint((t - cc.x1) / cc.dx).astype(int)
    cand = cc.selected_array[np.clip(k, 0, cc.nx - 1)]
    hz = cand["frequency"]
    dt = np.diff(times)
    if len(dt) < 2:
        return hz, np.zeros(n, bool)
    j = np.clip(np.searchsorted(times, t) - 1, 1, len(dt) - 1)
    ok = (k >= 0) & (k < cc.nx) & (t >= times[1]) & (t <= times[-1]) & (cand["strength"] >= 0.55)
    for interval in [dt[j], dt[j - 1]]:
        ok &= (interval < 0.042) & (np.abs(np.log2(np.maximum(interval * hz, 1e-8))) <= 0.17)
    return hz, ok


OTHER, MODAL, RECOVERED, CREAK, UNKNOWN = range(5)


def wave16k(root, row):
    return resample_poly(torch.load(root / row["path"], weights_only=True)["wave"].float().numpy(), 2, 3)


def finish(job):
    root, row, probs, dest = job
    torch.set_num_threads(1)
    row, rec, hz, strength, cross = probes(root, row)
    return label(row, rec, *classify(row, rec, probs, hz, strength, cross), dest)


def probes(root, row):
    rec = torch.load(root / row["path"], weights_only=True)
    wave = rec["wave"].float().numpy()
    pitch = parselmouth.Sound(wave, 24000).to_pitch_ac(time_step=0.005, pitch_floor=40, pitch_ceiling=500)
    t = np.arange(row["frames"]) * HOP
    k = np.rint((t - pitch.x1) / pitch.dx).astype(int)
    inside = (k >= 0) & (k < pitch.nx)
    selected = pitch.selected_array[np.clip(k, 0, pitch.nx - 1)]
    hz = np.where(inside, selected["frequency"], 0)
    strength = np.where(inside, selected["strength"], 0)
    cc = parselmouth.Sound(wave, 24000).to_pitch_cc(time_step=0.005, pitch_floor=40, pitch_ceiling=500)
    j = np.rint((t - cc.x1) / cc.dx).astype(int)
    candidate = cc.selected_array[np.clip(j, 0, cc.nx - 1)]
    cross = np.where((j >= 0) & (j < cc.nx) & (candidate["strength"] >= 0.65), candidate["frequency"], 0.0)
    return row, rec, hz, strength, cross


def classify(row, rec, probs, hz, strength, cross):
    raw = rec["prosody"].float()
    tracked = rec["periodicity"].numpy() >= 0.30
    gate = voiced_like((raw[:, 2] + 4) / 2, rec["mel"]).numpy()
    gate &= np.repeat(np.isin(row["tokens"], VOICED_IDS), row["durations"])
    t = np.arange(len(hz)) * HOP
    idx = np.clip(np.rint(t / 0.005).astype(int), 0, len(probs) - 1)
    joint = probs[:, :2].min(axis=1)
    persistent = minimum_filter1d(joint, 3, mode="nearest")[idx] >= 0.60
    clear = joint[idx] < 0.25
    # Conservative soft-fall recovery: reliable, locally continuous Praat track.
    ac = (hz >= 50) & (strength >= 0.70)
    prev, nxt = np.r_[hz[0], hz[:-1]], np.r_[hz[1:], hz[-1]]
    stable = ac & (np.abs(np.log2(np.maximum(prev, 1) / np.maximum(hz, 1))) < 0.12)
    stable &= np.abs(np.log2(np.maximum(nxt, 1) / np.maximum(hz, 1))) < 0.12
    agree = (cross >= 50) & (np.abs(np.log2(np.maximum(hz, 1) / np.maximum(cross, 1))) <= 1.5 / 12)
    modal = ac & agree & clear
    recovered = gate & ~tracked & modal & stable
    modal &= ~((~tracked) & gate & ~stable)
    state = np.zeros(len(hz), np.uint8)
    state[gate & ~modal] = UNKNOWN
    state[modal] = MODAL
    state[recovered] = RECOVERED
    state[gate & persistent] = CREAK
    trust = np.isin(state, [MODAL, RECOVERED])
    # The oscillator requires a carrier even where pitch is undefined. Exclude
    # those frames from anchors; neither fine labels nor Paradee validate it.
    anchors = trust
    pitch = torch.from_numpy(np.log(np.maximum(hz, 1.0) / 200)).float()
    curve = interpolate_pitch(pitch, torch.from_numpy(anchors)).numpy()
    return state, curve


def pulse_jitter(wave, state, pitch):
    snd = parselmouth.Sound(wave, 24000)
    cc = snd.to_pitch_cc(time_step=0.005, pitch_floor=25, pitch_ceiling=600, voicing_threshold=0.40)
    times = pulses(snd, cc)
    t = np.arange(len(state)) * HOP
    k = np.rint((t - cc.x1) / cc.dx).astype(int)
    valid = (k >= 0) & (k < cc.nx)
    f = cc.selected_array[np.clip(k, 0, cc.nx - 1)]
    hz = f["frequency"]
    dt = np.diff(times)
    jitter = np.zeros(len(t), np.float32)
    corroborated = np.zeros(len(t), bool)
    if len(dt) > 2:
        i = np.clip(np.searchsorted(times, t) - 1, 1, len(dt) - 1)
        periods = 1 / np.maximum(hz, 1)
        contiguous = (dt[i] < 0.042) & (dt[i - 1] < 0.042) & (t >= times[1]) & (t <= times[-1])
        corroborated = contiguous & (np.abs(np.log(dt[i] / periods)) < 0.35)
        local = np.abs(np.diff(dt)) / ((dt[1:] + dt[:-1]) / 2)
        jitter[corroborated] = median_filter(local, 3, mode="nearest")[i[corroborated] - 1].clip(0, 0.35)
    typical = (
        np.median(200 * np.exp(pitch[(state == 1) | (state == 2)])) if np.any((state == 1) | (state == 2)) else 150.0
    )
    low = valid & corroborated & (state > 0) & (hz < 0.78 * typical) & (f["strength"] >= 0.45)
    # Keep the original modal mask only if the two carrier estimates agree.
    revised = low & ((state >= 3) | (np.abs(np.log(np.maximum(hz, 1) / 200) - pitch) > 0.30))
    state[revised & (state < 3)] = 4
    jitter[~low] = 0
    return state, jitter, low


def label(row, rec, xstate, modal_pitch, dest):
    wave = rec["wave"].float().numpy()
    prev, jitter, low = pulse_jitter(wave, xstate.copy(), modal_pitch)
    hz = 200 * np.exp(rec["prosody"][:, 0].numpy())
    p = rec["periodicity"].numpy()
    rel = Path(row["path"]).with_suffix(".npz")
    n = len(prev)
    assert n == len(hz) == sum(row["durations"])
    phones = np.repeat([SYMBOLS[t] for t in row["tokens"]], row["durations"])
    son = np.isin(phones, VOWELS + SONORANTS)
    obs = np.array([ph in OBSTRUENTS for ph in phones])
    # An aligned consonant onset can precede the acoustic vowel offset.
    edge = np.zeros(n, bool)
    for shift in range(1, 5):
        edge[shift:] |= son[:-shift]
    fixed = p >= 0.30
    singleton = fixed & ~np.r_[False, fixed[:-1]] & ~np.r_[fixed[1:], False] & obs
    fixed[singleton] = False
    hz2, ok = pulse_pitch(wave, n)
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
    curve = np.interp(np.arange(n), anchors, pitch[anchors]) if len(anchors) else np.zeros(n)
    state = np.where(xstate > 0, 4, 0).astype(np.uint8)
    state[source == 1] = 1
    state[source == 2] = 2
    state[xstate == 3] = 3
    # Keep pulse-bridged or interpolated frames outside modal-only losses.
    state[bridge | ((source == 2) & low & (prev >= 3) & (xstate != 3))] = 4
    voice = np.choose(state, [0.0, 1.0, 1.0, 0.8, 0.5]).astype("f")
    voice[(source > 0) & (state == 4)] = 0.95
    voice[bridge] = 1
    isolated = (singleton & ~voiced) | dropped
    voice[isolated] = 0
    state[isolated] = 0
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
            "dropped": int(isolated.sum()),
            "rejected": int(rejected),
            "seams": int(seam.sum()),
            "nonzero_jitter": int((jitter > 0).sum()),
        }
    )
    counts.update({f"state_{i}": int(v) for i, v in enumerate(np.bincount(state, minlength=5))})
    return counts, float(jumps.max(initial=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "deepfry", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.deepfry))
    from models import EncoderClassifier

    (weights,) = (args.deepfry / "models").glob("*220*")
    with torch.serialization.safe_globals(
        [
            (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
            np.dtype,
            np.dtypes.Float64DType,
            np.dtypes.Int64DType,
        ]
    ):
        ck = torch.load(weights, weights_only=True, map_location="cpu")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "annotations.json").exists():
        raise FileExistsError("output already contains a published label set")
    metadata = json.loads((args.features / "annotations.json").read_text())
    root = (args.features / metadata["acoustic_root"]).resolve()
    if not metadata["complete"]:
        raise ValueError("incomplete feature set")
    pool = ProcessPoolExecutor(max(1, os.cpu_count() // 2), mp_context=multiprocessing.get_context("fork"))
    list(pool.map(int, range(256)))  # every worker starts before CUDA does
    model = EncoderClassifier(**ck["model_params"]).eval().cuda()
    model.load_state_dict(ck["net"])
    for split in ("validation", "train"):
        rows = [json.loads(s) for s in (args.features / f"{split}.jsonl").read_text().split("\n") if s]
        counts = Counter()
        peak = 0.0
        with ThreadPoolExecutor(4) as io, torch.inference_mode():

            def creak(pair):
                row, x = pair
                return root, row, model(torch.from_numpy(x)[None, None].cuda())[1].cpu().numpy(), args.output

            waves = io.map(lambda row: (row, wave16k(root, row)), rows, buffersize=12)
            for totals, jump in pool.map(finish, map(creak, waves), buffersize=48):
                counts.update(totals)
                peak = max(peak, jump)
        (args.output / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        print(split, dict(counts), "max seam semitones", peak)
    selection = filter_reports.propagate(args.features, args.output, metadata)
    metadata.pop("label_root", None)  # new sidecars live beside these manifests
    filter_reports.complete(args.output, {**metadata, **selection, "acoustic_root": os.path.relpath(root, args.output)})


if __name__ == "__main__":
    main()
