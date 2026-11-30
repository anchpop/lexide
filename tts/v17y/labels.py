"""Refine the v17x carrier with Praat low-CC and pulse interval evidence."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import shutil

import numpy as np
import parselmouth as pm
from parselmouth.praat import call
from scipy.ndimage import median_filter
import torch

HOP = 256 / 24000


def label(args):
    row, features, old, dest = args
    p = Path(row["path"])
    with np.load(old / p.with_suffix(".npz")) as z:
        state, pitch, voice = (z[k] for k in ("state","pitch","voice"))
    snd = pm.Sound(torch.load(features / p, weights_only=True)["wave"].float().numpy(), 24000)
    cc = snd.to_pitch_cc(time_step=.005, pitch_floor=25, pitch_ceiling=600, voicing_threshold=.40)
    pp = call([snd, cc], "To PointProcess (cc)")
    times = call(pp, "To Matrix").values.ravel()
    t = np.arange(len(state))*HOP
    k = np.rint((t-cc.x1)/cc.dx).astype(int)
    valid = (k>=0)&(k<cc.nx)
    f = cc.selected_array[np.clip(k,0,cc.nx-1)]
    hz = f["frequency"]
    dt = np.diff(times)
    jitter = np.zeros(len(t),np.float32)
    corroborated = np.zeros(len(t),bool)
    if len(dt)>2:
        i = np.clip(np.searchsorted(times,t)-1,1,len(dt)-1)
        periods = 1 / np.maximum(hz,1)
        contiguous = (dt[i]<.042)&(dt[i-1]<.042)&(t>=times[1])&(t<=times[-1])
        corroborated = contiguous & (np.abs(np.log(dt[i]/periods))<.35)
        local = np.abs(np.diff(dt)) / ((dt[1:]+dt[:-1])/2)
        jitter[corroborated] = median_filter(local,3,mode="nearest")[i[corroborated]-1].clip(0,.35)
    typical = np.median(200*np.exp(pitch[(state==1)|(state==2)])) if np.any((state==1)|(state==2)) else 150.
    low = valid & corroborated & (state>0) & (hz<.78*typical) & (f["strength"]>=.45)
    # Keep the original modal mask only if the two carrier estimates agree.
    revised = low & ((state>=3)|(np.abs(np.log(np.maximum(hz,1)/200)-pitch)>.30))
    state[revised & (state<3)] = 4
    trusted = (state==1)|(state==2)
    anchor = trusted | revised
    if anchor.any():
        pitch[revised] = np.log(hz[revised]/200)
        pitch = np.interp(t,t[anchor],pitch[anchor]).astype("f")
    voice[revised] = .95
    jitter[~low] = 0
    out = dest / p.with_suffix(".npz")
    out.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out,state=state,pitch=pitch,voice=voice,jitter=jitter,low=low)
    return [len(t),low.sum(),revised.sum(),(jitter>0).sum(), (low & (hz<50)).sum()]


def main():
    parser=argparse.ArgumentParser()
    for name in ("features","old","dest"): parser.add_argument(name,type=Path)
    a=parser.parse_args()
    a.dest.mkdir(exist_ok=True)
    for split in ("validation","train"):
        manifest=a.old/f"{split}.jsonl"
        shutil.copy(manifest,a.dest)
        rows=list(map(json.loads,manifest.read_text().splitlines()))
        with ProcessPoolExecutor(8) as pool:
            counts=sum(np.array(v) for v in pool.map(label,((r,a.features,a.old,a.dest) for r in rows),chunksize=12))
        stats=dict(zip(("frames","low","reanchored","nonzero_jitter","sub50"),counts.tolist()))
        (a.dest/f"{split}-stats.json").write_text(json.dumps(stats))
        print(split,stats,flush=True)
    (a.dest/"praat-ac-cc.complete").touch()
if __name__=="__main__": main()
