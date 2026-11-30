"""Build frame-aligned phonation sidecars for a deterministic six-voice training subset."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import parselmouth
from scipy.ndimage import minimum_filter1d
from scipy.signal import resample_poly
import torch
from voca.data import ALWAYS_VOICED_IDS, SONORANT_IDS, voiced_like, interpolate_pitch

RATE, HOP = 24000, 256
OTHER, MODAL, RECOVERED, CREAK, UNKNOWN = range(5)


def probes(pair):
    root, row = pair
    rec = torch.load(root / row['path'], weights_only=True)
    wave = rec['wave'].float().numpy()
    pitch = parselmouth.Sound(wave, RATE).to_pitch_ac(time_step=.005, pitch_floor=40, pitch_ceiling=500)
    t = np.arange(row['frames']) * HOP / RATE
    k = np.rint((t - pitch.x1) / pitch.dx).astype(int)
    inside = (k >= 0) & (k < pitch.nx)
    selected = pitch.selected_array[np.clip(k, 0, pitch.nx-1)]
    hz = np.where(inside, selected['frequency'], 0)
    strength = np.where(inside, selected['strength'], 0)
    cc = parselmouth.Sound(wave, RATE).to_pitch_cc(time_step=.005,pitch_floor=40,pitch_ceiling=500)
    j = np.rint((t-cc.x1)/cc.dx).astype(int)
    candidate = cc.selected_array[np.clip(j,0,cc.nx-1)]
    cross = np.where((j>=0)&(j<cc.nx)&(candidate['strength']>=.65),candidate['frequency'],0.)
    return row, rec, resample_poly(wave, 2, 3), hz, strength, cross


def classify(row, rec, probs, hz, strength, cross):
    raw = rec['prosody'].float()
    tracked = rec['periodicity'].numpy() >= .30
    gate = voiced_like((raw[:, 2]+4)/2, rec['mel']).numpy()
    gate &= np.repeat(np.isin(row['tokens'], list(ALWAYS_VOICED_IDS | SONORANT_IDS)), row['durations'])
    t = np.arange(len(hz)) * HOP / RATE
    idx = np.clip(np.rint(t/.005).astype(int), 0, len(probs)-1)
    joint = probs[:, :2].min(axis=1)
    persistent = minimum_filter1d(joint, 3, mode='nearest')[idx] >= .60
    clear = joint[idx] < .25
    # Conservative soft-fall recovery: reliable, locally continuous Praat track.
    ac = (hz >= 50) & (strength >= .70)
    prev, nxt = np.r_[hz[0], hz[:-1]], np.r_[hz[1:], hz[-1]]
    stable = ac & (np.abs(np.log2(np.maximum(prev,1)/np.maximum(hz,1))) < .12)
    stable &= np.abs(np.log2(np.maximum(nxt,1)/np.maximum(hz,1))) < .12
    agree = (cross >= 50) & (np.abs(np.log2(np.maximum(hz,1)/np.maximum(cross,1))) <= 1.5/12)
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
    pitch = torch.from_numpy(np.log(np.maximum(hz,1.)/200)).float()
    curve = interpolate_pitch(pitch, torch.from_numpy(anchors)).numpy()
    voice = np.zeros(len(hz), np.float32)
    voice[trust] = 1.
    voice[state == UNKNOWN] = .5
    voice[state == CREAK] = .8
    return state, curve, voice


def main():
    p = argparse.ArgumentParser()
    for name in ('features','deepfry','output'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    sys.path.insert(0,str(a.deepfry))
    from models import EncoderClassifier
    weights=next((a.deepfry/'models').glob('*220*'))
    with torch.serialization.safe_globals([(np._core.multiarray.scalar,'numpy.core.multiarray.scalar'),np.dtype,np.dtypes.Float64DType,np.dtypes.Int64DType]):
        ck=torch.load(weights,weights_only=True,map_location='cpu')
    model=EncoderClassifier(**ck['model_params']).eval().cuda()
    model.load_state_dict(ck['net'])
    a.output.mkdir(exist_ok=True)
    for split in ('validation','train'):
        rows=[json.loads(s) for s in (a.features/f'{split}.jsonl').read_text().split('\n') if s]
        if split=='train':
            rows=sorted(rows,key=lambda r:hashlib.sha256(r['id'].encode()).digest())
            counts=Counter()
            chosen=[]
            for r in rows:
                if counts[r['speaker']] < 1536:
                    chosen.append(r)
                    counts[r['speaker']]+=1
            rows=chosen
        (a.output/f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        totals=np.zeros((2,5),np.int64)
        with ThreadPoolExecutor(4) as workers, torch.inference_mode():
            for i,(row,rec,x,hz,strength,cross) in enumerate(workers.map(probes,((a.features,r) for r in rows),buffersize=12)):
                _,prob=model(torch.from_numpy(x)[None,None].cuda())
                state,pitch,voice=classify(row,rec,prob.cpu().numpy(),hz,strength,cross)
                f=a.output/Path(row['path']).with_suffix('.npz')
                f.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(f,state=state,pitch=pitch,voice=voice)
                totals[0]+=np.bincount(state,minlength=5)
                totals[1]+=np.bincount(state[np.r_[True,state[1:]!=state[:-1]]],minlength=5)
                if i%500==0: print(split,i,flush=True)
        (a.output/f'{split}-stats.json').write_text(json.dumps(dict(items=len(rows),frames=totals[0].tolist(),spans=totals[1].tolist())))
if __name__=='__main__':main()
