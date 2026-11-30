import json
from unittest.mock import patch
import numpy as np
import soundfile as sf
import torch
from model import RUN, renderer
from voca.text import VOWELS, SYMBOL_TO_ID
from voca.speak import STOP_PAUSE, COMMA_PAUSE, leading_silence


def cycle_correlations(clips, tokens, durations, cond, hz, trim):
    """Six cycles within one predicted vowel, sampled on a common phase grid."""
    hop, rate = 256, 24000
    samples = np.arange(len(hz)*hop)
    frame_centers = (np.arange(len(hz))+.5)*hop-.5
    phase = np.cumsum(np.exp(np.interp(samples, frame_centers, np.log(hz))))/rate
    vowel_ids = {SYMBOL_TO_ID[p] for p in VOWELS}
    edges = np.r_[0, durations.cumsum()]
    scores = {k:[] for k in clips}
    for i,tok in enumerate(tokens):
        if tok not in vowel_ids: continue
        for frame in range(edges[i], edges[i+1]):
            if cond[frame,1] <= .8: continue
            center = phase[frame*hop+hop//2]
            if center-3 < phase[max(trim,edges[i]*hop)] or center+3 > phase[edges[i+1]*hop-1]:
                continue
            grid = np.interp(center-3+np.arange(6*256)/256, phase, samples)-trim
            for k,audio in clips.items():
                y = np.interp(grid,np.arange(len(audio)),audio)
                scores[k].append(float(np.corrcoef(y[:-256],y[256:])[0,1]))
    return scores


@torch.inference_mode()
def main():
    panel=json.loads((RUN.parent/'v15-listen/items.json').read_text())
    inputs=json.loads((RUN.parent/'eng-decoder-v17-small/pipeline/panel.json').read_text())
    models={name:renderer(name) for name in ('v16','448','256','pack4')}
    m=models['v16']
    out=RUN/'clips'
    out.mkdir(exist_ok=True)
    records=[]
    cycles=[]
    voiced_gains={k:[] for k in models}
    for i,(item,p) in enumerate(zip(panel,inputs,strict=True),1):
        assert item['id']==p['id'] and item['seeds'][0]==p['take']
        tokens,lexical=torch.tensor(p['tokens']),torch.tensor(p['lexical'])
        capture=[]
        orig=m.decoder.features
        def grab(*args):
            capture.append(args)
            return orig(*args)
        with patch.object(m.decoder,'features',grab):
            ref,_,details=m.synthesize(tokens,lexical,torch.tensor([tokens.size(1)]),
                torch.tensor([m.config.speakers.index(item['speaker'])]),take=p['take'],pitch_range=p['pitch_range'],
                comma_pause=COMMA_PAUSE,stop_pause=STOP_PAUSE)
        (text,cond,style),=capture
        duration=details['durations'][0].numpy()
        trim=leading_silence(ref[0].numpy(),duration,tokens[0].tolist(),m)*m.config.hop
        noise=torch.randn(1,1,ref.numel(),generator=torch.Generator().manual_seed(0))
        clips={}
        for name,model in models.items():
            x=model.decoder.features(text,cond,style)
            g=model.decoder.generator
            voice = cond[...,1]
            gains = g.source_gains(torch.cat((x, voice[:,None]), dim=1))[:,0]
            if g.packed:
                floor = .2 * voice
                gains = floor + torch.nn.functional.softplus(gains-floor, beta=16)
            voiced_gains[name].extend(gains[voice > .8].abs().tolist())
            with patch.object(torch,'randn_like',return_value=noise):
                wave=g.render(x,style,g.excitation(model.frequency(cond[...,0]),cond[...,1],x))
            if name=='v16': assert torch.equal(wave,ref)
            clips[name]=wave[0,trim:].numpy().astype(np.float64)
        cycles.append(cycle_correlations(clips,tokens[0].tolist(),duration,cond[0].numpy(),
                                          m.frequency(cond[...,0])[0].numpy(),trim))
        rms={k:float(np.mean(y*y)**.5) for k,y in clips.items()}
        assert min(rms.values())>1e-5
        peak=max(np.abs(y).max()/rms[k] for k,y in clips.items())
        level=min(rms['v16'],.98/peak)
        for k,y in clips.items():
            sf.write(out/f'{i:02}-{item["id"]}-{k}.wav',y*(level/rms[k]),24000)
        records.append(dict(item=i,frames=len(cond[0]),trim_samples=trim,rms=rms,matched_rms=level))
    (RUN/'median-voiced-gains.json').write_text(json.dumps({k:float(np.median(v)) for k,v in voiced_gains.items()}))
    (RUN/'cycles.json').write_text(json.dumps(cycles,allow_nan=False))
    (RUN/'levels.json').write_text(json.dumps(records,indent=1))

if __name__=='__main__': main()
