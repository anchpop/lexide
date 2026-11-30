"""Verify fixed-lookahead prefix agreement and distributed clip levels."""
import json
from unittest.mock import patch
import numpy as np
import soundfile as sf
import torch
from export import FIXTURE
from model import renderer, RUN

@torch.inference_mode()
def main():
    result={}
    def fixture(k,*shape):
        return torch.from_numpy(np.fromfile(FIXTURE/(k+'.bin'),dtype='float32').reshape(shape))
    text,cond,style,noise=[fixture(k,*s) for k,s in [('text',(1,-1,192)),('cond',(1,-1,3)),('style',(1,128)),('noise',(1,1,-1))]]
    teacher = renderer('v16').state_dict()
    for name in ('448','256','pack4'):
        m=renderer(name)
        params = m.state_dict()
        fixed = [key for key in teacher if not key.startswith('decoder.')]
        assert all(torch.equal(params[key], teacher[key]) for key in fixed)
        assert not any(isinstance(layer, (torch.nn.InstanceNorm1d, torch.nn.GroupNorm,
                                         torch.nn.LayerNorm, torch.nn.BatchNorm1d))
                       for layer in m.decoder.modules())
        result[name+'_frozen_tensors'] = len(fixed)
        result[name+'_params'] = sum(p.numel() for p in m.decoder.parameters())
        result[name+'_head_params'] = sum(p.numel() for p in m.decoder.generator.parameters())
        g=m.decoder.generator
        def render(end):
            c=cond[:,:end]
            x=m.decoder.features(text[:,:end],c,style)
            with patch.object(torch,'randn_like',return_value=noise[:,:,:end*256]):
                source=g.excitation(m.frequency(c[...,0]),c[...,1],x)
            return g.render(x,style,source)
        whole=render(165)
        errors=[]
        for n in [23,60,100]:
            a,b=whole[:,:n*256],render(n+42)[:,:n*256]
            errors.append(float(torch.linalg.vector_norm(a-b)/torch.linalg.vector_norm(a)))
        assert max(errors)<1e-4,errors
        result[name+'_prefix_rel_l2']=errors
    db_spreads=[]
    anchor_snr=[]
    for ref in sorted((RUN/'clips').glob('*-v16.wav')):
        waves=[sf.read(str(ref).replace('-v16.wav',f'-{arm}.wav'))[0] for arm in ('v16','448','256','pack4')]
        assert len(set(map(len,waves)))==1 and all(np.isfinite(y).all() for y in waves)
        db=[10*np.log10(np.mean(y*y)) for y in waves]
        db_spreads.append(max(db)-min(db))
        original,_=sf.read(RUN.parent/'eng-decoder-v16-wavehax/comparison'/ref.name)
        scaled=original*(waves[0]@original)/(original@original)
        anchor_snr.append(float(20*np.log10(np.linalg.norm(waves[0])/max(1e-12,np.linalg.norm(waves[0]-scaled)))))
    assert len(db_spreads)==34 and max(db_spreads)<.01
    result.update(max_db_spread=max(db_spreads),minimum_anchor_snr_db=min(anchor_snr))
    (RUN/'verification.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__': main()
