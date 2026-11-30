import json,sys
from pathlib import Path

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.optimize import minimize
from scipy.special import logsumexp
import torch
from .ending import rhymes,Endings,KNOTS,MODES


def main(root,config):
    speakers=json.loads(config.read_text())["speakers"]
    head=Endings(len(speakers))
    examples={sp:[] for sp in speakers}
    for row in map(json.loads,(root/'train.jsonl').read_text().splitlines()):
        with np.load((root/row['path']).with_suffix('.npz')) as z:
            pitch,gate,jitter=z['pitch'],z['low'],z['jitter']
        for a,b,x in rhymes(row['tokens'],row['durations'],[s[0] for s in row['lexical']]):
            knots=np.linspace(a,b-1,KNOTS)
            profile=np.stack([np.interp(knots,np.arange(a,b),arr[a:b]) for arr in (gate,pitch,jitter)])
            examples[row['speaker']].append((x,profile))
    stats={}
    for i,sp in enumerate(speakers):
        x,profiles=map(np.stack,zip(*examples[sp]))
        gate,pitch,jitter=profiles.transpose(1,0,2)
        active=(gate>.5).sum(1)>=3
        data=np.concatenate((gate,gate*pitch,gate*jitter*4),1)[active]
        centers,labels=kmeans2(data,MODES-1,iter=50,minit='++',seed=19)
        classes=np.zeros(len(x),int)
        classes[active]=labels+1
        for j,center in enumerate(centers):
            nearest=np.square(data-center).sum(1).argmin()
            head.profiles[i,j+1]=torch.tensor(profiles[active][nearest])
        y=np.eye(MODES)[classes]
        def loss(w):
            W=w.reshape(MODES,-1)
            logits=x@W.T
            logp=logits-logsumexp(logits,axis=1,keepdims=True)
            return -(logp*y).sum()+.5*w@w, ((np.exp(logp)-y).T@x+W).ravel()
        fit=minimize(loss,np.zeros(MODES*x.shape[1]),method='L-BFGS-B',jac=True,options={'maxiter':400})
        head.weights[i]=torch.tensor(fit.x.reshape(MODES,-1))
        stats[sp]=dict(count=len(x),active=int(active.sum()),classes=np.bincount(classes,minlength=MODES).tolist())
    torch.save(head.state_dict(),root/'endings.pt')
    (root/'ending-stats.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__': main(*map(Path,sys.argv[1:]))
