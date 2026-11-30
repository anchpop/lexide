"""A sampled mixture of normalized final-rhyme trajectories."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from voca.data import VOWEL_IDS, SONORANT_IDS
from voca.text import SYMBOLS, PHRASE_BREAKS

KNOTS, MODES, CONTEXT = 12, 6, 9


def rhymes(tokens, durations, stress):
    edges=np.r_[0,np.cumsum(durations)]
    vowel=None
    for boundary,phone in enumerate([*tokens,None]):
        if phone in VOWEL_IDS:
            vowel=boundary
        if phone is not None and SYMBOLS[phone] not in PHRASE_BREAKS:
            continue
        if vowel is None:
            continue
        stop=vowel+1
        while stop<boundary and tokens[stop] in SONORANT_IDS:
            stop+=1
        a,b=int(edges[vowel]),int(edges[stop])
        if b-a>=3:
            mark=SYMBOLS[phone] if phone is not None else "."
            context=[1.,mark=="?",mark=="!",mark in (",",";",":","—"),stop>vowel+1,
                     min(2.,math.log1p(b-a)/3),stress[vowel]>0,stop<boundary,
                     min(2.,math.log1p(durations[vowel])/3)]
            yield a,b,context
        vowel=None


class Endings(nn.Module):
    def __init__(self, speakers):
        super().__init__()
        self.register_buffer("profiles", torch.zeros(speakers,MODES,3,KNOTS))
        self.register_buffer("weights", torch.zeros(speakers,MODES,CONTEXT))

    def forward(self,pitch,tokens,durations,lexical,speaker,generator,variety):
        result=pitch.clone()
        jitter=torch.zeros_like(pitch)
        profiles=self.profiles[speaker]
        for a,b,x in rhymes(tokens.tolist(),durations.tolist(),lexical[:,0].tolist()):
            logits=self.weights[speaker] @ pitch.new_tensor(x)
            mode=(torch.multinomial((logits/max(.05,variety)).softmax(0),1,generator=generator)
                  if variety>0 else logits.argmax().reshape(1))
            gate,target,amount=F.interpolate(profiles[mode],size=b-a,mode="linear",align_corners=True)[0]
            edge=torch.arange(1,b-a+1,device=pitch.device)/2
            gate=gate*edge.minimum(edge.flip(0)).clamp_max(1)
            result[:,a:b]=pitch[:,a:b].lerp(target[None],gate)
            jitter[:,a:b]=gate*amount
        return result,jitter
