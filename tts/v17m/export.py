"""Export trained renderer stages on the v17 report's fixed 165-frame WASM fixture."""
import sys
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize
from scripts.export_onnx import Render
from model import RUN, renderer

FIXTURE=RUN.parent/'eng-decoder-v17-small/pipeline/v16/matched'


class Trunk(nn.Module):
    def __init__(self,m):
        super().__init__()
        self.d=m.decoder
    def forward(self,text,cond,style):
        return self.d.features(text,cond,style)


class Head(Render):
    def forward(self,x,cond,noise):
        m=self.model
        g=m.decoder.generator
        with patch.object(torch,'randn_like',return_value=noise):
            source=g.excitation(m.frequency(cond[...,0]),cond[...,1],x)
        pad=g.hop//2
        real,imag=F.conv1d(F.pad(source[:,None],(pad,pad)),self.analysis,stride=g.hop).chunk(2,dim=1)
        planes=torch.stack((real,imag,g.prior(real),g.prior(imag),g.condition(x)),dim=1)
        spec=g.head(planes).flatten(1,2)
        wave=F.conv_transpose1d(spec,self.synthesis,stride=g.hop)
        env=F.conv_transpose1d(torch.ones_like(spec[:,:1]),g.window.square()[None,None],stride=g.hop)
        return (wave/env.clamp_min(1e-10))[:,0,pad:-pad]


class Full(nn.Module):
    def __init__(self,trunk,head):
        super().__init__()
        self.trunk,self.head=trunk,head
    def forward(self,text,cond,style,noise):
        return self.head(self.trunk(text,cond,style),cond,noise)


def sinc(x):
    y=torch.pi*x
    return torch.where(y.abs()<1e-4,1-y.square()/6,y.sin()/torch.where(y==0,1.,y))


@torch.inference_mode()
def export(name):
    folder=RUN/'wasm'/name
    folder.mkdir(parents=True,exist_ok=True)
    m=renderer(name)
    for l in m.modules():
        if isinstance(l,nn.InstanceNorm1d):
            l.weight=nn.Parameter(torch.ones(l.num_features))
            l.bias=nn.Parameter(torch.zeros(l.num_features))
        if parametrize.is_parametrized(l,'weight'):
            parametrize.remove_parametrizations(l,'weight',leave_parametrized=True)
    args={k:torch.from_numpy(np.fromfile(FIXTURE/(k+'.bin'),dtype='float32').reshape(shape)) for k,shape in
          [('text',(1,-1,192)),('cond',(1,-1,3)),('style',(1,128)),('noise',(1,1,-1))]}
    trunk,head=Trunk(m),Head(m)
    x=trunk(args['text'],args['cond'],args['style'])
    with patch.object(torch,'randn_like',return_value=args['noise']):
        g=m.decoder.generator
        source=g.excitation(m.frequency(args['cond'][...,0]),args['cond'][...,1],x)
        native=g.render(x,args['style'],source)
    native.numpy().tofile(folder/'native.bin')
    with patch.object(torch,'sinc',sinc):
        for stage,module,inputs,output in [('trunk',trunk,{k:args[k] for k in ('text','cond','style')},'x'),
                   ('head',head,dict(x=x,cond=args['cond'],noise=args['noise']),'audio'),
                   ('full',Full(trunk,head),args,'audio')]:
            torch.onnx.export(module.eval(),tuple(inputs.values()),folder/(stage+'.onnx'),dynamo=False,
                              opset_version=18,input_names=list(inputs),output_names=[output])

if __name__=='__main__':
    for name in sys.argv[1:]: export(name)
