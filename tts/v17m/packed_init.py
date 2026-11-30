"""Reuse the narrow arm's distilled trunk and the folded v16 head in both bands."""
from dataclasses import replace
import torch
from voca.styletts import Decoder
from voca.train import export_model
from model import RUN, load_model


@torch.no_grad()
def main():
    model = load_model(RUN/'256/warm.pt')
    old = model.decoder
    model.config = replace(model.config, style_generator='wavehax_pack4_fixed')
    model.decoder = Decoder(model.config)
    src = old.state_dict()
    for key, dst in model.decoder.state_dict().items():
        if not key.startswith('generator.head.high.'):
            dst.copy_(src[key.replace('head.low.', 'head.')])
    low = old.generator.head
    high = model.decoder.generator.head.high
    # Dense input/output maps start block diagonal. Each offset initially uses v16.
    for target, source in [(high[0], low[0]), (high[-1], low[-1])]:
        target.weight.zero_()
        n, c = source.weight.shape[:2]
        for j in range(4):
            target.weight[j*n:(j+1)*n, j*c:(j+1)*c].copy_(source.weight)
        target.bias.copy_(source.bias.repeat(4))
    for block, orig in zip(high[1:-1], low[2:8], strict=True):
        for kind in ('expand', 'contract'):
            dst, source = getattr(block,kind), getattr(orig,kind)
            dst.weight.copy_(source.weight.repeat(4,1,1,1))
            dst.bias.copy_(source.bias.repeat(4))
        block.scale.copy_(orig.scale.repeat(1,4,1,1))
        # Project the 7x7 kernel to the nearest 3x3 high-band taps.
        kernel = orig.depthwise.weight
        for i, fr in enumerate((slice(0,2),slice(2,5),slice(5,7))):
            for j, ts in enumerate((slice(0,3),slice(3,4),slice(4,7))):
                block.depthwise.weight[:,:,i,j].copy_(kernel[:,:,fr,ts].sum((2,3)).repeat(4,1))
    out = RUN/'pack4'
    out.mkdir(exist_ok=True)
    step = torch.load(RUN/'256/warm.pt',weights_only=True,map_location='cpu')['step']
    if step != 14000:
        raise ValueError(f'expected final regression checkpoint, got {step}')
    export_model(model,out/'warm.pt',step)


if __name__ == '__main__':
    main()
