"""Fold calibration-set moments into v16's style and convolution weights."""
from collections import defaultdict
from dataclasses import replace
import torch
from torch import nn
from torch.nn.utils import parametrize
from voca.styletts import Decoder
from model import RUN, TEACHER, load_model


@torch.no_grad()
def initialize(rows, widths):
    teacher = load_model(TEACHER, 'cuda')
    decoder = teacher.decoder
    for layer in decoder.modules():
        if parametrize.is_parametrized(layer, 'weight'):
            parametrize.remove_parametrizations(layer, 'weight', leave_parametrized=True)
    moments = defaultdict(list)

    def measure(layer, inputs):
        x = inputs[0].float()
        axes = (0, 2) if isinstance(layer, nn.InstanceNorm1d) else tuple(range(x.ndim))
        var, mean = torch.var_mean(x, dim=axes, unbiased=False)
        moments[layer].append((mean, var))

    def affine(layer):
        means, variances = zip(*moments[layer])
        mean, var = torch.stack(means).mean(0), torch.stack(variances).mean(0)
        scale = (var + layer.eps).rsqrt()
        if layer.affine:
            scale = scale * layer.weight
            return scale, layer.bias - mean * scale
        return scale, -mean * scale

    hooks = [m.register_forward_pre_hook(measure) for m in decoder.modules()
             if isinstance(m, (nn.GroupNorm, nn.InstanceNorm1d))]
    for text, cond, style, _ in rows[:128]:
        text, cond, style = (v[None].cuda().float() for v in (text, cond, style))
        x = decoder.features(text, cond, style)
        g = decoder.generator
        g.render(x, style, g.excitation(teacher.frequency(cond[..., 0]), cond[..., 1], x))
    for hook in hooks:
        hook.remove()

    for block in (decoder.encode, *decoder.decode):
        for layer in (block.norm1, block.norm2):
            scale, offset = affine(layer.norm)
            gw, bw = layer.fc.weight.chunk(2)
            gb, bb = layer.fc.bias.chunk(2)
            bw.add_(gw * offset[:, None])
            bb.add_((1 + gb) * offset)
            gw.mul_(scale[:, None])
            gb.copy_((1 + gb) * scale - 1)
    head = decoder.generator.head
    scale, bias = affine(head[1])
    head[0].weight.mul_(scale[:, None, None, None])
    head[0].bias = nn.Parameter(bias)
    for norm, conv in [(b.norm, b.expand) for b in head[2:-2]] + [(head[-2], head[-1])]:
        scale, bias = affine(norm)
        conv.bias.add_(conv.weight[:, :, 0, 0] @ bias)
        conv.weight.mul_(scale[None, :, None, None])

    full = decoder.state_dict()
    results = {}
    for width in widths:
        config = replace(teacher.config, decoder_channels=width, style_generator='wavehax_nonorm')
        student = Decoder(config).cuda()
        for name, target in student.state_dict().items():
            src = full[name]
            for axis, (old, new) in enumerate(zip(src.shape, target.shape)):
                if old == new:
                    continue
                # Preserve skip/conditioning channels and both scale and shift halves.
                if old in (448, 514):
                    indices = [*range(width), *range(448, old)]
                elif old in (896, 1028):
                    half = old // 2
                    keep = [*range(width), *range(448, half)]
                    indices = keep + [half + i for i in keep]
                else:
                    raise ValueError((name, old, new))
                src = src.index_select(axis, torch.tensor(indices, device=src.device))
            target.copy_(src)
        results[width] = student
    return teacher, results
