"""Export the frozen Pizza v20 text encoder, decoder and optional parity fixture.

Run with the v20 training package (voca) on PYTHONPATH, torch and safetensors.
No audio normalization or trimming: the fixture is the raw 24 kHz output.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from voca.speak import load_model


@torch.inference_mode()
def fixture(m, row, output):
    seq = torch.tensor(row['seq']).reshape(1, -1, 8)
    dur = torch.tensor(row['durations']).reshape(1, -1)
    ctrl = torch.tensor(row['controls'], dtype=torch.float32).reshape(1, -1, 4)
    sp = torch.tensor([row['speaker']])
    tok = seq[..., 0]
    hidden, mask = m.encode(tok, seq[..., 2:], torch.tensor([tok.size(1)]), sp)
    index, _, _ = m.align(dur, mask)
    text = m.decoder_text(hidden, tok, dur, index, torch.arange(index.shape[1])[None])
    style = m.style[sp]
    trunk = m.decoder.features(text, ctrl[..., :3], style)
    g = m.decoder.generator
    h = g.blocks(g.input(trunk).transpose(1, 2))
    a = g.controls(h).reshape(-1, 641)
    a[:, 640] *= .025
    b = g.short(h).reshape(-1, 24)
    torch.manual_seed(0)
    src = g.excitation(m.frequency(ctrl[..., 0]), ctrl[..., 1], trunk, jitter=ctrl[..., 3], seed=0)
    wave = g.render(trunk, style, src)
    tensors = dict(seq=seq, durations=dur, controls=ctrl, speaker=sp, hidden=hidden,
                   text=text, trunk=trunk.transpose(1, 2), a=a, b=b, src=src, wave=wave)
    save_file({k: v.float().contiguous() for k, v in tensors.items()}, output,
              metadata={"manifest": "{}"})


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('directory', type=Path)
    p.add_argument('--parity', type=Path, help='prosody parity JSON array; use the first case')
    args = p.parse_args()
    m = load_model(args.checkpoint).eval()
    c = m.config
    assert (c.style_generator, c.sample_rate, c.hop, c.pitch_reference_hz, c.f0_min) == ('paradee_v20', 24000, 256, 200, 25)
    assert m.front is None and c.hints
    keep = {'tokens', 'stress', 'tone', 'accent', 'pos', 'rarity', 'boundary', 'voices',
            'encoder', 'frame_place', 'decoder'}
    data = {k: v for k, v in m.state_dict().items() if k.split('.')[0] in keep}
    data['phone_tokens'] = m.phone_tokens
    # Inference has just six fixed speaker styles. Fold each affine modulation once.
    for name, layer in m.decoder.named_modules():
        if name.endswith('.fc'):
            prefix = 'decoder.' + name
            del data[prefix + '.weight'], data[prefix + '.bias']
            data[prefix] = layer(m.style)
    for name, value in m.decoder.generator.named_buffers():
        data['decoder.generator.' + name] = value
    manifest = dict(speakers=c.speakers, sampleRate=c.sample_rate, hop=c.hop,
                    sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
    args.directory.mkdir(parents=True, exist_ok=True)
    save_file({'render.' + k: v.float().contiguous() for k, v in data.items()},
              args.directory / 'render.safetensors', metadata={'manifest': json.dumps(manifest)})
    if args.parity:
        fixture(m, json.loads(args.parity.read_text())[0], args.directory / 'render-parity.safetensors')


if __name__ == '__main__':
    main()
