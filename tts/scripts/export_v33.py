"""Export v33 from exactly one training lineage. Set PIZZA_TINY to its BERT-Tiny directory.

For a public bundle pass both --public-encoder and --heteronyms; without the
student this exports the teacher, e.g. for generating adaptation inputs.
"""
import argparse
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from export_v32 import write

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pizza import tiny, v33
from pizza.text import LEXICAL, frontend_spec
from pizza.v33_data import digest
from pizza.v33_renderer import load_renderer
from plain.stock_espeak import parser_spec


def renderer_weights(renderer):
    data = dict(renderer.state_dict())
    del data['style']
    data['phone_tokens'] = renderer.phone_tokens
    for name, layer in renderer.decoder.named_modules():
        if name.endswith('.fc'):
            prefix = 'decoder.' + name
            del data[prefix + '.weight'], data[prefix + '.bias']
            data[prefix] = layer(renderer.style)
    for name, value in renderer.decoder.generator.named_buffers():
        data['decoder.generator.' + name] = value
    return {'render.' + k: v.float().contiguous() for k, v in data.items()}


def student(path, weights, manifest):
    with safe_open(path, framework='pt') as f:
        meta = json.loads(f.metadata()['manifest'])
        if (meta['hints'] is not False or meta['bert'] != digest(tiny.root() / 'model.safetensors')
                or meta['tiny_sha256'] != manifest['tinySha256'] or meta['parents'] != manifest['parents']
                or meta['heads_sha256'] != manifest['headsSha256']):
            raise ValueError('Encoder was not adapted on this speech stack, BERT and classifier')
        if set(f.keys()) != {name for name in weights if name.startswith('encoder.')}:
            raise ValueError('Require exactly one complete shared student encoder')
        for name in f.keys():
            value = f.get_tensor(name)
            if value.shape != weights[name].shape:
                raise ValueError(f'Bad student shape: {name}')
            weights[name] = value
    manifest.update(hints=False, publicEncoder=digest(path))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('codec', 'predictor', 'corrector', 'renderer', 'out'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--heteronyms', type=Path)
    parser.add_argument('--public-encoder', type=Path)
    parser.add_argument('--int8', action='store_true')
    args = parser.parse_args()
    if args.public_encoder and not args.heteronyms:
        parser.error('--public-encoder requires --heteronyms')
    torch.set_num_threads(2)
    identity = tiny.fingerprint()
    parents = {}
    models = []
    for stage in ('codec', 'predictor', 'corrector'):
        path = getattr(args, stage)
        ck = torch.load(path, weights_only=True, map_location='cpu')
        if stage == 'codec':
            corpus = ck['manifest_sha256']
            encoder = ck['parents']['encoder.pt']
        if (ck['tiny_sha256'] != identity or ck['manifest_sha256'] != corpus
                or ck['parents'] != {'encoder.pt': encoder, **parents}):
            raise ValueError(f'Mismatched {stage} provenance')
        models.append(v33.load(path, stage))
        parents[stage + '.pt'] = digest(path)
    codec, predictor, corrector = models
    renderer = load_renderer(args.renderer, args.codec)
    parents['renderer.pt'] = digest(args.renderer)
    c = codec.config
    if tuple(c.speakers) != renderer.config.speakers or frontend_spec()['language'] != 'eng':
        raise ValueError('Incompatible speakers or frontend')
    manifest = dict(sharedEncoder=True, hints=True, parents=parents, tinySha256=identity,
                    speakers=c.speakers, frontend=frontend_spec(), espeak=parser_spec('eng'), lexical=list(LEXICAL),
                    bertVocab=(tiny.root() / 'vocab.txt').read_text(encoding='utf-8').splitlines(),
                    maxTokens=c.max_tokens, maxFrames=c.max_frames, sampleRate=c.sample_rate, hop=c.hop)
    keep = ('encoder.', 'style.', 'codec.bert.', 'codec.dec.', 'codec.expand.', 'codec.head.',
            'codec.pos.', 'codec.predict.', 'codec.style.', 'codec.text.')
    weights = {k: v for k, v in codec.state_dict().items()
               if k.startswith(keep) or k in ('codec.mean', 'codec.scale')}
    weights.update({'prior.' + k: v for k, v in predictor.state_dict().items()})
    weights.update({'fix.' + k: v for k, v in corrector.state_dict().items()})
    weights.update({k: v for k, v in load_file(tiny.root() / 'model.safetensors').items()
                    if k.startswith(('bert.embeddings.', 'bert.encoder.'))})
    weights.update(renderer_weights(renderer))
    if args.heteronyms:
        heads = json.loads(args.heteronyms.read_bytes())
        if heads['language'] != 'eng' or not isinstance(heads['heads'], dict):
            raise ValueError('Expected English pronunciation heads')
        manifest.update(heteronyms=heads, headsSha256=digest(args.heteronyms))
    if args.public_encoder:
        student(args.public_encoder, weights, manifest)
    write(args.out, weights, manifest, args.int8)


if __name__ == '__main__':
    main()
