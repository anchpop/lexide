"""Bundle the frozen English Pizza v32 inference graph; see V32_EXPORT.md."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

# Preserve the exact selected research weights, not a moving 'latest' snapshot.
SHA256 = {
    'codec': '45d47aa087e608e63bb033ed89785a4b68d1a427d50618cec64983360c0568b7',
    'predictor': 'c25e271d051aaeb269a1522033b64ee4fe83e53389e959ffb58fbb9420c8facf',
    'corrector': '5713b7dd9ba0ca016bb65ba5f7f5a6507718d21bda96f5d8bfc9d79d92763630',
    'bert': '7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414',
    'vocab': '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3',
}


def inputs(root):
    tiny = root / 'lexide-v23/tiny'
    files = dict(codec=root / 'lexide-lambda-v29/results/a/step-30000.pt',
                 predictor=root / 'lexide-v29d/local/step-7000.pt',
                 corrector=root / 'lexide-v32/local/best.pt',
                 bert=tiny / 'model.safetensors', vocab=tiny / 'vocab.txt')
    for key, path in files.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[key]:
            raise ValueError(f'Wrong {key} artifact: {path}')
    return files


def collect(files):
    from voca.text import LEXICAL, frontend_spec
    from stock_espeak import parser_spec

    codec, prior, fix = (torch.load(files[k], map_location='cpu', weights_only=True)
                         for k in ('codec', 'predictor', 'corrector'))
    config = codec['config']
    manifest = dict(speakers=config['speakers'], frontend=frontend_spec(), espeak=parser_spec('eng'),
                    lexical=list(LEXICAL),
                    bertVocab=files['vocab'].read_text(encoding='utf-8').splitlines(),
                    maxTokens=config['max_tokens'], maxFrames=config['max_frames'],
                    sampleRate=config['sample_rate'], hop=config['hop'], hints=config['hints'])
    if manifest['frontend']['language'] != 'eng' or len(manifest['bertVocab']) != 30522:
        raise ValueError('Expected English frontend and BERT-Tiny uncased vocabulary')
    # Exclude the VAE posterior path (training only), BERT pooler and MLM/NSP heads.
    keep = ('encoder.', 'style.', 'codec.bert.', 'codec.dec.', 'codec.expand.', 'codec.head.',
            'codec.pos.', 'codec.predict.', 'codec.style.', 'codec.text.')
    weights = {k: v for k, v in codec['model'].items()
               if k.startswith(keep) or k in ('codec.mean', 'codec.scale')}
    weights.update({'prior.' + k: v for k, v in prior['model'].items()})
    weights.update({'fix.' + k: v for k, v in fix['model'].items()})
    weights.update({k: v for k, v in load_file(files['bert']).items()
                    if k.startswith(('bert.embeddings.', 'bert.encoder.'))})
    if len(weights) != 293:
        raise ValueError('Incomplete or incompatible v32 prosody weights')
    return weights, manifest


def merge(weights, manifest, renderer):
    with safe_open(renderer, framework='pt') as f:
        metadata = json.loads(f.metadata()['manifest'])
        expected = '6a9c14b4ed56e2efd1c513744df9069153523d49f977ea901d0a5374597a01db'
        if metadata.get('sha256') != expected or len(f.keys()) != 160:
            raise ValueError('Expected the selected v20 renderer and its complete inference weights')
        for key in f.keys():
            if not key.startswith('render.'):
                raise ValueError(f'Unexpected renderer tensor {key}')
            weights[key] = f.get_tensor(key)
    for key, value in metadata.items():
        if key in manifest and json.loads(json.dumps(manifest[key])) != value:
            raise ValueError(f'Renderer and prosody disagree on {key}')
        manifest[key] = value


def public_encoders(weights, manifest, path, heads_digest):
    # This option operates on the verified F32 v32 teacher, never an int8 copy.
    with safe_open(path, framework='pt') as f:
        meta = json.loads(f.metadata()['manifest'])
        if (meta['hints'] is not False or meta['bert'] != SHA256['bert']
                or meta['heads_sha256'] != heads_digest
                or meta['teacher_sha256'] != 'bf7ea26de68a842cd300ddf755550b1e1cbc0e3c0ddd774fa31c6963ed326d7e'):
            raise ValueError('Public encoders do not match v32, BERT or the pronunciation heads')
        prefixes = ('encoder.', 'render.tokens.', 'render.stress.', 'render.tone.', 'render.accent.',
                    'render.pos.', 'render.rarity.', 'render.boundary.', 'render.voices.', 'render.encoder.')
        shapes = {k: v.shape for k, v in weights.items() if k.startswith(prefixes)}
        shapes.update({'encoder.tiny.weight': (128, 128), 'render.tiny.weight': (192, 128)})
        if set(f.keys()) != set(shapes):
            raise ValueError('Expected exactly both public encoders and their BERT projections')
        for name, shape in shapes.items():
            tensor = f.get_tensor(name)
            if tensor.shape != shape:
                raise ValueError(f'Invalid public encoder shape: {name}')
            weights[name] = tensor
    manifest.update(hints=False, publicEncoders=hashlib.sha256(path.read_bytes()).hexdigest())


def quantize(weights):
    # Symmetric signed blocks, contiguous in storage order. Leave small tensors,
    # biases and normalization parameters untouched.
    result = {}
    for name, tensor in weights.items():
        if tensor.ndim < 2 or tensor.numel() < 4096 or tensor.numel() % 64:
            result[name] = tensor
            continue
        blocks = tensor.reshape(-1, 64)
        scale = blocks.abs().amax(dim=1) / 127
        scale[scale == 0] = 1
        result[name + '.scale64'] = scale
        result[name] = (blocks / scale[:, None]).round().clamp(-127, 127).to(torch.int8).view_as(tensor)
    return result


def write(path, weights, manifest, int8=False):
    for name, tensor in weights.items():
        if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
            raise ValueError(f'Invalid f32 weights: {name}')
    if int8:
        weights = quantize(weights)
    meta = {'manifest': json.dumps(manifest, ensure_ascii=False, separators=(',', ':'))}
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        save_file(weights, temp, metadata=meta)
        with safe_open(temp, framework='pt') as f:
            if f.metadata() != meta or set(f.keys()) != set(weights):
                raise ValueError('Corrupt manifest or weight index')
            for name, tensor in weights.items():
                if not torch.equal(f.get_tensor(name), tensor):
                    raise ValueError(f'Corrupt tensor {name}')
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    print(path, len(weights), 'tensors,', path.stat().st_size, 'bytes, sha256',
          hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--research', required=True, type=Path)
    p.add_argument('--renderer', type=Path, help='Omit for a prosody-only diagnostic bundle')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--parity', type=Path, help='Optional JSON; requires reference models and validation data')
    p.add_argument('--int8', action='store_true', help='Store large weights as signed int8 blocks')
    p.add_argument('--heteronyms', type=Path, help='English learned pronunciation heads JSON')
    p.add_argument('--public-encoders', type=Path, help='Post-speech v32 encoder adaptation safetensors')
    args = p.parse_args()
    if args.public_encoders and (not args.renderer or not args.heteronyms or args.parity):
        p.error('--public-encoders requires --renderer and --heteronyms; --parity is teacher-only')
    root = args.research.resolve()
    os.environ['VOCA_LANGUAGE'] = 'eng'
    os.environ['LANGUAGE_CODE'] = 'eng'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'plain'))
    sys.path[:0] = [str(root / name) for name in ('lexide-v29d', 'lexide-v32')]
    torch.set_num_threads(2)
    files = inputs(root)
    weights, manifest = collect(files)
    if args.renderer:
        merge(weights, manifest, args.renderer)
    if args.heteronyms:
        raw = args.heteronyms.read_bytes()
        heads = json.loads(raw)
        if heads['language'] != 'eng' or not isinstance(heads['heads'], dict):
            raise ValueError('Expected English pronunciation heads')
        manifest.update(heteronyms=heads, headsSha256=hashlib.sha256(raw).hexdigest())
    if args.public_encoders:
        public_encoders(weights, manifest, args.public_encoders, manifest['headsSha256'])
    if args.parity:
        from parity_v32 import fixtures
        fixtures(root, files, args.parity)
    write(args.out, weights, manifest, args.int8)


if __name__ == '__main__':
    main()
