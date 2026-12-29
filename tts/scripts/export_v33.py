"""Export a v33 model from exactly one training lineage. Set PIZZA_TINY to its BERT directory.

For a public bundle pass --public-encoder, and the --heteronyms it was adapted
with if any; without them this exports the unadapted model, which reads yap grams.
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
from pizza import tiny, v33, v33_predictor
from pizza.adapt_public import inputs
from pizza.text import LEXICAL, frontend_spec, tokenize
from pizza.v33_data import digest
from pizza.v33_renderer import load_renderer
from pizza.v33_student import GAIN
from plain.stock_espeak import LANGUAGES, parser_spec


def fixture(row, codec, student, corrector, renderer):
    """Everything the runtime should reproduce for one script row, with seed 0 for the reading and again for the excitation."""
    phones = tokenize(row['grams'])
    bert = tiny.get(tiny.fingerprint(), 'cpu')
    text, owners = tiny.pieces(phones.words, phones.ids, phones.word)
    encoded = bert.tokenizer(text, is_split_into_words=True)
    values = dict(zip(('tokens', 'lexical', 'owner', 'spelling'), inputs(phones)), speaker=row.get('speaker', 0))
    values['features'] = bert.encode([(phones.words, phones.ids, phones.word)])[0]
    x = v33.text_inputs([values], 'cpu')
    hidden, cond = codec.condition(*x)
    ctx, mu, sd = v33_predictor.inputs(codec, cond, x[4])
    torch.manual_seed(0)
    z = mu + sd * student(ctx, cond[-1].sum(-1) > 0)
    base, durations = codec.codec.render(z, *cond)
    controls = corrector(x[0], x[-1], durations, base)
    torch.manual_seed(0)
    wave = renderer(hidden, x[0], durations, controls, x[-1])
    seq = torch.cat((x[0][0, :, None], x[2][0, :, None], x[1][0]), -1)
    flat = dict(features=values['features'], z=z, base=base, controls=controls, durations=durations, wave=wave)
    return dict(grams=row['grams'], seq=seq.tolist(), words=[w or '' for w in phones.words], speaker=values['speaker'],
                pieceIds=encoded['input_ids'], pieceOwners=[-1 if i is None else owners[i] for i in encoded.word_ids()],
                **{k: v.flatten().tolist() for k, v in flat.items()})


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


def public_encoder(path, weights, manifest):
    with safe_open(path, framework='pt') as f:
        meta = json.loads(f.metadata()['manifest'])
        if (meta['hints'] is not False or meta['bert'] != digest(tiny.root() / 'model.safetensors')
                or meta['tiny_sha256'] != manifest['tinySha256'] or meta['codec_sha256'] != manifest['parents']['codec.pt']
                or meta['heads_sha256'] != manifest.get('headsSha256')):
            raise ValueError('Encoder was not adapted on this codec, BERT and classifier')
        if set(f.keys()) != {name for name in weights if name.startswith('encoder.')}:
            raise ValueError('Require exactly one complete shared student encoder')
        for name in f.keys():
            value = f.get_tensor(name)
            if value.shape != weights[name].shape:
                raise ValueError(f'Bad student shape: {name}')
            weights[name] = value
    manifest.update(hints=False, publicEncoder=digest(path))


def bert_weights():
    """The encoder without its pooler, with the word table factored where the checkpoint has its factors."""
    root = tiny.root()
    weights = {'bert.' + k.removeprefix('bert.'): v for k, v in load_file(root / 'model.safetensors').items()}
    weights = {k: v for k, v in weights.items() if k.startswith(('bert.embeddings.', 'bert.encoder.'))}
    if (root / 'factors.pt').exists():
        table = 'bert.embeddings.word_embeddings.weight'
        factors = torch.load(root / 'factors.pt', weights_only=True)
        # pizza.bert multiplied them in TF32.
        torch.testing.assert_close(factors['A'] @ factors['B'], weights[table], atol=5e-4, rtol=1e-4)
        weights.update({table: factors['A'].contiguous(), 'bert.embeddings.expand.weight': factors['B'].T.contiguous()})
    return weights


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('codec', 'student', 'corrector', 'renderer', 'out'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--heteronyms', type=Path)
    parser.add_argument('--public-encoder', type=Path)
    parser.add_argument('--int8', action='store_true')
    parser.add_argument('--parity', type=Path, metavar='SCRIPT', help='script rows with grams: also write OUT.parity.json for the Rust tests')
    args = parser.parse_args()
    torch.set_num_threads(2)
    identity = tiny.fingerprint()
    parents = {'codec.pt': digest(args.codec)}
    models = []
    for stage in ('codec', 'student', 'corrector'):
        path = getattr(args, stage)
        ck = torch.load(path, weights_only=True, map_location='cpu')
        if ck['tiny_sha256'] != identity or (stage != 'codec' and ck['parents']['codec.pt'] != parents['codec.pt']):
            raise ValueError(f'Mismatched {stage} provenance')
        models.append(v33.load(path, stage))
        parents[stage + '.pt'] = digest(path)
    codec, student, corrector = models
    renderer = load_renderer(args.renderer, args.codec)
    parents['renderer.pt'] = digest(args.renderer)
    c = codec.config
    if tuple(c.speakers) != renderer.config.speakers:
        raise ValueError('Incompatible speakers')
    language = frontend_spec()['language']
    config = tiny.root() / 'tokenizer_config.json'
    manifest = dict(sharedEncoder=True, hints=True, parents=parents, tinySha256=identity,
                    bertLayers=list(tiny.LAYERS), prosodyGain=GAIN,
                    speakers=c.speakers, frontend=frontend_spec(),
                    espeak=parser_spec(language) if language in LANGUAGES else None,
                    # pizza.bert's vocabularies keep accents; Google's uncased one drops them.
                    ownBert=config.exists() and json.loads(config.read_text()).get('strip_accents') is False,
                    lexical=list(LEXICAL),
                    bertVocab=(tiny.root() / 'vocab.txt').read_text(encoding='utf-8').splitlines(),
                    maxTokens=c.max_tokens, maxFrames=c.max_frames, sampleRate=c.sample_rate, hop=c.hop)
    keep = ('encoder.', 'style.', 'codec.bert.', 'codec.dec.', 'codec.expand.', 'codec.head.',
            'codec.pos.', 'codec.predict.', 'codec.style.', 'codec.text.')
    weights = {k: v for k, v in codec.state_dict().items()
               if k.startswith(keep) or k in ('codec.mean', 'codec.scale')}
    weights.update({'prior.' + k: v for k, v in student.state_dict().items()})
    weights.update({'fix.' + k: v for k, v in corrector.state_dict().items()})
    weights.update(bert_weights())
    weights.update(renderer_weights(renderer))
    if args.heteronyms:
        with safe_open(args.heteronyms, framework='pt') as f:
            heads = json.loads(f.metadata()['manifest'])
            weights.update({name: f.get_tensor(name) for name in f.keys()})
        if heads['language'] != language:
            raise ValueError('Expected pronunciation heads for this language')
        manifest.update(heteronyms=heads if heads['words'] else None, headsSha256=digest(args.heteronyms))
    if args.public_encoder:
        public_encoder(args.public_encoder, weights, manifest)
    write(args.out, weights, manifest, args.int8)
    if args.parity:
        if 'bert.embeddings.expand.weight' in weights:  # compare with the word table that ships, not its TF32 product
            table = weights['bert.embeddings.word_embeddings.weight'] @ weights['bert.embeddings.expand.weight'].T
            tiny.get(identity, 'cpu').model.embeddings.word_embeddings.weight.copy_(table)
        rows = [json.loads(line) for line in args.parity.open(encoding='utf-8')]
        cases = [fixture(row, codec, student, corrector, renderer) for row in rows]
        args.out.with_suffix('.parity.json').write_text(json.dumps(cases, ensure_ascii=False, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
