"""Offline v32 parity oracle. Requires the original research environment."""
import json
import pickle
from pathlib import Path
import torch


def flat(x):
    return x.flatten().tolist()


@torch.inference_mode()
def fixtures(root, files, path):
    from transformers import BertModel, BertTokenizerFast
    from voca.text import SYMBOLS, PUNCTUATION, tokenize
    from voca.v18_encoder import word_bytes
    import generator
    import residual
    import trajectory

    tiny = files['bert'].parent
    tokenizer = BertTokenizerFast.from_pretrained(tiny, local_files_only=True)
    bert = BertModel.from_pretrained(tiny, local_files_only=True, add_pooling_layer=False).eval()
    pipeline = generator.load(files['predictor'], files['codec'])
    fix = residual.load(files['corrector'])
    data = root / 'lexide-v29d/data'
    # Only the trusted local validation set, never a user-supplied pickle.
    with (data / 'validation.pkl').open('rb') as fp:
        vocab, rows = pickle.load(fp)
    ref = torch.load(root / 'lexide-v32/compare/v27.pt', weights_only=True)['data']['v32']
    cache = torch.load(data / 'bert-validation.pt', weights_only=True).split([len(r[1]) for r in rows])
    texts = {r['i']: r['text'] for r in json.loads(
        (root / 'lexide-v32/compare/audit.json').read_text())['rows']}
    grams = {}
    for name in ('eng_script.jsonl', 'eng_script_10h.jsonl', 'decoder_v12_validation.jsonl'):
        with (Path(__file__).resolve().parents[1] / 'data' / name).open() as fp:
            for r in map(json.loads, fp):
                if r['text'] in texts.values():
                    grams[r['text']] = r['grams']
    out = []
    for key, item in ref.items():
        i = int(key.split('-')[0])
        words = [vocab[j] for j in rows[i][1]]
        seq = item['seq'].long()
        sp = torch.tensor([int(rows[i][3])])
        source = grams[texts[i]]
        phones = tokenize(source)
        assert list(phones.words) == words
        assert list(phones.ids) == flat(seq[..., 0])
        assert list(phones.word) == flat(seq[..., 1])
        assert phones.lexical() == seq[0, :, 2:].tolist()
        pieces, owners = [], []
        seen = 0
        for symbol, owner in seq[0, :, :2].tolist():
            if owner == seen:
                pieces.append(words[owner] or '[UNK]')
                owners.append(owner)
                seen += 1
            elif owner < 0 and SYMBOLS[symbol] in PUNCTUATION:
                pieces.append(SYMBOLS[symbol])
                owners.append(-1)
        tokens = tokenizer(pieces, is_split_into_words=True, return_tensors='pt')
        ids = tokens['input_ids']
        index = torch.tensor([owners[j] if j is not None else -1 for j in tokens.word_ids()])
        mask = (torch.arange(len(words))[:, None] == index).float()
        assert seen == len(words) and mask.sum(1).min() > 0 and ids.size(1) <= 512
        features = ((mask @ bert(**tokens).last_hidden_state[0]) / mask.sum(1, keepdim=True)).half()[None]
        torch.testing.assert_close(features[0].float(), cache[i].float(), atol=.002, rtol=.001)
        spelling = torch.tensor([[word_bytes(w) for w in words]])
        args = pipeline.codec, seq, spelling, sp, features
        _, cond = trajectory.condition(*args)
        ctx, mu, sd = generator.inputs(pipeline.codec, cond, features)
        eps = pipeline.prior(ctx, cond[-1].sum(-1) > 0)
        z = mu + sd * eps
        base, dur = pipeline.codec.codec.render(z, *cond)
        controls = residual.correct(fix, seq, dur, base, sp)
        torch.testing.assert_close(dur, item['dur'])
        torch.testing.assert_close(controls, item['c'], atol=1e-4, rtol=1e-5)
        out.append(dict(text=texts[i], grams=source, seq=seq[0].tolist(),
                        words=words, speaker=sp.item(), pieceIds=flat(ids),
                        pieceOwners=flat(index), features=flat(features), durations=flat(dur),
                        controls=flat(controls), base=flat(base), mu=flat(mu), sd=flat(sd), z=flat(z)))
        # Cross-check the exact historical features and selected weights against the listening demo.
        _, original, _, timing = generator.prepare(pipeline, seq, spelling, sp, cache[i][None])
        original = residual.correct(fix, seq, timing, original, sp)
        torch.testing.assert_close(timing, item['dur'])
        torch.testing.assert_close(original, item['c'], atol=5e-5, rtol=1e-5)
    assert len(out) == 21
    path.write_text(json.dumps(out, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print('Verified reference cases:', len(out))
