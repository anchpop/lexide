"""Mine Yap pronunciation alternatives; fit and gate linear heads on Pizza's own frontend."""
import argparse
from collections import Counter, defaultdict
import hashlib
import heapq
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unicodedata

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from scipy.stats import binomtest


def tokenizer(language, strict):
    """Only the CLI selects a voice. pizza.text binds the inventory on import."""
    if strict:
        return None
    os.environ['PIZZA_LANGUAGE'] = language
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pizza import text
    if text.LANGUAGE != language:
        raise ValueError('Run each language in a separate process')
    return text.tokenize


def examples(path, recover=None):
    """Group duplicates, case variants and punctuation variants in the same split."""
    seen = set()
    with path.open(encoding='utf-8') as source:
        for line in source:
            obj = json.loads(line)
            text = obj['text']
            if not text.strip() or text in seen:
                continue
            seen.add(text)
            words, phones = [], []
            for gram in obj['grams']:
                if not gram['phonemes']:
                    continue
                groups = gram['phonemes'].split(' # ')
                if len(groups) != len(gram['words']):
                    # A clitic, elision or punctuation may occupy its own Yap
                    # spelling without having a phone group of its own. Retry
                    # via Pizza, but never guess or line up by partial matches.
                    if recover is None:
                        words = []
                        break
                    try:
                        canonical = recover(obj['grams'])
                    except (KeyError, ValueError, IndexError):
                        words = []
                        break
                    words = list(canonical.words)
                    phones = [p for g in obj['grams'] if g['phonemes']
                              for p in g['phonemes'].split(' # ')]
                    break
                words.extend(w.lower() for w in gram['words'])
                phones.extend(groups)
            if words and all(words) and len(words) == len(phones):
                key = ' '.join(words).encode()
                bucket = hashlib.blake2b(key, digest_size=8).digest()[0] % 5
                split = 'test' if bucket == 0 else 'dev' if bucket == 1 else 'train'
                yield text, split, words, phones


def mine(corpus, inventory, cap, recover=None):
    counts = defaultdict(Counter)
    for _, split, words, labels in examples(corpus, recover):
        if split == 'train':
            for word, label in zip(words, labels):
                counts[word][label] += 1
    candidates = set()
    for word, readings in counts.items():
        if (sum(readings.values()) >= 32 and len(readings) >= 2
                and readings.most_common(2)[1][1] >= 5
                and all(unicodedata.category(c)[0] in 'LM' for c in word)
                and all(p.lstrip('ˈˌ').rstrip('ꜜ').rstrip('0123456789') in inventory
                        for label in readings for p in label.split())):
            candidates.add(word)
    print(f'{len(candidates)} recurring ambiguous spellings', flush=True)
    # Bound compute without preferentially sampling disagreements, any particular
    # pronunciation, or the start of an alphabetically sorted corpus.
    selected = defaultdict(list)
    for text, split, words, labels in examples(corpus, recover):
        hits = candidates.intersection(words)
        if hits:
            rank = int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), 'big')
            for word in sorted(hits):
                heap = selected[word]
                heapq.heappush(heap, (-rank, text, split, words, labels))
                if len(heap) > cap:
                    heapq.heappop(heap)
    rows = {}
    for word, heap in selected.items():
        for _, text, split, words, labels in heap:
            rows.setdefault(text, [split, words, labels, []])[3].append(word)
    return rows


def extract(rows, command, language):
    samples, stats = defaultdict(list), Counter()
    texts = tempfile.TemporaryFile('w+', encoding='utf-8')
    texts.writelines(json.dumps({'text': text}) + '\n' for text in rows)
    texts.seek(0)
    with subprocess.Popen(command, stdin=texts, stdout=subprocess.PIPE, encoding='utf-8') as proc:
        for (split, words, labels, hits), line in zip(rows.values(), proc.stdout, strict=True):
            result = json.loads(line)
            if 'error' in result:
                stats['errors'] += 1
                if stats['errors'] <= 3:
                    print(result['error'], file=sys.stderr)
                continue
            if result.get('language') != language:
                raise ValueError("Frontend language mismatch")
            if result['corrected'] != result['grams']:
                raise ValueError("Use a baseline frontend without heteronym heads")
            baseline = [p for g in result['grams'] if g['phonemes']
                        for p in g['phonemes'].split(' # ')]
            vectors = result['features']
            if words != result['words'] or len(words) != len(baseline):
                stats['unaligned'] += 1
                continue
            if len(vectors) != len(words) or len({len(x) for x in vectors}) != 1:
                raise ValueError('Expected one embedding per word')
            stats['aligned'] += 1
            for i, word in enumerate(words):
                if word in hits:
                    samples[word].append((split, labels[i], baseline[i], vectors[i]))
            if stats['aligned'] % 5000 == 0:
                print(stats, flush=True)
    if proc.returncode:
        raise RuntimeError(f'Frontend failed: {stats}')
    return samples, stats


def fit(x, y, classes):
    """L2-regularized multinomial logistic regression. Fold centering into bias."""
    mean = x.mean(0)
    design = np.column_stack([x - mean, np.ones(len(x))])
    expected = np.eye(classes)[y]

    def loss(flat):
        w = flat.reshape(classes, -1)
        logp = log_softmax(design @ w.T, axis=1)
        penalty = w.copy()
        penalty[:, -1] = 0
        gradient = (np.exp(logp) - expected).T @ design + penalty
        return -(logp * expected).sum() + .5 * (penalty ** 2).sum(), gradient.ravel()

    result = minimize(loss, np.zeros(classes * design.shape[1]), jac=True, method='L-BFGS-B')
    if not result.success:
        raise RuntimeError(result.message)
    w = result.x.reshape(classes, -1)
    return w[:, :-1].astype('f'), (w[:, -1] - w[:, :-1] @ mean).astype('f')


def score(labels, baseline, predicted, majority):
    before, after = labels == baseline, labels == predicted
    return dict(n=len(labels), baseline=int(before.sum()), corrected=int(after.sum()),
                constant=int((labels == majority).sum()), wins=int((after & ~before).sum()),
                losses=int((before & ~after).sum()), overrides=int((baseline != predicted).sum()))


def train(rows):
    split, gold, stock, features = map(np.asarray, zip(*sorted(rows)))
    tr, dev, test = [split == s for s in ('train', 'dev', 'test')]
    counts = Counter(gold[tr])
    labels = np.array([k for k, n in counts.most_common(6) if n >= 5])
    if len(labels) < 2 or not np.any(gold[tr] != stock[tr]) or dev.sum() < 10:
        return None, {'reason': 'insufficient evidence'}
    keep = tr & np.isin(gold, labels)
    weight, bias = fit(features[keep], (gold[keep, None] == labels).argmax(1), len(labels))
    probabilities = softmax(features.astype('f') @ weight.T + bias, axis=1)
    choice = labels[probabilities.argmax(1)]
    # Fixed confidence floor; do not optimize thresholds on the selection set.
    threshold = .8
    pred = np.where(probabilities.max(1) >= threshold, choice, stock)
    metrics = score(gold[dev], stock[dev], pred[dev], labels[0])
    wins, losses = metrics['wins'], metrics['losses']
    p = binomtest(wins, wins + losses, alternative='greater').pvalue if wins else 1.
    report = {'dev': metrics, 'p': p, 'readings': labels.tolist()}
    # Require context to add value over always choosing Yap's most frequent
    # pronunciation. eSpeak fallback alone must not earn the classifier credit.
    if p > .05 or (choice[dev] == gold[dev]).sum() <= metrics['constant']:
        report['reason'] = 'failed validation'
        return None, report
    report['test'] = score(gold[test], stock[test], pred[test], labels[0])
    head = dict(phones=labels.tolist(), weight=weight.tolist(), bias=bias.tolist(), threshold=threshold)
    return head, report


def publish(samples, stats, language, out, budget):
    results = {}
    heads, total = {}, Counter()
    parameters = 0
    # Apply the parameter limit in order of strongest validation evidence.
    for word in sorted(samples):
        results[word] = train(samples[word])
    # Benjamini-Hochberg screening: account for trying many spellings. Treat
    # heads that failed the context check as p=1. This is a selection heuristic,
    # not a guarantee on correlated sentences; report a separate test split.
    ordered = sorted((r['p'] if h else 1., w) for w, (h, r) in results.items())
    limit = max((i for i, (p, _) in enumerate(ordered, 1) if p <= .05 * i / len(ordered)),
                default=0)
    for index, (_, word) in enumerate(ordered):
        head, report = results[word]
        if not head:
            continue
        if index >= limit:
            report['reason'] = 'multiple testing'
            continue
        size = sum(len(row) + 1 for row in head['weight'])
        if parameters + size > budget:
            report['reason'] = 'over parameter budget'
            continue
        heads[word] = head
        parameters += size
        total.update(report['test'])
    model = json.dumps(dict(language=language, heads=heads), ensure_ascii=False,
                       separators=(',', ':'), allow_nan=False).encode()
    # Also report the total over all candidate words, not just accepted ones.
    all_test = Counter(total)
    for word, rows in samples.items():
        if word not in heads:
            for split, gold, stock, _ in rows:
                if split == 'test':
                    all_test.update(n=1, baseline=int(gold == stock), corrected=int(gold == stock))
    all_test.pop('constant', None)  # no trained majority model for rejected spellings
    summary = dict(language=language, sentences=dict(stats), spellings=len(samples),
                   all_candidate_test=dict(all_test),
                   shipped=list(heads), test=dict(total), parameters=parameters, bytes=len(model))
    print(json.dumps(summary, ensure_ascii=False))
    report = dict(summary, words={w: r for w, (_, r) in results.items()})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix('.report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                               encoding='utf-8')
    out.write_bytes(model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--language', required=True)
    parser.add_argument('--corpus', type=Path, required=True, help='Yap tts_sentences.jsonl')
    parser.add_argument('--out', type=Path, required=True, help='Heads JSON for the runtime')
    parser.add_argument('--strict', action='store_true', help='Reproduce v32 raw-count-only alignment')
    parser.add_argument('--cap', type=int, default=800, help='Sentence cap per spelling')
    parser.add_argument('--budget', type=int, default=150000, help='Maximum parameters')
    parser.add_argument('--voice', type=Path, help='exported voice without heads, for the public front end')
    parser.add_argument('--frontend', nargs=argparse.REMAINDER,
                        help='Last argument: a command from {text} rows to pizza_frontend replies; the public front end if missing')
    args = parser.parse_args()
    if bool(args.frontend) == bool(args.voice) or args.cap <= 0 or args.budget < 0:
        parser.error('Need either --voice or --frontend, a positive cap and nonnegative budget')
    path = Path(__file__).resolve().parents[1] / 'pizza/inventories' / (args.language + '.json')
    inventory = json.loads(path.read_text(encoding='utf-8'))
    if inventory['language'] != args.language:
        parser.error('Inventory language mismatch')
    rows = mine(args.corpus, set(inventory['phones']), args.cap, tokenizer(args.language, args.strict))
    if args.voice:
        from pizza.adapt_public import front
    samples, stats = extract(rows, args.frontend or front(args.voice), args.language) if rows else ({}, {})
    publish(samples, stats, args.language, args.out, args.budget)


if __name__ == '__main__':
    main()
