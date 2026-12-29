"""Teach a voice which reading of an ambiguous spelling its sentence asks for; see HETERONYMS.md.

pizza/heteronyms/LANG.json lists the spellings and their senses. Three stages, each kept in --out and skipped when its file exists:
  occurrences.jsonl   where they are in real sentences (features.npy: what the voice's BERT says of each)
  labels.json    which sense each occurrence has, by people (--known) or a language model on this machine (--server)
  heads.safetensors   a linear classifier per spelling that beats the front end on sentences it did not see
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import urllib.request

import numpy as np
from safetensors.numpy import save_file
from scipy.optimize import minimize
from scipy.special import log_softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
NAMES = {'eng': 'American English', 'fra': 'French', 'deu': 'German', 'ita': 'Italian', 'por': 'Brazilian Portuguese',
         'rus': 'Russian', 'zho-hans': 'Mandarin Chinese', 'jpn': 'Japanese'}
UNSPACED = {'zho-hans', 'jpn'}


# --- occurrences.jsonl, features.npy and labels.json

def scan(job):
    path, pattern, cap = job
    counts, rows = Counter(), []
    with open(path, encoding='utf-8') as source:
        for line in source:
            text = json.loads(line)['text'] if path.endswith('.jsonl') else line.strip()
            if len(text) > 260:
                continue
            hits = {m.lower() for m in pattern.findall(text)}
            if any(counts[w] < cap for w in hits):
                counts.update(hits)
                rows.append((text, hits))
    return rows


def sample(words, language, sources, cap, first):
    """The first texts, then up to about cap sentences per spelling from the sources."""
    edge = ('', '') if language in UNSPACED else (r"(?<![\w'’-])", r"(?![\w'’-])")
    pattern = re.compile(edge[0] + '(' + '|'.join(map(re.escape, sorted(words, key=len, reverse=True))) + ')' + edge[1], re.I)
    counts, texts = Counter(), dict.fromkeys(first)
    with ProcessPoolExecutor(8) as pool:
        for rows in pool.map(scan, [(str(p), pattern, max(20, cap // 4)) for p in sources]):
            for text, hits in rows:
                if text not in texts and any(counts[w] < cap for w in hits):
                    counts.update(hits)
                    texts[text] = None
    return list(texts)


def spans(text, words):
    """Where the front end's words are in the text; None for those it wrote another way."""
    low, at, found = text.lower(), 0, []
    for w in words:
        i = low.find(w, at)
        found.append(None if i < 0 or i - at > 40 else (i, i + len(w)))
        if found[-1]:
            at = i + len(w)
    return found


def occurrences(job):
    """The front end and BERT on some texts: every occurrence of the wanted words."""
    texts, words, command = job
    out, vectors = [], []
    source = ''.join(json.dumps(dict(text=t)) + '\n' for t in texts)
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding='utf-8') as proc:
        from threading import Thread
        Thread(target=lambda: (proc.stdin.write(source), proc.stdin.close()), daemon=True).start()
        for text, line in zip(texts, proc.stdout, strict=True):
            reply = json.loads(line)
            if 'error' in reply:
                continue
            stock = [p for g in reply['grams'] if g['phonemes'] for p in g['phonemes'].split(' # ')]
            if len(stock) != len(reply['words']):
                continue
            for word, span, reading, vector in zip(reply['words'], spans(text, reply['words']), stock, reply['features']):
                if word in words and span:
                    out.append(dict(text=text, word=word, span=span, stock=reading))
                    vectors.append(np.array(vector, 'f2'))
    return out, vectors


def swapped(table, language, sources, command):
    """Sentences for the senses that name other words standing in the same places ("like": wrote and saw are where read is past): real
    ones with one of those, and the spelling put in its place. The sense is certain without anyone labelling it."""
    likes = {v: k for senses in table.values() for k, s in enumerate(senses) for v in s.get('like', [])}
    pattern = re.compile(r"(?<![\w'’-])(" + '|'.join(map(re.escape, likes)) + r")(?![\w'’-])")
    found = [(text, m[0]) for text in sample(set(likes), language, sources, 100, []) if len(m := list(pattern.finditer(text))) == 1]
    out, vectors = [], []
    for word in (w for w, senses in table.items() if any('like' in s for s in senses)):
        texts = {text[:m.start()] + word + text[m.end():]: likes[m[0]] for text, m in found if word not in text.lower()}
        with ProcessPoolExecutor(8) as pool:
            for rows, features in pool.map(occurrences, [(list(texts)[i::8], {word}, command) for i in range(8)]):
                out += [dict(row, sense=texts[row['text']], swapped=True) for row in rows]
                vectors += features
    return out, vectors


def label(table, rows, known, language, server):
    """Which sense each occurrence has; None where the model changes its mind when the senses are listed the other way round."""
    def ask(row, order):
        (a, b), text, word = row['span'], row['text'], row['word']
        listed = '\n'.join(f"{i + 1}: [{(table[word][k]['readings'] or ['the usual pronunciation'])[0]}] {table[word][k]['gloss']}" for i, k in enumerate(order))
        prompt = (f'The {NAMES[language]} spelling "{word}" has these pronunciations, depending on its use:\n{listed}\n\n'
                  f'Which one does the word marked «{word}» have in the sentence below? Reply with its number only.\n\n{text[:a]}«{text[a:b]}»{text[b:]}')
        body = dict(messages=[dict(role='user', content=prompt)], temperature=0, max_tokens=1, chat_template_kwargs=dict(enable_thinking=False))
        request = urllib.request.Request(f'{server}/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
        with urllib.request.urlopen(request) as reply:
            answer = json.load(reply)['choices'][0]['message']['content'].strip()
        return order[int(answer) - 1] if answer.isdigit() and 0 < int(answer) <= len(order) else None

    def go(row):
        reading = known.get((row['text'], row['word'], *row['span']))
        if reading:
            return next((k for k, s in enumerate(table[row['word']]) if reading in s['readings']), None)
        order = list(range(len(table[row['word']])))
        first = ask(row, order)
        return first if first is not None and first == ask(row, order[::-1]) else None

    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(go, rows))


# --- heads.safetensors

def fit(x, y, classes):
    """L2-regularized multinomial logistic regression. Folds the centering into the bias."""
    mean = x.mean(0)
    design = np.column_stack([x - mean, np.ones(len(x))])
    expected = np.eye(classes)[y]

    def loss(flat):
        w = flat.reshape(classes, -1)
        logp = log_softmax(design @ w.T, axis=1)
        penalty = w.copy()
        penalty[:, -1] = 0
        return -(logp * expected).sum() + .5 * (penalty ** 2).sum(), ((np.exp(logp) - expected).T @ design + penalty).ravel()

    w = minimize(loss, np.zeros(classes * design.shape[1]), jac=True, method='L-BFGS-B').x.reshape(classes, -1)
    return w[:, :-1].astype('f'), (w[:, -1] - w[:, :-1] @ mean).astype('f')


def fits(reading, sense, senses):
    """A sense without readings of its own takes any that no other sense claims."""
    return reading in sense['readings'] if sense['readings'] else not any(reading in s['readings'] for s in senses)


def heads(table, rows, features):
    """Keep a spelling's classifier if it corrects the front end on the fifth of the sentences it did not see, then fit it on all.
    One sense is enough: a front end can read a word the same wrong way everywhere. Swapped sentences only teach."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if row['sense'] is not None:
            groups[row['word']].append(i)
    report, words, weights = {}, [], []
    for word, members in sorted(groups.items()):
        present = Counter(rows[i]['sense'] for i in members if 'swapped' not in rows[i])
        kept = [k for k in range(len(table[word])) if present[k] >= 5]
        report[word] = dict(n=present.total(), senses=dict(present))
        members = [i for i in members if rows[i]['sense'] in kept]
        if not kept:
            continue
        x, y = features[members].astype('f'), np.array([kept.index(rows[i]['sense']) for i in members])
        senses = [table[word][k] for k in kept]
        ok = np.array([[fits(rows[i]['stock'], s, senses) for s in senses] for i in members])
        held = np.array(['swapped' not in rows[i] and hashlib.blake2b(rows[i]['text'].lower().encode(), digest_size=2).digest()[0] % 5 == 0 for i in members])
        before = ok[np.arange(len(y)), y]
        if len(set(y[~held])) < len(kept):
            continue
        weight, bias = fit(x[~held], y[~held], len(kept))
        after = (x @ weight.T + bias).argmax(1) == y
        report[word].update(held=int(held.sum()), before=int(before[held].sum()), after=int(after[held].sum()))
        if after[held].sum() > before[held].sum():
            weight, bias = fit(x, y, len(kept))
            words.append(dict(word=word, readings=[s['readings'] for s in senses], bias=bias.tolist()))
            weights.append(weight)
            report[word]['shipped'] = True
    return words, weights, report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--language', required=True, choices=NAMES)
    parser.add_argument('--text', type=Path, nargs='+', required=True, help='sentences: .txt with one per line or .jsonl with "text"')
    parser.add_argument('--known', type=Path, help='.jsonl of occurrences people have labelled: text, word, span, reading')
    parser.add_argument('--server', default='http://localhost:8099', help='llama-server with an instruction-tuned model')
    parser.add_argument('--voice', type=Path, required=True, help='exported voice without heads')
    parser.add_argument('--out', type=Path, required=True, help='directory')
    parser.add_argument('--cap', type=int, default=500, help='sentences per spelling')
    args = parser.parse_args()
    from pizza.adapt_public import front
    args.out.mkdir(parents=True, exist_ok=True)
    table = json.loads((ROOT / f'pizza/heteronyms/{args.language}.json').read_text(encoding='utf-8'))
    known = {(r['text'], r['word'], *r['span']): r['reading'] for r in map(json.loads, args.known.open(encoding='utf-8'))} if args.known else {}
    found, vectors, labels = (args.out / name for name in ('occurrences.jsonl', 'features.npy', 'labels.json'))
    if not found.exists():
        texts = sample(set(table), args.language, args.text, args.cap, [text for text, *_ in known])
        print(len(texts), 'sentences', flush=True)
        jobs = [(texts[i::16], set(table), front(args.voice)) for i in range(16)]
        rows, features = [], []
        with ProcessPoolExecutor(8) as pool:
            for out, extra in pool.map(occurrences, jobs):
                rows += out
                features += extra
        # A frequent spelling is also in the sentences picked for the others.
        counts, kept = Counter(), []
        for i, row in enumerate(rows):
            key = (row['text'], row['word'], *row['span'])
            if key in known or counts[row['word']] < args.cap:
                counts[row['word']] += key not in known
                kept.append(i)
        rows = [rows[i] for i in kept]
        print(len(rows), 'occurrences', flush=True)
        np.save(vectors, np.array([features[i] for i in kept]))
        with found.open('w', encoding='utf-8') as f:
            f.writelines(json.dumps(row, ensure_ascii=False) + '\n' for row in rows)
    rows = [json.loads(line) for line in found.open(encoding='utf-8')]
    if not labels.exists():
        labels.write_text(json.dumps(label(table, rows, known, args.language, args.server)))
    for row, sense in zip(rows, json.loads(labels.read_text()), strict=True):
        row['sense'] = sense
    features = np.load(vectors)
    if any('like' in s for senses in table.values() for s in senses):
        more, extra = swapped(table, args.language, args.text, front(args.voice))
        rows, features = rows + more, np.concatenate([features, np.array(extra)])
    words, weights, report = heads(table, rows, features)
    (args.out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    total = {k: sum(r.get(k, 0) for r in report.values() if r.get('shipped')) for k in ('held', 'before', 'after')}
    print(json.dumps(dict(language=args.language, labelled=sum(r['n'] for r in report.values()), shipped=len(words), **total)), flush=True)
    save_file(dict(heteronyms=np.concatenate(weights)) if words else {}, args.out / 'heads.safetensors',
              metadata=dict(manifest=json.dumps(dict(language=args.language, words=words), ensure_ascii=False)))


if __name__ == '__main__':
    main()
