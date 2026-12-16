"""Replay the full sentence test split through an exported voice, without sampling caps."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

from train_heteronyms import examples, tokenizer


def replay(rows, command, model):
    stats = defaultdict(Counter)
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          encoding='utf-8') as proc:
        for text, words, labels in rows:
            print(json.dumps({'text': text}), file=proc.stdin, flush=True)
            result = json.loads(proc.stdout.readline())
            stats['sentences']['total'] += 1
            if 'error' in result:
                stats['sentences']['frontend_errors'] += 1
                continue
            if result['language'] != model['language']:
                raise ValueError('Language mismatch')
            if result['words'] != words:
                stats['sentences']['unaligned'] += 1
                continue
            before, after = ([p for g in result[key] if g['phonemes']
                              for p in g['phonemes'].split(' # ')] for key in ('grams', 'corrected'))
            stats['sentences']['aligned'] += 1
            stats['sentences']['changed'] += int(before != after)
            for word, gold, stock, new in zip(words, labels, before, after, strict=True):
                counts = dict(n=1, baseline=int(stock == gold), corrected=int(new == gold),
                              overrides=int(stock != new), wins=int(stock != gold == new),
                              losses=int(stock == gold != new))
                stats['all_words'].update(counts)
                if word in model['heads']:
                    stats['covered'].update(counts)
                    stats['word:' + word].update(counts)
                elif stock != new:
                    raise ValueError('Unexpected correction outside the supplied heads')
    if proc.returncode:
        raise RuntimeError('Failed to run frontend')
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--heads', type=Path, required=True, help='Expected model for coverage reporting')
    parser.add_argument('--strict', action='store_true', help='Reproduce v32 raw-count-only alignment')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--frontend', nargs=argparse.REMAINDER, required=True,
                        help='Command with heads installed, either embedded or as its final argument')
    args = parser.parse_args()
    model = json.loads(args.heads.read_text(encoding='utf-8'))
    recover = tokenizer(model['language'], args.strict)
    test = [(text, words, labels) for text, split, words, labels in examples(args.corpus, recover)
            if split == 'test']
    stats = defaultdict(Counter)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        workers = [pool.submit(replay, test[i::args.workers], args.frontend, model)
                   for i in range(args.workers)]
        for worker in workers:
            for k, counts in worker.result().items():
                stats[k].update(counts)
    print(json.dumps(stats, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()
