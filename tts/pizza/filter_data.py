"""Make a new train-only selection of an existing feature or label set, fully offline.

PIZZA_LANGUAGE=eng python -m pizza.filter_data --source LABELS --data-root data \
    --frame-cache CACHE --output NEW_LABELS

The input must be the original, not an already filtered subset. No G2P, acoustic
feature extraction, phonetizer call or rewriting of the source manifests.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shutil

from . import filtering, filter_reports
from .build import FrameMatrixRecognizer
from .frame_cache import load_frame
from .text import LANGUAGE, frontend_fingerprint


def lines(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def clip_index(root, name):
    if not name or name in ('.', '..') or Path(name).name != name:
        raise ValueError(f'invalid clip set: {name}')
    clips = root / name
    index = {}
    for r in lines(clips / 'manifest.jsonl'):
        if r['id'] in index or not (clips / r['wav']).resolve().is_relative_to(clips.resolve()):
            raise ValueError(f'duplicate ID or invalid path in {clips}: {r["id"]}')
        index[r['id']] = {k: r[k] for k in ('id', 'wav', 'language', 'voice', 'text', 'split')}
    return index


def jobs(args, metadata, policy):
    indexes = {}
    frontend = frontend_fingerprint()
    for row in lines(args.source / 'train.jsonl'):
        if row['annotation'] != metadata['fingerprint'] or row['frontend'] != frontend or row['split'] != 'train':
            raise ValueError(f'incompatible annotation, frontend or split: {row["id"]}')
        name, uid = row['id'].split('/')
        if name not in indexes:
            indexes[name] = clip_index(args.data_root, name)
        raw = indexes[name][uid]
        if (raw['split'] != 'train' or raw['text'] != row['text'] or raw['voice'].lower() != row['speaker']
                or raw['language'] != LANGUAGE):
            raise ValueError(f'clip identity or split mismatch: {row["id"]}')
        # Pass aligned IDs, never recompute them from newer text/grams.
        yield ({k: row[k] for k in ('id', 'text', 'speaker', 'words', 'tokens', 'split', 'role') if k in row},
               raw, args.data_root / name, policy, args.frame_cache, args.allow_legacy_frames)


def score(job):
    row, raw, clips, policy, cache, legacy = job
    try:
        record = load_frame(clips, raw, LANGUAGE, cache, allow_legacy=legacy)
        evidence = filtering.inspect(FrameMatrixRecognizer(record), record, row['tokens'], row['words'], policy)
    except Exception as exc:
        raise ValueError(f'cannot score {row["id"]}: {exc}') from exc
    return row, evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    filtering.arguments(parser)
    args = parser.parse_args()
    policy = filtering.policy_from(args)
    source, output = args.source.resolve(), args.output.resolve()
    if output.is_relative_to(source) or output.is_relative_to(args.data_root.resolve()):
        raise ValueError('choose a new output outside the input trees')
    meta = json.loads((source / 'annotations.json').read_text())
    if not meta.get('complete') or meta.get('filter'):
        raise ValueError('use a complete original label or feature set, not an already filtered view')
    if policy.profile == 'legacy':
        parser.error('use original --source directly to reproduce legacy selection')
    output.mkdir(parents=True, exist_ok=False)
    source_hash = filter_reports.sha256(source / 'train.jsonl')
    with ProcessPoolExecutor(args.workers) as pool:
        excluded, report = filter_reports.publish(output, policy, pool.map(score, jobs(args, meta, policy), chunksize=8))
    # Preserve all existing row IDs/tokens/alignment metadata and the exact held-out bytes.
    with (source / 'train.jsonl').open('rb') as inp, (output / 'train.jsonl').open('wb') as out:
        for line in inp:
            if line.strip() and json.loads(line)['id'] not in excluded:
                out.write(line)
    if source_hash != filter_reports.sha256(source / 'train.jsonl'):
        raise ValueError('source manifest changed during selection')
    shutil.copyfile(source / 'validation.jsonl', output / 'validation.jsonl')
    with (output / 'rejected.jsonl').open('w', encoding='utf-8') as out:
        if (source / 'rejected.jsonl').exists():
            for rejected in lines(source / 'rejected.jsonl'):
                filter_reports.write(out, rejected)
        for row in lines(output / 'review.jsonl'):
            if row['excluded']:
                filter_reports.write(out, dict(id=row['id'], text=row['text'], reason=','.join(row['reasons'])))
    report.update(source_train_sha256=source_hash, train_sha256=filter_reports.sha256(output / 'train.jsonl'))
    # Preserve the annotation fingerprint: this selects rows, not new alignments.
    meta.update(filter=report, acoustic_root=os.path.relpath(source / meta['acoustic_root'], output),
                label_root=os.path.relpath(source / meta.get('label_root', '.'), output))
    filter_reports.complete(output, meta)


if __name__ == '__main__':
    main()
