"""Publish deterministic train-only filter evidence and replacement/review queues."""

from collections import Counter, defaultdict
import hashlib
import json
import unicodedata

from .filtering import phones_and_words


REPORTS = ("filter.jsonl", "review.jsonl", "coverage.json", "replacement.jsonl")


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write(stream, obj):
    stream.write(json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n")


def family(text):
    key = ''.join(c for c in unicodedata.normalize('NFKC', text).casefold() if c.isalnum())
    return key or text


def groups(row, phones):
    yield 'speaker', row['speaker']
    yield 'role', row.get('role') or 'unknown'
    yield 'length', str((len(phones)//10)*10) + '-'+str((len(phones)//10)*10+9)
    for phone in set(phones):
        yield 'phone', phone
    for word in set(row['words']):
        if word:
            yield 'word', word


def publish(output, policy, scored):
    """Consume (train row, evidence) pairs once. Never reinstate a failed clip to meet a quota."""
    families = defaultdict(list)
    totals, flagged, reasons, weak = Counter(), Counter(), Counter(), Counter()
    excluded, suspects, seen = set(), set(), set()
    with (output / 'filter.jsonl').open('w', encoding='utf-8') as stream:
        for row, evidence in scored:
            uid = row['id']
            if uid in seen or row['split'] != 'train':
                raise ValueError(f'duplicate or non-train filter input: {uid}')
            seen.add(uid)
            phones, _ = phones_and_words(row['tokens'], row['words'])
            families[family(row['text'])].append(uid)
            counts = list(groups(row, phones))
            totals.update(counts)
            weak.update({row['words'][i] for i in evidence['weak_words'] if row['words'][i]})
            if evidence['reasons']:
                suspects.add(uid)
                flagged.update(counts)
                reasons.update(evidence['reasons'])
                if policy.profile != 'audit':
                    excluded.add(uid)
            write(stream, dict(id=uid, speaker=row['speaker'], text=row['text'], words=row['words'], phones=phones,
                               excluded=uid in excluded, **evidence))
    repeated, lost = set(), set()
    for ids in families.values():
        if len(suspects.intersection(ids)) >= 2:
            repeated.update(ids)
        if excluded.issuperset(ids):
            lost.update(ids)
    # Recurrent mismatch may be a systematic label, variant or recognizer issue rather than bad takes.
    clusters = {w for w, n in weak.items() if n >= 3 and n == totals['word', w]}
    coverage = defaultdict(dict)
    for (kind, key), n in sorted(totals.items()):
        count = flagged[kind, key]
        coverage[kind][key] = {'before': n, 'flagged': count, 'kept': n if policy.profile == 'audit' else n-count}
    with (output / 'filter.jsonl').open(encoding='utf-8') as records, \
            (output / 'review.jsonl').open('w', encoding='utf-8') as review, \
            (output / 'replacement.jsonl').open('w', encoding='utf-8') as replacement:
        for r in map(json.loads, records):
            uid = r['id']
            recurring = sorted(clusters.intersection(r['words']))
            if uid in suspects or recurring:
                write(review, dict(**r, repeated_prompt=uid in repeated, no_remaining_take=uid in lost,
                                   recurring_weak_words=recurring))
            if uid in excluded:
                write(replacement, dict(id=uid, speaker=r['speaker'], text=r['text'],
                                        review_first=uid in repeated or bool(recurring),
                                        no_remaining_take=uid in lost,
                                        lost_words=sorted(w for w in set(r['words']) if w and not coverage['word'][w]['kept']),
                                        lost_phones=sorted(p for p in set(r['phones']) if not coverage['phone'][p]['kept'])))
    summary = dict(settings=policy.settings(), before=len(seen), flagged=len(suspects), excluded=len(excluded),
                   kept=len(seen)-len(excluded), reasons=dict(reasons), recurring_weak_words=sorted(clusters),
                   repeated_prompts=sum(ids[0] in repeated for ids in families.values()),
                   lost_prompts=sum(ids[0] in lost for ids in families.values()),
                   lost_multi_take_prompts=sum(len(ids)>1 and ids[0] in lost for ids in families.values()))
    with (output / 'coverage.json').open('w', encoding='utf-8') as stream:
        write(stream, {**summary, 'groups': coverage})
    print('Local QC:', json.dumps({k:v for k,v in summary.items() if k not in ('settings', 'recurring_weak_words')}))
    missing = [name for name, c in coverage['speaker'].items() if not c['kept']]
    if not seen or missing:
        raise ValueError(f'empty training data or lost entire speakers {missing}; inspect coverage.json before publishing')
    summary['reports'] = {name: sha256(output / name) for name in REPORTS}
    return excluded, summary


def complete(output, metadata):
    """The completion marker is published last and never overwrites a previous dataset."""
    path = output / 'annotations.json'
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(metadata, indent=1), encoding='utf-8')
    tmp.replace(path)


def propagate(source, output, metadata):
    """Carry QC through CREPE/pitch labelling (rows may be reserialized)."""
    import shutil
    report = metadata.get('filter')
    if not report:
        return {}
    if sha256(source / 'train.jsonl') != report['train_sha256']:
        raise ValueError('training selection changed after filtering')
    for name in REPORTS:
        if sha256(source / name) != report['reports'][name]:
            raise ValueError(f'stale filter report {name}')
        shutil.copyfile(source / name, output / name)
    return {'filter': {**report, 'train_sha256': sha256(output / 'train.jsonl')}}
