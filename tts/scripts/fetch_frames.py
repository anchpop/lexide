"""Populate or check the Pizza frame cache (run from tts/).

    python scripts/fetch_frames.py SET --language eng --frame-cache DIR --import-legacy
    python scripts/fetch_frames.py SET --language eng --frame-cache DIR --offline

Both commands above are network-free and leave SET untouched. Import only from
trusted, original clip sets: old frames contain no proof of the original audio
or language. Imports check model and geometry and pin each pairing thereafter.

Without either flag this can make billable requests, for misses only. The
normal storage layout remains SET/frames/<id>.json. --frame-cache DIR instead
uses a shared content-addressed store (same flag for pizza.build). Never
silently replace an invalid or unverified entry with a billable fetch.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pizza.frame_cache import FrameInput, IDENTITY

URL = 'https://anchpop--wav2vec2-phoneme-wav2vec2phoneme-predict-batch.modal.run'


def fetch(batch):
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    with requests.Session() as session:
        # The endpoint sometimes answers 502 while scaling up.
        retry = Retry(6, backoff_factor=5, status_forcelist=(500, 502, 503, 504), allowed_methods=None)
        session.mount('https://', HTTPAdapter(max_retries=retry))
        response = session.post(URL, json={'requests': [item.request() for item in batch]}, timeout=900)
        response.raise_for_status()
        return response.json()


def store_batch(batch, body):
    identity = {k: body[k] for k in IDENTITY}
    if identity != IDENTITY:
        raise ValueError(f'unexpected endpoint identity: {identity}, expected {IDENTITY}')
    if len(body['results']) != len(batch):
        raise ValueError('wrong number of frame results')
    errors = []
    for item, result in zip(batch, body['results']):
        if 'error' in result:
            errors.append(f"{item.local}: {result['error']}")
            continue
        matrix = result['frame_matrix']
        item.save(dict(identity=identity, trained_against_g2p=matrix['trained_against_g2p'],
                       frame_rate_ms=matrix['frame_rate_ms'], sample_rate=matrix['sample_rate'],
                       phone=matrix['heads']['phone']))
    if errors:
        raise ValueError('\n'.join(errors))
    return len(batch)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('set', type=Path)
    parser.add_argument('--language', required=True)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--parallel', type=int, default=4)
    parser.add_argument('--frame-cache', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--offline', action='store_true', help='check only, fail on any missing or invalid frame')
    mode.add_argument('--import-legacy', action='store_true', help='trust and import local frames offline into --frame-cache')
    mode.add_argument('--refresh-invalid', action='store_true', help='also fetch replacements for invalid/unverified entries')
    args = parser.parse_args(argv)
    if args.import_legacy and args.frame_cache is None:
        parser.error('--import-legacy requires --frame-cache')
    if min(args.batch, args.parallel) < 1:
        parser.error('batch size and parallelism must be positive')

    def read(row):
        return FrameInput.read(args.set, row, args.language, args.frame_cache)

    todo = {}
    seen = set()
    hits = imported = errors = 0
    with (args.set / 'manifest.jsonl').open() as manifest:
        for line in manifest:
            row = json.loads(line)
            if row['id'] in seen:
                raise ValueError(f"duplicate clip id {row['id']}")
            seen.add(row['id'])
            item = read(row)
            try:
                item.load()
                hits += 1
                continue
            except (FileNotFoundError, ValueError) as error:
                if args.offline or (not isinstance(error, FileNotFoundError) and not args.refresh_invalid):
                    print(row['id'], error, file=sys.stderr)
                    errors += 1
                    continue
            if args.import_legacy:
                try:
                    item.import_local()
                    imported += 1
                except (FileNotFoundError, ValueError) as error:
                    print(row['id'], error, file=sys.stderr)
                    errors += 1
            else:
                # Deduplicate shared entries; retain no audio while planning.
                todo[item.path] = row
    print(f'{hits} cached, {imported} imported, {errors} unavailable, {len(todo)} to fetch', flush=True)
    if errors:
        raise SystemExit('incomplete cache; no network requests made')
    if not todo:
        return

    def run(rows):
        batch = [read(row) for row in rows]
        return store_batch(batch, fetch(batch))

    rows = list(todo.values())
    done = 0
    with ThreadPoolExecutor(args.parallel) as pool:
        for n in pool.map(run, (rows[i:i + args.batch] for i in range(0, len(rows), args.batch))):
            done += n
            print(f'{done}/{len(rows)}', flush=True)


if __name__ == '__main__':
    main()
