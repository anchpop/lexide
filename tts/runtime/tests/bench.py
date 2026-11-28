"""Realtime factors of two builds of the engine and of onnxruntime (one thread) on the same requests, plus parity.

    python bench.py <bundle.voca> <out dir> <name=trace binary>...
Each binary is examples/trace.rs from some build; the last one's dumps feed the onnxruntime parity check
(parity.py, which also times onnxruntime). Prints a markdown table of median realtime factors over three runs.
The engine's time covers tokens to trimmed audio; onnxruntime's covers its five stages from prepared tokens,
draw and noise to the raw wave (the difference is well under 1% of the work).
"""
import json, os, re, statistics, subprocess, sys
from pathlib import Path

here = Path(__file__).resolve().parent
bundle, out, builds = sys.argv[1], Path(sys.argv[2]), [a.split('=', 1) for a in sys.argv[3:]]
out.mkdir(parents=True, exist_ok=True)
rows = json.load(open(here.parents[1] / 'web/test/utterances.json'))
speakers = ['achernar', 'iapetus', 'kore']
requests = [{'grams': r['grams'], 'options': {'take': 9 * i, 'speed': round(1 + .1 * i, 1), 'speaker': speakers[i]}}
            for i, r in enumerate(rows)]
requests.append({'grams': [g for r in rows for g in r['grams']], 'options': {'take': 3, 'speaker': 'puck'}})
(out / 'requests.json').write_text(json.dumps(requests, ensure_ascii=False))

times = {}
for name, binary in builds:
    subprocess.run([binary, bundle, out / 'requests.json', out / name, '3'], check=True)
    times[name] = [r['times'] for r in json.loads((out / name / 'native.json').read_text())]
last = out / builds[-1][0]
parity = subprocess.run([sys.executable, here / 'parity.py', bundle, last], check=True, capture_output=True, text=True,
                        env={**os.environ, 'ORT_TIMES': '3', 'ORT_THREADS': '1'}).stdout
(out / 'parity.txt').write_text(parity)

import numpy as np
seconds = [np.load(last / f'u{u}' / 'wave.npy').size / 24000 for u in range(len(requests))]
ort = [[float(x) for x in re.search(rf'^u{u} \| speed \|.*realtime x(.*)$', parity, re.M)[1].split()]
       for u in range(len(requests))]
med = lambda xs: statistics.median(xs)
names = [n for n, _ in builds]
print('| utterance | audio | ' + ' | '.join(names) + ' | onnxruntime (1 thread) |')
print('|---|---|' + '---|' * (len(names) + 1))
for u, s in enumerate(seconds):
    cells = [f'{med([s / t for t in times[n][u]]):.1f}x' for n in names] + [f'{med(ort[u]):.1f}x']
    print(f'| u{u} | {s:.1f} s | ' + ' | '.join(cells) + ' |')
mismatch = parity.count('MISMATCH')
# One of each per utterance; float() reads nan and inf, which fail the finiteness check below.
snrs = [float(m) for m in re.findall(r'wave SNR \| (\S+) dB', parity)]
renders = [float(m) for m in re.findall(r'render \| wave \| \S+ abs, (\S+) rel', parity)]
assert len(snrs) == len(renders) == len(requests) and np.isfinite(snrs + renders).all(), parity
snr, render = min(snrs), max(renders)
print(f'\nParity vs onnxruntime ({names[-1]}): {mismatch} integer mismatches, render stage max relative error '
      f'{render:.1e}, whole-chain wave SNR min {snr:.1f} dB.')
