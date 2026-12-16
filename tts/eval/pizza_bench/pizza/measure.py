"""Record the native process' per-request timings using the common results schema."""
import hashlib, json, os, statistics, subprocess, sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
exe, weights, model_id = sys.argv[1:]
cpus = sorted(os.sched_getaffinity(0))
assert len(cpus) == 1, 'Use run.sh to pin one logical CPU'
text = Path(os.getenv('BENCH_TEXT', root / 'provisional.txt'))
prompts = text.read_text().splitlines()
out = Path(os.getenv('BENCH_RESULTS', root / 'results'))
out.mkdir(exist_ok=True, parents=True)
metadata = dict(voice='achernar', seed=0, runtime='native Rust release, eSpeak-NG en-us CLI',
                weights=Path(weights).name, sha256=hashlib.sha256(Path(weights).read_bytes()).hexdigest())
record = dict(id=model_id, metadata=metadata, cpu=cpus, prompts=prompts, load_start=os.getloadavg(), passes=[])
lines = subprocess.check_output([exe, weights, text], text=True).splitlines()
for i in range(3):
    rows = []
    for j, prompt in enumerate(prompts):
        a, b, samples, wall, cpu, p = lines.pop(0).split(' ', 5)
        assert (int(a), int(b), p) == (i, j, prompt)
        rows.append(dict(samples=int(samples), rate=24000, wall=float(wall), cpu=float(cpu)))
    duration = sum(r['samples']/r['rate'] for r in rows)
    wall = sum(r['wall'] for r in rows)
    record['passes'].append(dict(audio=duration, wall=wall, speed=duration/wall, items=rows))
    print(model_id, lines.pop(0), flush=True)
record.update(speed=statistics.median(p['speed'] for p in record['passes']), load_end=os.getloadavg())
print(lines.pop(0))
(out / f'{model_id}.json').write_text(json.dumps(record, indent=2)+'\n')
