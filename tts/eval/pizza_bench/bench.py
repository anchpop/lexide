"""One warm-up, three timed passes. Invoke adapters through run.sh."""
import json
import os
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def measure(model_id, synth, metadata):
    import numpy as np
    cpus = sorted(os.sched_getaffinity(0))
    assert len(cpus) == 1, 'Use run.sh to pin one logical CPU'
    prompts = Path(os.getenv('BENCH_TEXT', ROOT / 'provisional.txt')).read_text().splitlines()
    assert len(prompts) == 5 and all(prompts)
    out = Path(os.getenv('BENCH_RESULTS', ROOT / 'results'))
    out.mkdir(exist_ok=True, parents=True)
    record = dict(id=model_id, metadata=metadata, cpu=cpus, prompts=prompts,
                  load_start=os.getloadavg(), passes=[])
    synth(prompts[0])
    for i in range(3):
        rows = []
        for j, text in enumerate(prompts):
            cpu = time.process_time()
            start = time.perf_counter()
            wav, sr = synth(text)
            wall = time.perf_counter() - start
            cpu = time.process_time() - cpu
            a = np.asarray(wav).squeeze()
            assert a.ndim == 1 and a.size and np.isfinite(a).all() and a.any()
            rows.append(dict(samples=int(a.size), rate=int(sr), wall=wall, cpu=cpu))
            if i == 0 and os.getenv('BENCH_AUDIO'):
                import soundfile as sf
                path = Path(os.environ['BENCH_AUDIO']) / model_id
                path.mkdir(exist_ok=True, parents=True)
                sf.write(path / f'{j}.wav', a, sr)
            del a, wav
        duration = sum(r['samples']/r['rate'] for r in rows)
        wall = sum(r['wall'] for r in rows)
        record['passes'].append(dict(audio=duration, wall=wall, speed=duration/wall, items=rows))
        print(model_id, i + 1, duration/wall, flush=True)
    record.update(speed=statistics.median(p['speed'] for p in record['passes']), load_end=os.getloadavg())
    (out / f'{model_id}.json').write_text(json.dumps(record, indent=2)+'\n')
    return record
