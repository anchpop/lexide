"""Validate request-level results, emit speeds.json to stdout. Run from this directory."""
import json
import math
import statistics
from pathlib import Path

names = {
    'pizza': 'Pizza TTS', 'paradee': 'Paradee 8M', 'matcha': 'Matcha-TTS',
    'nano-edge-tts': 'nano-edge-tts', 'piper': 'Piper Medium', 'linnet': 'Linnet en-35M',
    'supertonic-2': 'Supertonic 2', 'supertonic-3': 'Supertonic 3', 'kokoro': 'Kokoro 82M',
    'kitten-mini': 'KittenTTS Mini', 'kitten-nano': 'KittenTTS Nano', 'kitten-micro': 'KittenTTS Micro',
    'pocket': 'Pocket TTS 100M', 'pocket-2m': 'Pocket TTS 2M', 'pocket-7m': 'Pocket TTS 7M',
    'pocket-18m': 'Pocket TTS 18M',
}
texts = Path('provisional.txt').read_text().splitlines()
results = []
cores = set()
for key, name in names.items():
    r = json.loads(Path(f'results/{key}.json').read_text())
    assert r['prompts'] == texts and r['id'] == key and len(r['passes']) == 3, key
    cores.update(r['cpu'])
    speeds = []
    for p in r['passes']:
        rows = p['items']
        assert len(rows) == 5 and all(min(i['samples'], i['rate'], i['wall']) > 0 for i in rows), key
        audio = sum(i['samples']/i['rate'] for i in rows)
        wall = sum(i['wall'] for i in rows)
        assert math.isclose(p['audio'], audio) and math.isclose(p['wall'], wall), key
        assert math.isclose(p['speed'], audio / wall), key
        speeds.append(audio / wall)
    speed = statistics.median(speeds)
    assert math.isclose(speed, r['speed']), key
    results.append(dict(id=key, name=name, speed=speed))
assert len(cores) == 1, cores
print(json.dumps(sorted(results, key=lambda x: -x['speed']), indent=2))
