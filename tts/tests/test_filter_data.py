"""Offline CLI integration on invented waveforms, alignments and frame matrices."""
import base64
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zlib

import numpy as np
import soundfile as sf
import torch

from pizza.config import Config
from pizza.filtering import operations, Policy
from pizza.frame_cache import FrameInput, IDENTITY
from pizza.v33_run import check_selection


def read(path):
    with path.open() as stream:
        return list(map(json.loads, stream))


class Filter(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / 'raw' / 'samples'
        self.source.mkdir(parents=True)
        self.cache = self.root / 'cache'
        reuse = self.root / 'reuse'
        features = reuse / 'features' / 'samples'
        features.mkdir(parents=True)
        config = Config(feature_version=3, f0_max=600.)
        (reuse / 'annotations.json').write_text(json.dumps(dict(acoustic_root='.')))
        (reuse / 'train.jsonl').write_text(json.dumps(dict(acoustic=config.acoustic_fingerprint)))
        (reuse / 'validation.jsonl').touch()
        with (self.source / 'manifest.jsonl').open('w') as out:
            for i, text in enumerate(('good', 'bad', 'bad', 'held')):
                # Two extra confident emissions on bad/held. Legacy count threshold passes 14/12.
                wave = np.full(24000, (i+1)*.125, dtype='f')
                sf.write(self.source / f'{i}.wav', wave, 24000)
                row = dict(id=str(i), wav=f'{i}.wav', language='eng', voice='Achernar', text=text,
                           grams=[dict(phonemes='t æ '*6, words=[text], pos=['NOUN'], count=1)],
                           split='validation' if i==3 else 'train')
                print(json.dumps(row), file=out)
                path = np.zeros(49, dtype=int)
                path[8:44:3] = [1, 2]*6
                if i:
                    path[1:5:2] = [3, 4]
                lp = np.full((49, 5), -12, dtype='<f2')
                lp[np.arange(49), path] = 0.
                head = dict(dtype='float16', encoding='zlib+base64', value_semantics='joint_log_probability',
                            labels=['_', 't', 'æ', 'f', 'k'], blank_id=0, shape=list(lp.shape),
                            data=base64.b64encode(zlib.compress(lp.tobytes())).decode())
                FrameInput.read(self.source, row, 'eng', self.cache).save(dict(
                    identity=IDENTITY, phone=head, frame_rate_ms=20, trained_against_g2p='fixture', sample_rate=16000))
                torch.save(dict(wave=torch.tensor(np.pad(wave,(0,64))), mel=torch.zeros(94,80),
                                prosody=torch.zeros(94,3)), features / f'{i}.pt')
        self.build = ['pizza.build', '--set', self.source, '--reuse', reuse]
        self.view = ['pizza.filter_data', '--source', self.root/'legacy', '--data-root', self.source.parent]

    def cli(self, command, name, *extra, fail=False):
        dest = self.root/name
        cmd = [sys.executable, '-m', *command, '--workers', '1', '--frame-cache', self.cache, '--output', dest, *extra]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        self.assertEqual(bool(result.returncode), fail, result.stdout + result.stderr)
        return dest

    def test_rules(self):
        policy = Policy()
        self.assertEqual(policy.reasons(2, 'd', [], 0), ['missing_candidate'])
        self.assertEqual(policy.reasons(0, '', [2,3], 8), ['adjacent_weak_targets'])
        self.assertFalse(policy.reasons(1, 'i', [2,4], 35))
        self.assertEqual(operations(['a','b','c'], ['a']), [('=',0), ('d',1), ('d',2)])
        with self.assertRaises(ValueError):
            Policy(pair_regret=float('nan'))

    def test_build_and_offline_views(self):
        original = self.cli(self.build, 'legacy', '--filter-policy', 'legacy')
        with self.assertRaisesRegex(ValueError, 'legacy-unfiltered'):
            check_selection(original, False)
        check_selection(original, True)
        built = self.cli(self.build, 'built')
        cache_before = {p:p.stat().st_mtime_ns for p in self.cache.rglob('*.json')}
        selected = self.cli(self.view, 'selected')
        self.assertEqual(cache_before, {p:p.stat().st_mtime_ns for p in self.cache.rglob('*.json')})
        for result in (built, selected):
            check_selection(result, False)
            self.assertEqual([r['text'] for r in read(result/'train.jsonl')], ['good'])
            self.assertEqual((result/'validation.jsonl').read_bytes(), (original/'validation.jsonl').read_bytes())
            self.assertEqual(len(read(result/'filter.jsonl')), 3)
            self.assertEqual(len(read(result/'review.jsonl')), 2)
            self.assertTrue(all(r['review_first'] and r['no_remaining_take'] for r in read(result/'replacement.jsonl')))
            coverage = json.loads((result/'coverage.json').read_text())
            self.assertEqual(coverage['lost_multi_take_prompts'], 1)
            self.assertEqual(coverage['groups']['word']['bad']['kept'], 0)
        audit = self.cli(self.view, 'audit', '--filter-policy', 'audit')
        self.assertEqual((audit/'train.jsonl').read_bytes(), (original/'train.jsonl').read_bytes())
        self.assertEqual(len(read(audit/'review.jsonl')), 2)
        tuned = self.cli(self.view, 'tuned', '--filter-policy', 'balanced', '--min-gap', '3')
        self.assertEqual(len(read(tuned/'train.jsonl')), 3)
        self.cli(self.view, 'selected', fail=True)
        (selected/'train.jsonl').write_text('')
        with self.assertRaisesRegex(ValueError, 'changed'):
            check_selection(selected, False)
        sf.write(self.source/'0.wav', np.zeros(24000), 24000)
        bad = self.cli(self.view, 'bad', fail=True)
        self.assertFalse((bad/'annotations.json').exists())
