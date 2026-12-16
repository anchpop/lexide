"""Frame reuse/invalidation and offline operation with a synthetic two-frame clip."""
import base64
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zlib

import numpy as np
import soundfile as sf

from pizza.frame_cache import FrameInput, IDENTITY, load_frame
from scripts import fetch_frames


def frame():
    data = np.array([[-0.1, -2], [-np.inf, 0]], dtype='<f2')
    phone = dict(dtype='float16', encoding='zlib+base64', value_semantics='joint_log_probability',
                 labels=['_', 'a'], blank_id=0, shape=[2, 2], data=base64.b64encode(zlib.compress(data.tobytes())).decode())
    return dict(identity=IDENTITY, phone=phone, frame_rate_ms=20, trained_against_g2p='training', sample_rate=16000)


class FrameCacheTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / 'shared'
        self.wave = self.root / 'a.wav'
        self.row = dict(id='a', wav='a.wav', language='eng', text='a')
        self.manifest = self.root / 'manifest.jsonl'
        self.manifest.write_text(json.dumps(self.row) + '\n')
        sf.write(self.wave, np.ones(720) * .25, 16000)
        self.item = FrameInput.read(self.root, self.row, 'eng')
        self.args = [str(self.root), '--language', 'eng']
        self.shared = self.args + ['--frame-cache', str(self.cache)]

    def test_offline_import_and_relabel(self):
        self.item.local.parent.mkdir()
        old = json.dumps(frame())
        self.item.local.write_text(old)
        with self.assertRaisesRegex(ValueError, 'no audio hash'):
            self.item.load()
        self.assertEqual(self.item.load(allow_legacy=True), frame())
        with patch.object(fetch_frames, 'fetch', side_effect=AssertionError('network')):
            fetch_frames.main(self.shared + ['--import-legacy'])
            self.assertEqual(self.item.local.read_text(), old)
            new = dict(self.row, id='renamed', text='other', voice='new', grams=[{'phonemes': 'b'}], threshold=.75)
            self.manifest.write_text(json.dumps(new))
            fetch_frames.main(self.shared + ['--offline'])
            fetch_frames.main(self.shared)
            record = load_frame(self.root, new, 'eng', self.cache)
            self.assertEqual(record['phone'], frame()['phone'])
            self.assertEqual(record['cache']['source'], 'legacy')
            # Same duration, ID, and file size; repeated migration must not silently rebind.
            sf.write(self.wave, np.zeros(720), 16000)
            with self.assertRaises(FileNotFoundError):
                load_frame(self.root, self.row, 'eng', self.cache, allow_legacy=True)
            with self.assertRaisesRegex(ValueError, 'already imported'):
                FrameInput.read(self.root, self.row, 'eng', self.cache).import_local()

    def test_every_input_changes_key(self):
        self.item.save(frame())
        for field in IDENTITY:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'mismatch'):
                load_frame(self.root, self.row, 'eng', identity={**IDENTITY, field: 'changed'})
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            load_frame(self.root, dict(self.row, language='jpn'), 'jpn')
        for samples, rate in ((np.ones(720) * .25, 24000), (np.zeros(720), 16000)):
            sf.write(self.wave, samples, rate)
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                load_frame(self.root, self.row, 'eng', allow_legacy=True)

    def test_bad_records_fail_closed(self):
        for change in (dict(shape=[3, 2]), dict(data='bad'), dict(blank_id=2), dict(labels=['a', 'a']), dict(dtype='f32')):
            bad = frame()
            bad['phone'].update(change)
            with self.assertRaises(ValueError):
                self.item.save(bad)
            self.assertFalse(self.item.path.exists())
        self.item.save(frame())
        bad = self.item.load()
        bad['phone']['labels'][0] = 'other'
        self.item.path.write_text(json.dumps(bad))
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.item.load()
        with patch.object(fetch_frames, 'fetch', side_effect=AssertionError('network')):
            with self.assertRaises(SystemExit):
                fetch_frames.main(self.args)
            self.item.path.unlink()
            with self.assertRaises(SystemExit):
                fetch_frames.main(self.args + ['--offline'])

    def test_mocked_fetch_deduplicates_and_checks_endpoint(self):
        matrix = frame()
        matrix.pop('identity')
        matrix['heads'] = {'phone': matrix.pop('phone')}
        body = dict(IDENTITY, results=[dict(frame_matrix=matrix)])
        for bad in (dict(body, decoder_version='other'), dict(body, results=[])):
            with self.assertRaises(ValueError):
                fetch_frames.store_batch([self.item], bad)
            self.assertFalse(self.item.path.exists())
        with self.manifest.open('a') as f:
            f.write(json.dumps(dict(self.row, id='duplicate')))
        with patch.object(fetch_frames, 'fetch', return_value=body) as api:
            fetch_frames.main(self.shared)
            fetch_frames.main(self.shared)
            api.assert_called_once()
            self.assertEqual(len(api.call_args.args[0]), 1)
            got = load_frame(self.root, self.row, 'eng', self.cache)
            self.assertEqual(got['phone'], frame()['phone'])
            self.assertEqual(got['cache']['source'], 'endpoint')
