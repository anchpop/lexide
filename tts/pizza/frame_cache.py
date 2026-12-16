"""Audio-only cache for the Lexide phonetizer's phone head. No network access.

Hash the exact mono f32le samples the endpoint sees, not a file path or even
WAV bytes (container metadata can change). Neither transcript, Yap labels,
voice nor alignment/filter settings are recognizer inputs. Keep them out.
"""
import base64
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile
import zlib

import numpy as np
import soundfile as sf

# Pin deliberately, alongside pronunciation/modal/wav2vec2_phoneme.py. Never
# infer a desired revision from the first file or the first live response.
IDENTITY = dict(model_id="anchpop/lexide-pronunciation-merged",
                model_revision="95f4b185676627ffe566e8760349ebb42cc55dde",
                deploy_marker="95f4b1856766", decoder_version="nonblank_v1")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


@dataclass(frozen=True)
class FrameInput:
    local: Path
    path: Path
    key: dict
    pcm: bytes

    @classmethod
    def read(cls, set_dir, row, language, cache=None, identity=None):
        if row.get('language', language) != language:
            raise ValueError(f"expected {language}, got {row['language']}")
        clip = row.get('clip') or row['id']
        if not clip or Path(clip).name != clip:
            raise ValueError(f'invalid clip id: {clip}')
        try:
            audio, rate = sf.read(set_dir / row['wav'], dtype='float32')
        except sf.LibsndfileError as error:
            raise ValueError(f'cannot read audio: {error}') from error
        if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
            raise ValueError('expected nonempty finite mono audio')
        pcm = audio.astype('<f4', copy=False).tobytes()
        key = dict(version=1, language=language, sample_rate=rate, samples=len(audio),
                   pcm_sha256=hashlib.sha256(pcm).hexdigest(), identity=IDENTITY if identity is None else identity)
        local = set_dir / 'frames' / f'{clip}.json'
        name = digest(key)
        return cls(local, local if cache is None else cache / name[:2] / f'{name}.json', key, pcm)

    def request(self):
        return dict(audio_f32_b64=base64.b64encode(self.pcm).decode(), sample_rate=self.key['sample_rate'],
                    language=self.key['language'], return_frame_matrix=True)

    def load(self, *, allow_legacy=False):
        record = json.loads(self.path.read_bytes())
        if not isinstance(record, dict):
            raise ValueError('invalid frame record')
        if 'cache' not in record:
            if not allow_legacy or self.path != self.local or 'checksum' in record:
                raise ValueError('legacy frames have no audio hash; use --import-legacy with --frame-cache')
            self.validate(record)
            return record
        meta = record['cache']
        if not isinstance(meta, dict) or meta.get('key') != self.key or record.get('identity') != self.key['identity']:
            raise ValueError('frame cache audio, language or recognizer mismatch')
        # All writers validate the expensive compressed matrix before sealing.
        checksum = record.pop('checksum', None)
        if digest(record) != checksum:
            raise ValueError('frame cache checksum mismatch')
        record['checksum'] = checksum
        return record

    def validate(self, record):
        if record.get('identity') != self.key['identity']:
            raise ValueError('unexpected recognizer identity')
        if 'trained_against_g2p' not in record:
            raise ValueError('missing phonetizer provenance')
        if record.get('sample_rate') != 16000 or record.get('frame_rate_ms') != 20:
            raise ValueError('unsupported frame grid')
        # Wav2vec2: torchaudio resamples to ceil(N*16000/rate), receptive
        # field 400, stride 320. Catch wrong-length legacy pairings too.
        rate = self.key['sample_rate']
        samples = (self.key['samples'] * 16000 + rate - 1) // rate
        frames = (samples - 400) // 320 + 1
        try:
            head = record['phone']
            labels = head['labels']
            width = len(labels)
            if (frames < 1 or head['shape'] != [frames, width] or not isinstance(labels, list)
                    or not all(isinstance(x, str) for x in labels) or len(set(labels)) != width
                    or type(head['blank_id']) is not int or not 0 <= head['blank_id'] < width
                    or head['encoding'] != 'zlib+base64' or head['dtype'] != 'float16'
                    or head['value_semantics'] != 'joint_log_probability'):
                raise ValueError('incompatible phone matrix metadata or audio length')
            packed = base64.b64decode(head['data'], validate=True)
            values = np.frombuffer(zlib.decompress(packed), dtype='<f2').reshape(frames, width)
            # Masked columns legitimately contain -inf.
            best = values.max(axis=1)
            if not np.isfinite(best).all() or (best > 0).any():
                raise ValueError('invalid phone log probabilities')
        except (KeyError, TypeError, zlib.error) as error:
            raise ValueError(f'invalid phone matrix: {error}') from error

    def save(self, record, source='endpoint'):
        self.validate(record)
        sealed = {k: record[k] for k in ('identity', 'trained_against_g2p', 'frame_rate_ms', 'sample_rate', 'phone')}
        sealed['cache'] = dict(key=self.key, source=source)
        sealed['checksum'] = digest(sealed)
        _publish(self.path, json.dumps(sealed, ensure_ascii=False).encode())

    def import_local(self):
        """Explicit one-time trust in an original pairing, never overwrite it."""
        if self.local == self.path:
            raise ValueError('import requires an external frame cache')
        local = FrameInput(self.local, self.local, self.key, self.pcm)
        record = local.load(allow_legacy=True)
        source = record.get('cache', {}).get('source', 'legacy')
        if source == 'legacy':
            # Never rebind a legacy blob in this store to a different request,
            # e.g. when re-importing a set after editing a WAV in place.
            name = digest(record['phone'])
            marker = self.path.parents[1] / 'legacy' / name[:2] / name
            try:
                _publish(marker, digest(self.key).encode(), exclusive=True)
            except FileExistsError:
                if marker.read_text() != digest(self.key):
                    raise ValueError('legacy matrix already imported for different audio or language')
        self.save(record, source)


def _publish(path, data, *, exclusive=False):
    """Readers see complete records even if a batch fails or two imports race."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    staged = Path(tmp.name)
    try:
        with tmp:
            tmp.write(data)
        if exclusive:
            path.hardlink_to(staged)
        else:
            staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def load_frame(set_dir, row, language, cache=None, identity=None, *, allow_legacy=False):
    """Read only. A specified shared cache never falls back to per-clip files."""
    return FrameInput.read(set_dir, row, language, cache, identity).load(allow_legacy=allow_legacy)
