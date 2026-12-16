from importlib.metadata import version
from unittest.mock import patch
import numpy as np
import onnxruntime as ort
from piper_tts import PiperVoice
from bench import measure

ort.set_seed(0)
# PiperVoice.load creates a fresh SessionOptions internally. Override just
# thread counts at load, leaving the library's session and inference intact.
options = ort.SessionOptions()
options.intra_op_num_threads = options.inter_op_num_threads = 1
with patch.object(ort, 'SessionOptions', return_value=options):
    voice = PiperVoice.load('assets/en_US-ljspeech-medium.onnx')
actual = voice.session.get_session_options()
assert actual.intra_op_num_threads == actual.inter_op_num_threads == 1


def synth(text):
    parts = [chunk.audio_float_array for chunk in voice.synthesize(text)]
    return (parts[0] if len(parts) == 1 else np.concatenate(parts)), voice.config.sample_rate


measure('piper', synth, dict(voice='en_US-ljspeech-medium',
      runtime=f"piper-tts {version('piper-tts')}, ONNX Runtime {ort.__version__} CPU",
      model='rhasspy/piper-voices@58a8b9408e89ae616f72cdef2df05ebce43aa58d',
      settings='PiperVoice.synthesize defaults, float PCM, ORT 1/1 threads, seed 0'))

from sample_mp import sample
sample("piper", synth)
