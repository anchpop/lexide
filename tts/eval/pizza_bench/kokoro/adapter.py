"""Run from this directory via ../run.sh. Official pipelines, raw text to PCM."""
import os
import sys
from importlib.metadata import version
from pathlib import Path

os.environ.update(HF_HOME=str(Path('.hf').resolve()), HF_HUB_OFFLINE='1')
import numpy as np
from bench import measure

model_id = sys.argv[1]
voice = 'af_heart'
meta = dict(voice=voice, misaki=version('misaki'), spacy=version('spacy'), speed=1.0)
if model_id == 'paradee':
    from paradee import Paradee, SAMPLE_RATE
    repo = Path('assets/sahilmahendrakar/Paradee-8M-v1.3')
    tts = Paradee(model_path=repo / 'onnx/paradee_int8.onnx', config_path=repo / 'config.json')
    so = tts.session.get_session_options()
    assert so.intra_op_num_threads == so.inter_op_num_threads == 1
    meta.update(runtime=f"Paradee {version('paradee')}, ONNX Runtime {version('onnxruntime')} CPU, INT8",
                checkpoint='sahilmahendrakar/Paradee-8M-v1.3', frontend='Misaki + Paradee default fallback')

    def synth(text):
        return tts(text, voice=voice), SAMPLE_RATE
else:
    assert model_id in ('nano-edge-tts', 'kokoro')
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    from kokoro import KPipeline
    if model_id == 'nano-edge-tts':
        sys.path.insert(0, str(Path('assets/drmhse/nano-edge-tts').resolve()))
        from nano_edge_tts import load
        pipe = KPipeline(lang_code='a', model=load())
        meta['decoder'] = 'drmhse/nano-edge-tts'
    else:
        pipe = KPipeline(lang_code='a')
    meta.update(runtime=f"Kokoro {version('kokoro')}, PyTorch {torch.__version__} CPU, FP32",
                checkpoint='hexgrad/Kokoro-82M v1.0', frontend='KPipeline American English',
                parameters=sum(p.numel() for p in pipe.model.parameters()))

    def synth(text):
        return np.concatenate([r.audio.numpy() for r in pipe(text, voice=voice)]), 24000


if '--clip-only' not in sys.argv:
    measure(model_id, synth, meta)

if '--clip-only' in sys.argv or '--clip' in sys.argv:
    import subprocess
    text = ("Unfortunately the universe doesn't agree with me. "
            "We'll see which one of us is still standing when this is over.")
    audio, rate = synth(text)
    assert rate == 24000 and np.isfinite(audio).all() and audio.any()
    path = Path('../clips') / (model_id + '.mp3')
    path.parent.mkdir(exist_ok=True)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(rate),
                    '-ac', '1', '-i', '-', '-b:a', '48k', str(path)],
                   input=np.asarray(audio, dtype='<f4').tobytes(), check=True)
