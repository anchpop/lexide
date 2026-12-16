import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from supertonic import TTS
from supertonic.config import MODEL_CONFIGS

KITTEN = {
    'kitten-nano': ('KittenML/kitten-tts-nano-0.8-fp32', 'e73cfb095bd949c786ccdcf3b8ab04eb36c47442'),
    'kitten-micro': ('KittenML/kitten-tts-micro-0.8', '1ccf72b2c2048fd17efac7de2fab32d10e225084'),
    'kitten-mini': ('KittenML/kitten-tts-mini-0.8', 'c02725660cea441db4c383af69f1f26f5cd00947'),
}
MODELS = dict(KITTEN)
for key in ('supertonic-2', 'supertonic-3'):
    config = MODEL_CONFIGS[key]
    MODELS[key] = (config['repo'], config['revision'])


def fetch():
    from huggingface_hub import snapshot_download
    for key, (repo, rev) in MODELS.items():
        snapshot_download(repo, revision=rev, local_dir=Path('weights')/key,
                          allow_patterns=['config.json','*.onnx','voices.npz','onnx/*','voice_styles/*.json'])


def run(key, clip=False):
    from bench import measure
    np.random.seed(42)
    repo, rev = MODELS[key]
    path = Path('weights')/key
    meta = dict(repo=repo, revision=rev, runtime=f'onnxruntime {ort.__version__}')
    if key in KITTEN:
        from kittenml import KittenTTS
        # The public constructor doesn't expose ORT worker counts.
        original = ort.InferenceSession
        def single_thread(*args, **kwargs):
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = opts.inter_op_num_threads = 1
            return original(*args, sess_options=opts, **kwargs)
        ort.InferenceSession = single_thread
        try:
            tts = KittenTTS(str(path.resolve()))
        finally:
            ort.InferenceSession = original
        meta.update(voice='Bella', package='kittenml 0.9.9', speed=1.0)
        def synth(text):
            return tts.generate(text, voice='Bella'), 24000
    else:
        tts = TTS(model=key, model_dir=path, auto_download=False,
                  intra_op_num_threads=1, inter_op_num_threads=1)
        style = tts.get_voice_style(voice_name='F1')
        meta.update(voice='F1', package='supertonic 1.3.1', steps=8, speed=1.05)
        def synth(text):
            return tts.synthesize(text=text, voice_style=style, lang='en')[0], tts.sample_rate
    if clip:
        import subprocess
        out = Path('../clips')
        out.mkdir(exist_ok=True)
        wav, sr = synth("Unfortunately the universe doesn't agree with me. We'll see which one of us is still standing when this is over.")
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'f32le', '-ar', str(sr), '-ac', '1',
                        '-i', '-', '-ar', '24000', '-b:a', '48k', str(out/f'{key}.mp3')],
                       input=np.asarray(wav, dtype='<f4').tobytes(), check=True)
    else:
        measure(key, synth, meta)


if __name__ == '__main__':
    if sys.argv[1:] == ['fetch']:
        fetch()
    elif sys.argv[1:] == ['clips']:
        for key in MODELS:
            run(key, clip=True)
    else:
        for key in sys.argv[1:] or MODELS:
            run(key)
