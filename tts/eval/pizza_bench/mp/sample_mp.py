"""Single request for the original Pizza site prompt, outside all timers."""
import os
import subprocess
from pathlib import Path
import numpy as np


def sample(name, synth):
    text = "Unfortunately the universe doesn't agree with me. We'll see which one of us is still standing when this is over."
    samples, sr = synth(text)
    samples = np.asarray(samples, dtype='<f4').ravel()
    assert samples.size and np.isfinite(samples).all() and samples.any()
    out = Path(os.environ['BENCH_AUDIO']) / 'clips' / f'{name}.mp3'
    out.parent.mkdir(exist_ok=True, parents=True)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(sr),
                    '-ac', '1', '-i', 'pipe:0', '-ar', '24000', '-ac', '1',
                    '-c:a', 'libmp3lame', '-b:a', '48k', str(out)],
                   input=samples.tobytes(), check=True)
