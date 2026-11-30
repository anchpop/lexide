from pathlib import Path
from voca.speak import load_model

RUN = Path('/data/coding/lexide-tts-runs/eng-decoder-v17m-nonorm')
TEACHER = RUN.parent/'eng-decoder-v16-wavehax/inference.pt'


def renderer(name):
    return load_model(TEACHER if name == 'v16' else RUN/name/'inference.pt')
