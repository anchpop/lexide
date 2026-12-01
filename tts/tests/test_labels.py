import numpy as np
import torch

from pizza import labels
from pizza.text import SYMBOL_TO_ID


def test_bridged_obstruent_singleton_stays_voiced(tmp_path, monkeypatch):
    # The alignment puts a consonant just ahead of the acoustic end of the vowel.
    voice = torch.tensor([1.0, 1.0, 0.2, 0.4, 0.2, 1.0, 1.0])
    n = len(voice)
    record = {"wave": torch.zeros(n * 256), "prosody": torch.zeros(n, 3), "periodicity": voice}
    state = np.ones(n, dtype=np.uint8)
    monkeypatch.setattr(labels, "pulse_pitch", lambda *args: (np.full(n, 200.0), np.zeros(n, bool)))
    monkeypatch.setattr(labels, "pulse_jitter", lambda *args: (state, np.zeros(n), np.zeros(n, bool)))
    row = {"tokens": [SYMBOL_TO_ID["i"], SYMBOL_TO_ID["t"]], "durations": [2, 5], "path": "clip.pt"}
    labels.label(row, record, state, np.zeros(n), tmp_path)
    with np.load(tmp_path / "clip.npz") as sidecar:
        assert sidecar["bridge"][3]
        assert sidecar["voice"][3] == 1
