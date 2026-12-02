"""Inference-time pauses: minimum lengths at punctuation inside the utterance."""
import torch

from pizza.config import Config
from pizza.model import Pizza
from pizza.text import BOS, EOS, SP, SYMBOL_TO_ID


def test_pause_floors():
    """A comma gets the phrase pause, ``?!`` one stop pause on its first mark, the final stop none; a dash the model
    did not pause at joins words."""
    model = Pizza(Config())
    symbols = [BOS, "ɪ", ",", "b", "?", "!", "b", "—", "ɪ", SP, "b", ".", EOS]
    tokens = torch.tensor([[SYMBOL_TO_ID[s] for s in symbols]])
    durations = torch.tensor([[5, 4, 2, 4, 3, 1, 4, 0, 4, 0, 4, 2, 0]])
    floored = model.pause_floors(durations, tokens, 0.15, 0.3)[0].tolist()
    comma, stop = 15, 29     # ceil(seconds * 24000 / 256)
    expected = durations[0].tolist()
    expected[2], expected[4] = comma, stop - 1     # the run "?!" already has the "!" frame
    assert floored == expected
