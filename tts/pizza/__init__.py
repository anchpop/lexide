"""Lexide speech: small text-to-speech models trained from scratch, one per language.

The speech model loads no pretrained weights. A pretrained phoneme recogniser and a creak classifier are used only
by the annotation and labelling steps, and a frozen speech model (mHuBERT) only as a training loss.
"""

from .config import Config

__all__ = ["Config"]
