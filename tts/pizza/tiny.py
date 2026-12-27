"""Frozen word features of the one small BERT that every text-reading part of the model shares.

Use PIZZA_TINY for a local Hugging Face checkpoint; persist its identity, not a
machine-specific path. The public student's actual inputs come from the runtime.
"""

from functools import lru_cache
import hashlib
import os
from pathlib import Path

import torch

from .text import PUNCTUATION, SYMBOLS

LAYERS = (2, 3)  # each layer-normalized, concatenated
WIDTH = 512


def root():
    if not os.environ.get("PIZZA_TINY"):
        raise ValueError("Set PIZZA_TINY to the local BERT-Tiny directory")
    return Path(os.environ["PIZZA_TINY"]).resolve()


def fingerprint():
    sha = hashlib.sha256()
    for name in ("config.json", "vocab.txt", "model.safetensors"):
        sha.update((root() / name).read_bytes())
    return sha.hexdigest()


def pieces(words, tokens, owners, hide=()):
    """Retain punctuation in context but pool only spoken words, as in v32."""
    result, indices, n = [], [], 0
    for token, index in zip(tokens, owners, strict=True):
        if index >= n:
            if index != n:
                raise ValueError("non-contiguous owner indices")
            result.append("[MASK]" if len(hide) and hide[n] else (words[n] or "[UNK]").replace("’", "'"))
            indices.append(n)
            n += 1
        elif index < 0 and SYMBOLS[token] in PUNCTUATION:
            result.append(SYMBOLS[token])
            indices.append(-1)
    if not n or n != len(words):
        raise ValueError("word count differs from phone groups")
    return result, indices


class Tiny:
    def __init__(self, path, device):
        from transformers import BertModel, BertTokenizerFast

        self.tokenizer = BertTokenizerFast.from_pretrained(path, local_files_only=True)
        self.model = BertModel.from_pretrained(path, local_files_only=True, add_pooling_layer=False)
        self.model.to(device).eval().requires_grad_(False)
        if self.model.config.hidden_size * len(LAYERS) != WIDTH:
            raise ValueError("unexpected BERT width")

    @torch.no_grad()
    def encode(self, items):
        text, groups = zip(*(pieces(*item) for item in items))
        inputs = self.tokenizer(list(text), is_split_into_words=True, padding=True, return_tensors="pt")
        width = inputs.input_ids.size(1)
        if width > self.model.config.max_position_embeddings:
            raise ValueError("BERT context too long; split the sentence before training")
        owners = torch.tensor(
            [[groups[i][j] if j is not None else -1 for j in inputs.word_ids(i)] for i in range(len(items))]
        )
        words = max(len(item[0]) for item in items)
        mask = owners[:, None] == torch.arange(words)[None, :, None]
        count = mask.sum(-1, keepdim=True)
        if int((count > 0).sum()) != sum(len(item[0]) for item in items):
            raise ValueError("empty wordpiece alignment")
        pool = (mask.float() / count.clamp_min(1)).to(self.model.device)
        states = self.model(**inputs.to(self.model.device), output_hidden_states=True).hidden_states
        hidden = torch.cat([torch.nn.functional.layer_norm(states[k].float(), states[k].shape[-1:]) for k in LAYERS], -1)
        return pool @ hidden


@lru_cache(maxsize=2)
def _get(path, identity, device):
    if fingerprint() != identity:
        raise ValueError("PIZZA_TINY does not match the encoder checkpoint")
    return Tiny(path, device)


def get(identity, device):
    return _get(root(), identity, str(device))
