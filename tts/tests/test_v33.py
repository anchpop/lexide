"""Offline checks; no pretrained models, audio, network, or GPU required."""

import argparse
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import torch

from pizza import encoder, tiny, v33, v33_run
from pizza.config import Config
from pizza.text import SYMBOLS, tokenize
from pizza.v33_corrector import align
from pizza.v33_predictor import Generator


def example(text, phones):
    return dict(text=text, grams=[dict(words=[text], phonemes=phones, count=1, pos=["VERB"])])


class Fresh(unittest.TestCase):
    def test_current_yap_only_and_holdout(self):
        with tempfile.TemporaryDirectory() as d:
            data = Path(d) / "data"
            root = Path(d)
            for name in ("vocab.txt", "config.json", "model.safetensors"):
                (root / name).write_bytes(b"fixture")
            current = example("read", "ɹ ˈɛ d")
            path = root / "tts_sentences.jsonl"
            path.write_text("\n".join(map(json.dumps, [current, example("live", "l ˈɪ v")])))
            stale = root / "eng_sentences.jsonl"
            stale.write_text(json.dumps(example("read", "ɹ ˈiː d")))
            (root / "validation.jsonl").write_text(json.dumps(dict(text="LIVE!")))
            (root / "annotations.json").write_text(json.dumps(dict(complete=True)))
            args = argparse.Namespace(labels=root, yap=path, tiny=root, smoke=False, legacy_unfiltered=True)
            with patch.object(v33_run, "python") as calls, patch.object(v33_run, "record_sources"):
                v33_run.prepare(args, data)
            invocation = calls.call_args_list[0].args
            self.assertEqual(invocation[3 : invocation.index("--validation")], (path,))
            # Even generic multi-source preparation selects the first accepted reading.
            encoder.prepare(
                argparse.Namespace(
                    validation=[root / "validation.jsonl"],
                    sentences=[path, stale],
                    max_tokens=96,
                    max_words=24,
                    output=data / "text.pkl",
                )
            )
            corpus = pickle.loads((data / "text.pkl").read_bytes())
            self.assertEqual((len(corpus["train"]), len(corpus["validation"])), (1, 1))
            ids, seq = corpus["train"][0]
            self.assertGreater(ids[0], 0)
            self.assertEqual(seq[:, 0].tolist(), list(tokenize(current["grams"]).ids))

    def test_mask_occurrences_before_contextualizing(self):
        p = tokenize(
            [
                example("read", "ɹ ˈɛ d")["grams"][0],
                dict(words=[","], phonemes="", count=0, pos=["PUNCT"]),
                example("read", "ɹ ˈiː d")["grams"][0],
            ]
        )
        self.assertEqual(tiny.pieces(p.words, p.ids, p.word, [True, False]), (["[MASK]", ",", "read"], [0, -1, 1]))

    def test_legacy_encoder_and_optional_bert(self):
        legacy = encoder.TextEncoder(len(SYMBOLS), 192)
        fresh = encoder.TextEncoder(len(SYMBOLS), 192, tiny=True)
        self.assertEqual(fresh.load_state_dict(legacy.state_dict(), strict=False).missing_keys, ["tiny.weight"])
        spelling = torch.tensor([[encoder.word_bytes("read")]])
        torch.testing.assert_close(legacy.word_states(spelling), fresh.word_states(spelling, torch.zeros(1, 1, tiny.WIDTH)))
        with self.assertRaises(ValueError):
            fresh.word_states(spelling)

    def test_shared_frozen_state_and_free_running_controls(self):
        torch.manual_seed(47)
        model = v33.Model(Config(speakers=v33.SPEAKERS)).eval().requires_grad_(False)
        gen = Generator().eval()
        p = tokenize(example("read", "ɹ ˈɛ d")["grams"])
        items = [torch.tensor([x]) for x in (p.ids, p.lexical(), p.word, [encoder.word_bytes("read")])]
        inputs = [*items, torch.randn(1, 1, tiny.WIDTH), torch.tensor([0])]
        with patch.object(model.encoder, "forward", wraps=model.encoder.forward) as call:
            h, d, c = v33.predict(model, gen, inputs)
            self.assertEqual(call.call_count, 1)
        self.assertEqual(h.shape, (1, len(p), 192))
        self.assertEqual(c.shape, (1, int(d.sum()), 4))
        self.assertTrue(torch.isfinite(c).all())
        self.assertFalse(h.requires_grad)

    def test_unmatched_pause_has_no_corrector_target(self):
        _, valid = align(
            torch.tensor([[2, 1, 1]]), torch.zeros(1, 4, 4), torch.tensor([[1, 0, 1]]), torch.zeros(1, 2, 4)
        )
        self.assertEqual(valid.tolist(), [[True, True, False, True]])
