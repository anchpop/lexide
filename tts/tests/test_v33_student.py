"""Offline checks of the prosody student, its teacher and their score."""

import unittest

import torch

from pizza import v33_student as s
from pizza.tiny import WIDTH
from pizza.v33_codec import Codec
from pizza.v33_prosody import Reader


def sentence():
    """Two words of two phones and one phone, with a pause between them, through a random codec."""
    torch.manual_seed(3)
    codec = Codec().eval().requires_grad_(False)
    seq = torch.tensor([[[5, 0], [6, 0], [2, -1], [7, 1]]])
    cond = codec.condition(torch.randn(1, 4, 192), torch.randn(1, 16), seq, 2, torch.randn(1, 2, WIDTH))
    mu, lv = codec.prior(*cond)
    return codec, dict(cond=cond, keep=torch.ones(1, 2, dtype=torch.bool), mu=mu, sd=(0.5 * lv).exp())


class ProsodyStudent(unittest.TestCase):
    def test_padding_is_ignored_and_readings_differ(self):
        torch.manual_seed(1)
        model = s.Student().eval()
        ctx = torch.randn(1, 5, 577 + WIDTH)
        keep = torch.tensor([[True, True, True, False, False]])
        noise = torch.randn(1, 32), torch.randn(1, 5, 32)
        a = model.run(model.embed(ctx), keep, *noise)
        ctx[:, 3:] = 100
        torch.testing.assert_close(a, model.run(model.embed(ctx), keep, *noise))
        x, y = model.draw(ctx, keep, 2)
        self.assertGreater((x - y).abs()[:3].min(), 0)
        self.assertEqual(x[3:].abs().max(), 0)
        torch.testing.assert_close(model(ctx, keep, gain=0.0), model(ctx, keep, gain=0.0))

    def test_flow_draws(self):
        torch.manual_seed(1)
        model, keep = s.Flow(d=96, features=64).eval(), torch.ones(2, 3, dtype=torch.bool)
        ctx = torch.randn(2, 3, 577 + 64)
        self.assertEqual(model.draw(ctx, keep, 4, steps=2).shape, (8, 3, 32))
        self.assertTrue(model.loss(ctx, keep, torch.randn(2, 3, 32)).isfinite())

    def test_score_prefers_the_reference_distribution(self):
        codec, b = sentence()
        draw = lambda n, spread: b["mu"] + b["sd"] * spread * torch.randn(n, 2, 32)
        x, dt = codec.decode(draw(64, 1.0), *(q.repeat_interleave(64, 0) for q in b["cond"]))
        score = {k: float(s.energy_score(codec, draw(64, k), b, (x, dt))[0]) for k in (0.01, 1.0, 8.0)}
        self.assertLess(score[1.0], score[0.01])
        self.assertLess(score[1.0], score[8.0])

    def test_word_starts_survive_respelling(self):
        self.assertEqual(Reader.starts("Don’t pay $5 now", ["don't", "pay", "five", "now"]), [0, 6, 9, 13])


if __name__ == "__main__":
    unittest.main()
