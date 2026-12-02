"""Voice sampling, the reading and the predictor's training signal."""

import collections
import json

import numpy as np
import pytest
import torch

from pizza.config import Config
from pizza.data import BucketSampler, TemperedSampler, collate, reading
from pizza.model import Pizza
from pizza.speak import inputs
from pizza.train import crop, prosody_losses


def test_tempered_shares():
    """p(voice) ∝ hours^alpha: 10 h against five half hours."""
    groups = ["achernar"] * 100 + [v for v in ("kore", "leda", "puck", "iapetus", "orus") for _ in range(5)]
    sizes = [1.0] * len(groups)    # achernar 100, every other voice 5
    for alpha, expected in ((1.0, 100 / 125), (0.5, 10 / (10 + 5 * 5 ** 0.5)), (0.0, 1 / 6)):
        sampler = TemperedSampler(groups, sizes, alpha, seed=0)
        assert sampler.shares["achernar"] == pytest.approx(expected)
        drawn = collections.Counter(groups[i] for i in sampler.draw(40000).tolist())
        assert drawn["achernar"] / 40000 == pytest.approx(expected, abs=0.01)
        assert drawn["kore"] / 40000 == pytest.approx((1 - expected) / 5, abs=0.01)


def test_shares_follow_audio_not_clip_count():
    """A voice's share is by its total frames: many short clips do not outweigh few long ones."""
    sampler = TemperedSampler(["a"] * 10 + ["b"] * 40, [400] * 10 + [100] * 40, 1.0, seed=0)
    assert sampler.shares == {"a": 0.5, "b": 0.5}


def test_bucket_sampler_keeps_its_shapes_and_realises_the_weights():
    torch.manual_seed(0)
    lengths = torch.randint(50, 400, (600,)).tolist()
    tokens = [n // 4 for n in lengths]
    voices = ["achernar"] * 500 + ["kore"] * 100
    sampler = BucketSampler(lengths, tokens, voices, frame_budget=2000, max_batch=8, seed=1, alpha=0.0)
    shapes = {json.dumps(s, sort_keys=True) for s in sampler.shapes}
    drawn = collections.Counter()
    for _ in range(3000):
        indices, shape = sampler.next()
        assert json.dumps(shape, sort_keys=True) in shapes and len(indices) == shape["size"]
        assert all(lengths[i] <= shape["frames"] and lengths[i] >= shape["shortest"] for i in indices)
        drawn.update(voices[i] for i in indices)
    assert drawn["kore"] / sum(drawn.values()) == pytest.approx(0.5, abs=0.02)   # alpha 0: every voice the same share


def test_render_undoes_its_delay():
    """``delayed`` there and back is the identity away from the edges, so ``Generator.render`` at a delay
    differs from the undelayed render only by what the generator ties to its own grid."""
    from pizza.styletts import delayed
    wave = torch.randn(2, 300)
    d = torch.tensor([7])
    assert torch.equal(delayed(delayed(wave, d), -d)[:, 7:-7], wave[:, 7:-7])
    assert torch.equal(delayed(wave, d)[:, 7:], wave[:, :-7])


def sentence(model):
    grams = [{"words": ["ma"], "pos": ["NOUN"], "count": 3, "phonemes": "m ˈɑː"},
             {"words": ["na"], "pos": ["NOUN"], "count": 3, "phonemes": "n ˈɑː"},
             {"words": ["."], "pos": ["PUNCT"], "count": 0, "phonemes": ""}]
    return inputs(model, grams)


def test_a_take_is_one_reading():
    """The same take reads a sentence the same way, another take differently; no take is the central reading."""
    torch.manual_seed(0)
    model = Pizza(Config(speakers=("a", "b"))).eval()
    speaker = torch.tensor([1])
    first, again, other = (model.prepare(*sentence(model), speaker, take)[1] for take in (4, 4, 5))
    center = model.prepare(*sentence(model), speaker)[1]
    assert torch.equal(first, again) and not torch.equal(first, other)
    assert torch.equal(center, model.prepare(*sentence(model), speaker)[1])


def test_reading_interpolates_regions_without_voicing():
    """Per region the mean log length of its phones and the mean pitch of its voiced frames; a region with no
    voiced frame lies between its neighbours."""
    owner = np.array([-1, 0, 0, 0, 1, 1, -1])         # five phones in two words, two frames each
    durations = np.array([1, 2, 2, 2, 2, 2, 1])
    pitch = np.linspace(-0.5, 0.5, durations.sum())
    voice = np.ones(durations.sum())
    voice[5:9] = 0      # the third and fourth phones, all of region 2's
    r = reading(owner, durations, pitch, voice).reshape(4, 2)
    assert r[:, 0] == pytest.approx([np.log1p(2)] * 4)
    assert r[1, 1] == pytest.approx(pitch[3:5].mean()) and r[3, 1] == pytest.approx(pitch[9:11].mean())
    assert r[2, 1] == pytest.approx((r[1, 1] + r[3, 1]) / 2)


def test_the_predictor_learns_from_every_head():
    """One batch through the text side: the reading flow, durations, pauses and the frame melody all get gradients,
    and the text encoder with them."""
    torch.manual_seed(0)
    config = Config(speakers=("a", "b"))
    model = Pizza(config)
    tokens, owner, lexical, spelling = sentence(model)
    durations = torch.tensor([3, 4, 6, 0, 5, 7, 2, 0])[:tokens.shape[1]]
    frames = int(durations.sum())
    controls = torch.stack((torch.linspace(-0.2, 0.3, frames), (torch.arange(frames) > 2).float(), torch.zeros(frames),
                            torch.full((frames,), 0.02)), -1)
    item = dict(tokens=tokens[0], owner=owner[0], lexical=lexical[0], durations=durations, speaker=1, spelling=spelling[0],
                wave=torch.randn(frames * 256) * 0.1, controls=controls, state=torch.ones(frames, dtype=torch.long),
                reading=torch.from_numpy(reading(owner[0].numpy(), durations.numpy(), controls[:, 0].numpy(), controls[:, 1].numpy())))
    batch = collate([item, item])
    frame, labels, state, _ = crop(batch, 16, config.hop)
    h, weights, style, condition = model.context(batch["tokens"], batch["owner"], batch["lexical"], batch["spelling"], batch["speakers"])
    target = model.regional.normalize(batch["reading"])
    outputs, x = model.phones(h, weights, style, target, batch["tokens"], batch["owner"])
    _, predicted = model.frames(x, batch["owner"], batch["durations"], frame, style)
    terms = prosody_losses(outputs, predicted, batch, labels, state)
    (model.regional.loss(condition, target) + sum(terms.values())).backward()
    for name in ("encoder", "duration", "prominence_gain", "melody", "regional", "style"):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in getattr(model, name).parameters()), name
    assert all(p.grad is None for p in model.decoder.parameters())
