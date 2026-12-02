"""The oscillator: independent cycle jitter, chunked streaming, and the decoder's streaming render."""

import torch

from pizza.config import Config
from pizza.model import Pizza
from pizza.source import cycle_phase
from pizza.wavehax import Wavehax


def test_cycles_without_jitter_are_regular():
    hz = torch.full((1, 2400), 150.0)
    phase, speed, _ = cycle_phase(hz, torch.zeros_like(hz), 24000)
    assert (speed == 1).all()
    starts = 1 + ((phase[0, 1:] >= 0) & (phase[0, :-1] < 0)).sum()     # a cycle starts on the first sample
    assert starts == 15     # 0.1 s at 150 Hz
    irregular, _, _ = cycle_phase(hz, torch.full_like(hz, 0.2), 24000, seed=3)
    assert not torch.equal(phase, irregular)


def test_chunked_cycles_and_excitation_continue_the_whole():
    torch.manual_seed(42)
    generator = Wavehax(Config(generator_channels=8))
    frames = 94
    hz = torch.linspace(280, 31, frames)[None]
    jitter = torch.linspace(0, 0.31, frames)[None]
    voice = torch.ones_like(hz)
    x = torch.randn(1, 8, frames)
    white = torch.randn(1, 1, frames * generator.hop)
    with torch.no_grad():
        whole, _ = generator.excitation_chunk(hz, voice, x, jitter, seed=5, white=white)
        pieces, state = [], None
        for lo in range(0, frames, 7):
            hi = min(lo + 7, frames)
            a, b = max(0, lo - 2), min(frames, hi + 2)
            piece, state = generator.excitation_chunk(hz[:, a:b], voice[:, a:b], x[..., a:b], jitter[:, a:b], seed=5,
                                                      white=white[..., a * generator.hop:b * generator.hop], state=state, lo=lo - a, hi=hi - a)
            pieces.append(piece)
    assert (torch.cat(pieces, 1) - whole).abs().max() < 2e-5


def test_streamed_audio_matches_the_whole_render():
    """``Pizza.chunks`` against one render of the same controls with the same noise stream."""
    torch.manual_seed(0)
    model = Pizza(Config(speakers=("a", "b"))).eval()
    frames = 150
    text = torch.randn(1, frames, model.config.channels)
    controls = torch.stack((torch.linspace(-0.3, 0.4, frames), (torch.arange(frames) % 50 < 35).float(),
                            torch.randn(frames).clamp(-2, 2), torch.full((frames,), 0.05)), -1)[None]
    style = model.style(torch.tensor([1]))
    with torch.no_grad():
        streamed = torch.cat(list(model.chunks(text, controls, style, seed=9)), 1)
        noise = torch.Generator().manual_seed(9)
        blocks = -(-frames // 64)
        white = torch.cat([torch.randn(1, 1, 64 * 256, generator=noise) for _ in range(blocks)], 2)[..., :frames * 256]
        whole = model.render(text, controls, style, seed=9, white=white)[0]
    assert streamed.shape == whole.shape
    assert ((streamed - whole).norm() / whole.norm()) < 1e-4
