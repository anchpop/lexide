"""Check chunked excitation and fixed-lookahead waveform prefixes with the same noise."""

import argparse

import torch
from pizza.speak import load_model


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    model = load_model(parser.parse_args().checkpoint)
    g = model.decoder.generator
    frames = 94
    torch.manual_seed(41)
    x = torch.randn(1, model.config.generator_channels, frames)
    white = torch.randn(1, 1, frames * g.hop)
    hz = torch.linspace(280, 31, frames)[None]
    jitter = torch.linspace(0, 0.31, frames)[None]
    voice = torch.ones_like(hz)
    reference, _ = g.excitation_chunk(hz, voice, x, jitter, white=white)
    pieces, state = [], None
    for lo in range(0, frames, 7):
        hi = min(lo + 7, frames)
        a, b = max(0, lo - 2), min(frames, hi + 2)
        chunk, state = g.excitation_chunk(
            hz[:, a:b],
            voice[:, a:b],
            x[..., a:b],
            jitter[:, a:b],
            white=white[..., a * g.hop : b * g.hop],
            state=state,
            lo=lo - a,
            hi=hi - a,
        )
        pieces.append(chunk)
    error = (torch.cat(pieces, 1) - reference).abs().max().item()
    print(f"Maximum sample difference {error:.8g}")
    assert error < 2e-5

    text = torch.randn(1, frames, model.config.channels)
    control = torch.stack(((hz / model.config.pitch_reference_hz).log(), voice, torch.zeros_like(hz)), -1)
    style = model.style[:1]

    def render(end):
        features = model.decoder.features(text[:, :end], control[:, :end], style)
        source = g.excitation(hz[:, :end], voice[:, :end], features, jitter[:, :end], white=white[..., : end * g.hop])
        return g.render(features, style, source)

    full = render(frames)
    for prefix in (9, 23, 47):
        stop = prefix * g.hop
        expected = full[:, :stop]
        difference = render(prefix + 42)[:, :stop] - expected
        relative = (difference.norm() / expected.norm()).item()
        print(f"{prefix} frames with 42 frames of lookahead, relative L2 {relative:.8g}")
        assert relative < 1e-4


if __name__ == "__main__":
    main()
