"""Fresh waveform renderer for the frozen, shared v33 codec encoder.

python -m pizza.v33_renderer --codec out/codec/inference.pt --data data/train.pt --output out/renderer
Resume by repeating the command. See also --device cpu --smoke (use a separate output directory).
"""

import argparse
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from .augment import corrupt
from .config import Config
from .data import BucketSampler
from .losses import PhonationMel, StyleCritics, adversarial, magnitude, speech_model
from .model import PHONE_TABLE
from .v33_data import digest
from .paradee import Paradee
from .styletts import Decoder
from .train import atomic_save, crop, reconstruction


class Renderer(nn.Module):
    """No private copy of the text encoder. Input hidden is [B, phones, 192]."""

    def __init__(self, speakers):
        super().__init__()
        c = self.config = Config(speakers=tuple(speakers), f0_min=25.0)
        self.bridge = nn.Sequential(nn.LayerNorm(c.channels), nn.Linear(c.channels, c.channels))
        # The shared encoder was trained for prosody and blurs some phones ("reborn" -> "reboin"): name the phone directly.
        self.phone = nn.Embedding(c.vocab_size, c.channels)
        nn.init.zeros_(self.phone.weight)
        self.frame_place = nn.Linear(2, c.channels)
        self.register_buffer("phone_tokens", PHONE_TABLE.clone(), persistent=False)
        self.style = nn.Parameter(torch.randn(len(speakers), c.style_dim) * 0.1)
        self.decoder = Decoder(c, Paradee(c))

    @staticmethod
    def frequency(log_f0):
        return (200 * log_f0.float().exp()).clamp(25, 1000)

    def frame_text(self, hidden, tokens, durations, frame):
        # Absolute position in the utterance, including when the crop splits a phone.
        end = durations.long().cumsum(1)
        index = torch.searchsorted(end, frame.contiguous(), right=True)
        length = durations.gather(1, index).float()
        pos = (frame - end.gather(1, index) + length + 0.5) / length
        place = torch.stack((2 * pos - 1, length.log1p() / 4), -1)
        place = place * self.phone_tokens[tokens].gather(1, index)[..., None]
        return (self.bridge(hidden) + self.phone(tokens)).gather(1, index[..., None].expand(-1, -1, hidden.size(-1))) + self.frame_place(place)

    def forward(self, hidden, tokens, durations, controls, speakers, seed=0):
        """Synthesize an unpadded batch. The excitation noise stream uses PyTorch's RNG."""
        frame = torch.arange(controls.size(1), device=tokens.device).expand(len(tokens), -1)
        text = self.frame_text(hidden, tokens, durations, frame)
        style = self.style[speakers]
        x = self.decoder.features(text, controls[..., :3], style)
        g = self.decoder.generator
        src = g.excitation(self.frequency(controls[..., 0]), controls[..., 1], x, controls[..., 3], seed=seed)
        return g.render(x, style, src)


def load_renderer(path, codec):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["codec_sha256"] != digest(Path(codec)):
        raise ValueError("Renderer trained on a different codec")
    model = Renderer(state["speakers"])
    model.load_state_dict(state["model"])
    return model.eval()


# All updates: reconstruction alone first, then adversarial. The adversarial ones take about 1.2 s each on an RTX 5070 Ti.
RECON, TOTAL = 12000, 20000


def schedule(step, recon):
    k = step - recon
    if k <= 0:
        warm = min(500, recon // 2)
        lr = 8e-4 * step / warm if step <= warm else 4e-4 * (1 + math.cos(math.pi * (step - warm) / (recon - warm + 1)))
        return lr, 0.0
    return 4e-4 * min(1.0, k / 250), min(1.0, k / 1000)


def batch(rows, device):
    def pad(key, fill=0):
        return pad_sequence([r[key] for r in rows], batch_first=True, padding_value=fill).to(device, non_blocking=True)

    return dict(
        tokens=pad("tokens").long(),
        lexical=pad("lexical").long(),
        owner=pad("owner", -1).long(),
        spelling=pad("spelling").long(),
        features=pad("features").float(),
        durations=pad("durations").long(),
        controls=pad("controls").float(),
        state=pad("state"),
        wave=pad("wave").float() / 32767,
        speakers=torch.tensor([r["speaker"] for r in rows], device=device),
        frame_lengths=torch.tensor([len(r["controls"]) for r in rows], device=device),
    )


def main():
    from .v33 import SCHEDULE, load_codec

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("codec", "data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-full", action="store_true", help="Run four smoke updates at production batch/crop size")
    args = parser.parse_args()
    if args.smoke_full and not args.smoke:
        parser.error("--smoke-full requires --smoke")
    device = torch.device(args.device)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    recon, total = (2, 4) if args.smoke else (RECON, TOTAL)
    size, window_size = (2, 64) if args.smoke and not args.smoke_full else (16, 192)
    manifest_path = args.data.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    parent = torch.load(args.codec, map_location="cpu", weights_only=True)
    if (
        parent["manifest_sha256"] != digest(manifest_path)
        or parent["tiny_sha256"] != manifest["tiny_sha256"]
        or (not args.smoke and (manifest["smoke"] or parent["step"] != SCHEDULE["codec"][0]))
    ):
        raise ValueError("Wrong corpus or incomplete parent codec")
    del parent
    codec = load_codec(args.codec)
    speakers = tuple(codec.speakers)
    encoder = codec.encoder.to(device).requires_grad_(False).eval()
    del codec
    torch.manual_seed(180)
    model = Renderer(speakers).to(device)
    c = model.config
    if manifest["splits"]["train"]["sha256"] != digest(args.data) or tuple(manifest["speakers"]) != speakers:
        raise ValueError("Training data or speaker order mismatch")
    rows = torch.load(args.data, map_location="cpu", weights_only=True)
    if len(rows) != manifest["splits"]["train"]["count"]:
        raise ValueError("Expected the full training manifest")
    for row in rows:
        ident = row["id"]
        wave = torch.load(args.data.parent / "wave" / (ident + ".pt"), weights_only=True, map_location="cpu")
        frames = len(row["controls"])
        if (
            wave.shape != (frames * c.hop,)
            or wave.dtype != torch.int16
            or len(row["state"]) != frames
            or int(row["durations"].sum()) != frames
        ):
            raise ValueError(f"Misaligned recording: {ident}")
        row["wave"] = wave
    if args.smoke_full:
        rows = [r for r in rows if window_size <= len(r["controls"]) <= 3000]
        if not rows:
            raise ValueError("Full-size smoke requires a clip of at least 192 frames")
    sampler = BucketSampler(
        [len(r["controls"]) for r in rows],
        [len(r["tokens"]) for r in rows],
        [r["speaker"] for r in rows],
        size * 3000,
        size,
        180,
        alpha=1.0,
    )
    torch.manual_seed(47)
    critics = StyleCritics(c.sample_rate).to(device)
    settings = dict(betas=(0.8, 0.99), weight_decay=0.01, fused=device.type == "cuda")
    optim = torch.optim.AdamW(model.parameters(), lr=0.0, **settings)
    disc = torch.optim.AdamW(critics.parameters(), lr=4e-4, **settings)
    mel = PhonationMel(c.sample_rate).to(device)
    window = torch.hann_window(512, device=device)
    recipe = dict(
        arm="v33+phone",
        codec_sha256=digest(args.codec),
        data_sha256=manifest["splits"]["train"]["sha256"],
        speakers=speakers,
        clips=len(rows),
        steps=total,
        recon=recon,
        crop=window_size,
        batch=size,
        short_loss=0.5,
    )
    training = out / "training.pt"
    previous = frames = 0
    ema = None
    if training.exists():
        state = torch.load(training, map_location="cpu", weights_only=True)
        if state["recipe"] != recipe:
            raise ValueError("Resume recipe mismatch")
        previous, frames = state["step"], state["frames"]
        model.load_state_dict(state["model"])
        critics.load_state_dict(state["critics"])
        optim.load_state_dict(state["optim"])
        disc.load_state_dict(state["disc"])
        sampler.load_state(state["sampler"])
        if state["ema"] is not None:
            ema = {k: v.to(device) for k, v in state["ema"].items()}
        del state
    (out / "recipe.json").write_text(json.dumps(recipe, indent=2))
    print(json.dumps(recipe), flush=True)
    # Load outside the seeded update stream; otherwise a resumed step might
    # consume extra RNG draws initializing the frozen perceptual network.
    speech_model(next(model.parameters()).device)
    start = time.monotonic()
    for step in range(previous + 1, total + 1):
        # Stable per-update streams across restarts. The sampler has its own saved generator.
        torch.manual_seed(180 + step)
        indices, _ = sampler.next()
        selected = [rows[i] for i in indices]
        b = batch(selected, device)
        length = min(window_size, min(len(r["controls"]) for r in selected))
        if args.smoke_full and (len(selected), length) != (16, 192):
            raise RuntimeError("Wrong smoke batch or crop size")
        frame, clean, state, real = crop(b, length, c.hop)
        lr, ramp = schedule(step, recon)
        optim.param_groups[0]["lr"] = lr
        optim.zero_grad(set_to_none=True)
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            with torch.no_grad():
                h = encoder(b["tokens"], b["lexical"], b["owner"], b["spelling"], b["features"])
            text = model.frame_text(h, b["tokens"], b["durations"], frame)
            style = model.style[b["speakers"]]
            loss, wave, slm, terms = reconstruction(
                model, text, corrupt(clean), clean[..., 0], state, style, real, mel, window
            )
            with torch.autocast(device.type, enabled=False):
                spectra = [magnitude(x, 128, 32, model.decoder.generator.burst.win) for x in (wave, real)]
                short = (spectra[0].add(0.001).log() - spectra[1].add(0.001).log()).abs().mean()
                terms["short"] = short
                loss = loss + 0.5 * short
            if ramp:
                loss, metrics = adversarial(
                    loss, wave, real, slm, critics, disc, 10 if args.smoke and step == total else step, ramp
                )
                terms.update(metrics)
            else:
                loss.backward()
        grad = nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optim.step()
        frames += frame.numel()
        k = step - recon
        if k == 0:
            ema = {n: v.clone() for n, v in model.state_dict().items()}
        elif k > 0:
            for n, v in model.state_dict().items():
                ema[n].lerp_(v, max(0.001, 1 / (k + 1)))
        if step % 100 == 0 or step in (1, recon + 1) or args.smoke:
            record = dict(
                step=step,
                lr=lr,
                ramp=ramp,
                frames=frames,
                seconds=time.monotonic() - start,
                loss=float(loss.detach()),
                grad=float(grad),
                **{n: float(v.detach()) for n, v in terms.items()},
            )
            line = json.dumps(record, allow_nan=False)
            with (out / "metrics.jsonl").open("a") as stream:
                print(line, file=stream)
            print(line, flush=True)
        if step % 2000 == 0 or step == total or (args.smoke and step == recon):
            if ema is not None:
                export = dict(model=ema, speakers=speakers, codec_sha256=recipe["codec_sha256"], step=step)
                atomic_save(export, out / "inference.pt")
                atomic_save(export, out / f"step-{step}.pt")
            atomic_save(
                dict(
                    step=step,
                    frames=frames,
                    recipe=recipe,
                    model=model.state_dict(),
                    ema=ema,
                    optim=optim.state_dict(),
                    disc=disc.state_dict(),
                    critics=critics.state_dict(),
                    sampler=sampler.state(),
                ),
                training,
            )


if __name__ == "__main__":
    main()
