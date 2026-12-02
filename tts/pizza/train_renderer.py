"""Train the waveform decoder from scratch on phonation labels, with the text side and prosody frozen.

    python -m pizza.train_renderer --base runs/text/inference.pt --labels features/eng_labels/train.jsonl \\
        --sample-script data/decoder_v12_validation.jsonl --output runs/renderer

The schedule is in recorded frames seen. Reconstruction alone (``pizza.train.reconstruction``) runs for the first
``--reconstruction-frames``; the adversarial terms (StyleTTS 2's critics) then fade in over ``--ramp-frames``. The
learning rate warms up and follows a cosine to a fifth of its peak; the shipped weights are the EMA. To resume,
repeat the invocation with the same output directory and inputs.
"""

import argparse
import json
import math
from pathlib import Path
import time

import torch
from torch import nn

from .augment import corrupt
from .data import BucketSampler, Dataset
from .losses import PhonationMel, StyleCritics, adversarial
from .speak import load_model
from .styletts import Decoder
from .train import atomic_save, batches, crop, export_model, publish, reconstruction, start_tracking, write_sample


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, required=True, help="pizza.train's inference.pt")
    parser.add_argument("--labels", type=Path, required=True, help="pizza.labels manifest (train.jsonl)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-script", type=Path, required=True, help="Script whose first row is synthesized at every save")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--crop", type=int, default=192)
    parser.add_argument("--frames", type=int, default=84_210_000, help="Recorded frames to train on")
    parser.add_argument("--reconstruction-frames", type=int, default=41_164_800, help="Frames before the critics join")
    parser.add_argument("--ramp-frames", type=int, default=10_291_200)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--warmup", type=int, default=1000, help="Steps")
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=180)
    parser.add_argument("--hf-run", help="Path in the anchpop/lexide-tts-runs repository to push every save to")
    args = parser.parse_args()
    device = torch.device(args.device)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(args.base).requires_grad_(False)
    config = model.config
    torch.manual_seed(args.seed)
    model.decoder = Decoder(config)
    model.to(device)
    train = Dataset(args.labels, config)
    train.preload()
    sampler = BucketSampler(train.lengths, train.token_counts, train.speakers, args.batch * config.max_frames, args.batch, args.seed, alpha=1.0)
    torch.manual_seed(47)
    critics = StyleCritics(config.sample_rate).to(device)
    fused = device.type == "cuda"
    optimizer = torch.optim.AdamW(model.decoder.parameters(), lr=args.learning_rate, betas=(0.8, 0.99), fused=fused)
    critic_optimizer = torch.optim.AdamW(critics.parameters(), lr=2e-4, betas=(0.8, 0.99), fused=fused)
    mel = PhonationMel(config.sample_rate).to(device)
    window = torch.hann_window(512, device=device)
    ema = {k: v.clone() for k, v in model.decoder.state_dict().items()}
    recipe = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in ("device", "hf_run", "save_every")},
              "base": str(args.base.resolve()), "dataset": train.fingerprint}
    step = consumed = 0
    last = out / "last.pt"
    if last.exists():
        state = torch.load(last, weights_only=True, map_location="cpu")
        if state["recipe"] != recipe:
            raise ValueError("resume recipe differs from the checkpoint's")
        step, consumed = state["step"], state["consumed"]
        model.decoder.load_state_dict(state["decoder"])
        ema = {k: v.to(device) for k, v in state["ema"].items()}
        critics.load_state_dict(state["critics"])
        optimizer.load_state_dict(state["optimizer"])
        critic_optimizer.load_state_dict(state["critic_optimizer"])
        sampler.load_state(state["sampler"])
        del state
    (out / "recipe.json").write_text(json.dumps(recipe, indent=2))
    tracker = start_tracking(out.name, recipe)
    model.eval()
    model.decoder.train()
    data = batches(train, sampler, device)
    start = time.monotonic()
    while consumed < args.frames:
        step += 1
        torch.manual_seed(args.seed + step)
        optimizer.param_groups[0]["lr"] = args.learning_rate * min(1, step / args.warmup) * (0.2 + 0.4 * (1 + math.cos(math.pi * consumed / args.frames)))
        batch = next(data)
        size = min(args.crop, batch["host"]["shortest"])
        gan = consumed >= args.reconstruction_frames
        ramp = min(1.0, max(0.0, (consumed - args.reconstruction_frames + args.batch * size) / args.ramp_frames))
        frame, labels, state, real = crop(batch, size, config.hop)
        consumed += frame.numel()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            with torch.no_grad():
                h, weights, style, _ = model.context(batch["tokens"], batch["owner"], batch["lexical"], batch["spelling"], batch["speakers"])
                _, x = model.phones(h, weights, style, model.regional.normalize(batch["reading"]), batch["tokens"], batch["owner"])
                text, predicted = model.frames(x, batch["owner"], batch["durations"], frame, style)
                clean = model.recorded(labels, state, predicted)
            loss, wave, slm, terms = reconstruction(model, text, corrupt(clean), clean[..., 0], state, style, real, mel, window)
            if gan:
                loss, adversarial_terms = adversarial(loss, wave, real, slm, critics, critic_optimizer, step, ramp)
                terms.update(adversarial_terms)
            else:
                loss.backward()
        grad = nn.utils.clip_grad_norm_(model.decoder.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            weight = max(0.001, 1 / (step + 1))
            for name, value in model.decoder.state_dict().items():
                ema[name].lerp_(value, weight) if value.dtype.is_floating_point else ema[name].copy_(value)
        save = step % args.save_every == 0 or consumed >= args.frames
        if step % 100 and not save:
            continue
        record = dict(step=step, frames=consumed, gan_ramp=ramp if gan else 0.0, loss=float(loss), grad_norm=float(grad),
                      seconds=time.monotonic() - start, **{k: float(v) for k, v in terms.items()})
        print(json.dumps(record), flush=True)
        with (out / "metrics.jsonl").open("a") as journal:
            journal.write(json.dumps(record) + "\n")
        if save:
            export_model(model, out / "inference.pt", step, train.annotation,
                         {**model.state_dict(), **{"decoder." + k: v for k, v in ema.items()}})
            audio = write_sample(out, step, args.sample_script)
            atomic_save(dict(step=step, consumed=consumed, recipe=recipe, decoder=model.decoder.state_dict(), ema=ema,
                             optimizer=optimizer.state_dict(), critic_optimizer=critic_optimizer.state_dict(),
                             critics=critics.state_dict(), sampler=sampler.state()), last)
            if args.hf_run:
                publish(out, args.hf_run, step)
        if tracker:
            if save:
                import wandb
                record["sample"] = wandb.Audio(audio, sample_rate=config.sample_rate)
            tracker.log(record, step=step)
    if tracker:
        tracker.finish()


if __name__ == "__main__":
    main()
