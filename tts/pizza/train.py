"""Train the text side and the prosody predictor on phonation labels, from a pretrained text encoder.

    python -m pizza.train --train features/eng_labels/train.jsonl --encoder runs/encoder/encoder.pt \\
        --sample-script data/decoder_v12_validation.jsonl --output runs/text

The first ``--text-steps`` train the reading flow, durations and pause presence, and the frame melody (pitch with
its spread, slope and step-size distribution, voicing, energy, jitter) on recorded readings. Then a decoder joins
for ``--joint-steps`` and its reconstruction loss (``reconstruction``) shapes the text encoder's states too, which
is what the decoder reads. That decoder is a scaffold: ``pizza.train_renderer`` trains the one that ships from
scratch on the frozen result.
"""

import argparse
import json
import math
import os
from pathlib import Path
import time

import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F

from .augment import corrupt
from .config import CHECKPOINT_FORMAT, Config
from .data import BucketSampler, Dataset, collate, pin, to_device
from .losses import PhonationMel, grid_consistency, slm_feature_loss
from .model import UNKNOWN, Pizza
from .paradee_losses import buzz_losses
from .text import frontend_fingerprint, frontend_identity


def masked_std(value, mask):
    """Standard deviation per row over the masked positions, [B]."""
    count = mask.sum(1).clamp_min(1)
    mean = (value * mask).sum(1) / count
    return (((value - mean[:, None]).square() * mask).sum(1) / count + 1e-8).sqrt()


def smoothed_spread(pitch, voiced):
    # Seven frames span 75 ms. Renormalize at voicing gaps and utterance edges.
    def smooth(x):
        return F.avg_pool1d(x[:, None], 7, stride=1, padding=3)[:, 0]
    contour = smooth(pitch * voiced) / smooth(voiced).clamp_min(1 / 7)
    return masked_std(contour, voiced)


def delta_percentiles(pitch, pairs):
    # Masked deltas sort after every real one; an empty set gives five zeros.
    delta = pitch.diff().abs().flatten()
    ordered = F.pad(delta.masked_fill(~pairs.flatten(), float("inf")), (0, 1), value=float("inf")).sort().values
    count = pairs.sum()
    last = (count - 1).clamp_min(0)
    rank = torch.stack([last * q for q in (.25, .50, .90, .99, .999)])
    low = torch.where(count > 0, ordered[rank.floor().long()], 0)
    high = torch.where(count > 0, ordered[rank.ceil().long()], 0)
    return torch.lerp(low, high, rank.frac())


def pitch_shape(predicted, target, voiced):
    """How a predicted log-pitch contour [B, F] moves, against the recording's over voiced frames: its smoothed
    spread, the distribution of frame-to-frame steps, its one- and four-frame slopes, and how much movement over one,
    two and four frames exceeds each of four thresholds (keeps short inflections whose exact frame varies)."""
    mask = voiced.float()
    enough = mask.sum(1) >= 10
    spread = (smoothed_spread(predicted, mask) - smoothed_spread(target, mask)).abs()
    loss = (spread * enough).sum() / enough.sum().clamp_min(1)
    adjacent = voiced[:, 1:] & voiced[:, :-1]
    loss += (delta_percentiles(predicted, adjacent) - delta_percentiles(target, adjacent)).abs().mean()
    for lag in (1, 2, 4):
        valid = voiced.unfold(1, lag + 1, 1).all(-1)
        count = valid.sum().clamp_min(1)
        dp = predicted[:, lag:] - predicted[:, :-lag]
        dt = target[:, lag:] - target[:, :-lag]
        if lag in (1, 4):
            loss += 1.4 * ((dp - dt).abs() * valid).sum() / count

        def excess(delta):
            return torch.stack([(F.relu(delta.abs() - q) * valid).sum() / count for q in (0., .0173, .035, .07)])
        loss += .35 * (excess(dp) - excess(dt)).abs().mean()
    return loss


def prosody_losses(outputs, predicted, batch, labels, state):
    """Duration and pause presence per token; pitch (voiced frames), voicing, energy and jitter per frame, the
    first two and jitter only where the pitch is known."""
    durations, tokens, owner = batch["durations"], batch["tokens"], batch["owner"]
    present = durations > 0
    boundaries = (owner < 0) & (tokens != 0)
    duration = (F.smooth_l1_loss(outputs[..., 0][present], durations[present].float().log1p())
                + 0.3 * F.binary_cross_entropy_with_logits(outputs[..., 1][boundaries], present[boundaries].float()))
    known = state != UNKNOWN
    jitter = (torch.log1p(100 * predicted[..., 3].float()) - torch.log1p(100 * labels[..., 3])).abs()
    control = ((predicted[..., 0] - labels[..., 0]).abs() * labels[..., 1] * known).mean() \
        + ((predicted[..., 1] - labels[..., 1]).abs() * known).mean() + F.l1_loss(predicted[..., 2], labels[..., 2]) \
        + (jitter * known * (0.15 + labels[..., 1])).mean()
    shape = pitch_shape(predicted[..., 0].float(), labels[..., 0], known & (labels[..., 1] > 0.5))
    return dict(duration=duration, control=control, pitch_shape=shape)


def crop(batch, size, hop):
    """Random windows of ``size`` frames, a quarter of them at the utterance's end and 15% at its start ->
    frames [B, size], label controls, states and the recording."""
    lengths = batch["frame_lengths"]
    anchor, offset = torch.rand(2, len(lengths), device=lengths.device)
    offset = torch.where(anchor < 0.25, 1.0, torch.where(anchor < 0.40, 0.0, offset))
    start = ((lengths - size + 1) * offset).long().minimum(lengths - size)[:, None]
    frame = start + torch.arange(size, device=lengths.device)
    labels = batch["controls"].gather(1, frame[..., None].expand(-1, -1, 4))
    real = batch["wave"].gather(1, start * hop + torch.arange(size * hop, device=lengths.device))
    return frame, labels, batch["state"].gather(1, frame), real


def reconstruction(model, text, controls, clean_pitch, state, style, real, mel, window):
    """The decoder's loss on corrupted label controls: phonation-weighted mel, speech-model features, grid
    consistency, voiced harmonic balance and envelope modulation (on the clean pitch), and frame level."""
    c = model.config
    g = model.decoder.generator
    features = model.decoder.features(text, controls[..., :3], style)
    source = g.excitation(model.frequency(controls[..., 0]), controls[..., 1], features, controls[..., 3],
                          seed=torch.randint(32768, (len(controls), 1), device=controls.device))
    wave = g.render(features, style, source)
    perceptual, slm = slm_feature_loss(wave, real, c.sample_rate)
    convergence = mel(wave, real, state)
    harmonic, modulation = buzz_losses(wave, real, model.frequency(clean_pitch), (state == 1) | (state == 2), c.hop, c.sample_rate)
    with torch.autocast(wave.device.type, enabled=False):
        def power(x):
            return x.float().reshape(len(x), -1, c.hop).square().mean(-1).add(1e-7).log()
        level = (power(wave) - power(real)).abs().mean()
    shift = grid_consistency(c.sample_rate, window, g, wave, features, style, source, controls[..., 1])
    terms = dict(mel=convergence, slm=perceptual, shift=shift, harmonic=harmonic, modulation=modulation, level=level)
    return 5 * convergence + perceptual + shift + 0.25 * harmonic + modulation + 0.1 * level, wave, slm, terms


def atomic_save(value, path):
    path = Path(path)
    partial = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, partial)
    os.replace(partial, path)


def export_model(model, path, step, annotation, weights=None):
    """``weights``: a state dict to ship instead of the model's own (the EMA)."""
    atomic_save({"format_version": CHECKPOINT_FORMAT, "config": model.config.to_dict(), "step": step,
                 "frontend": {**frontend_identity(), "fingerprint": frontend_fingerprint()}, "annotation": annotation,
                 "model": {k: v.detach().cpu() for k, v in (weights or model.state_dict()).items()}}, path)


def start_tracking(name, config):
    """A Weights & Biases run named after the output directory, when WANDB_API_KEY is set."""
    if not os.environ.get("WANDB_API_KEY"):
        return None
    import wandb
    return wandb.init(project="lexide-tts", name=name, id=name, resume="allow", config=config)


def publish(output, run, step):
    """Push the run directory's checkpoints, samples and metrics to the runs repository on Hugging Face."""
    from huggingface_hub import HfApi
    HfApi().upload_folder(repo_id="anchpop/lexide-tts-runs", folder_path=output, path_in_repo=run, commit_message=f"step {step}",
                          allow_patterns=["*.pt", "sample-*.wav", "recipe.json", "metrics.jsonl"])


def write_sample(output, step, script):
    from .speak import load_model, speak
    shipped = load_model(output / "inference.pt", "cpu")
    audio, _ = speak(shipped, json.loads(script.read_text().splitlines()[0])["grams"], take=0)
    sf.write(output / f"sample-{step:05}.wav", audio, shipped.config.sample_rate)
    return audio


def batches(dataset, sampler, device):
    while True:
        items, shape = sampler.next()
        batch = collate([dataset[i] for i in items], shape)
        yield to_device(pin(batch) if device.type == "cuda" else batch, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, required=True, help="pizza.labels manifest (train.jsonl)")
    parser.add_argument("--encoder", type=Path, required=True, help="pizza.encoder train's encoder.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-script", type=Path, required=True, help="Script whose first row is synthesized at every save")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--text-steps", type=int, default=27000)
    parser.add_argument("--joint-steps", type=int, default=35000)
    parser.add_argument("--batch", type=int, default=12, help="Utterances per joint step; text steps take twice as many")
    parser.add_argument("--crop", type=int, default=120, help="Frames per utterance window")
    parser.add_argument("--save-every", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=180)
    parser.add_argument("--hf-run", help="Path in the anchpop/lexide-tts-runs repository to push every save to")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    config = Config(speakers=tuple(sorted({json.loads(line)["speaker"] for line in args.train.open(encoding="utf-8")})))
    train = Dataset(args.train, config)
    train.preload()
    model = Pizza(config).to(device)
    pretrained = torch.load(args.encoder, map_location="cpu", weights_only=True)
    if pretrained["frontend"] != frontend_fingerprint():
        raise ValueError(f"{args.encoder} was pretrained on another front end's tokens")
    model.encoder.load_state_dict(pretrained["encoder"])
    readings = torch.stack([train[i]["reading"] for i in range(len(train))])
    model.regional.mean.copy_(readings.mean(0))
    model.regional.scale.copy_(readings.std(0, correction=0).clamp_min(0.025))
    rates = (2.5e-5, 2.5e-4, 3.5e-4)
    others = [p for n, p in model.named_parameters() if not n.startswith(("encoder.", "decoder."))]
    optimizer = torch.optim.AdamW([dict(params=model.encoder.parameters()), dict(params=others), dict(params=model.decoder.parameters())],
                                  lr=rates[0], betas=(0.8, 0.99), fused=device.type == "cuda")
    mel = PhonationMel(config.sample_rate).to(device)
    window = torch.hann_window(512, device=device)
    args.output.mkdir(parents=True, exist_ok=True)
    recipe = {**vars(args), "dataset": train.fingerprint, "encoder_step": pretrained["step"]}
    (args.output / "recipe.json").write_text(json.dumps(recipe, indent=2, default=str))
    tracker = start_tracking(args.output.name, recipe)
    start = time.monotonic()
    data = None
    for step in range(1, args.text_steps + args.joint_steps + 1):
        joint = step > args.text_steps
        if step == 1 or step == args.text_steps + 1:
            size = args.batch if joint else 2 * args.batch
            data = batches(train, BucketSampler(train.lengths, train.token_counts, train.speakers, size * config.max_frames, size,
                                                args.seed + step, alpha=1.0), device)
        progress = max(0, step - args.text_steps) / args.joint_steps
        gain = min(1, step / 75) * (0.2 + 0.8 * (1 + math.cos(math.pi * progress)) / 2)
        for group, rate in zip(optimizer.param_groups, rates):
            group["lr"] = rate * gain
        batch = next(data)
        frame, labels, state, real = crop(batch, min(args.crop, batch["host"]["shortest"]), config.hop)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            h, weights, style, condition = model.context(batch["tokens"], batch["owner"], batch["lexical"], batch["spelling"], batch["speakers"])
            reading = model.regional.normalize(batch["reading"])
            outputs, x = model.phones(h, weights, style, reading, batch["tokens"], batch["owner"])
            text, predicted = model.frames(x, batch["owner"], batch["durations"], frame, style)
            terms = dict(flow=model.regional.loss(condition, reading), **prosody_losses(outputs, predicted, batch, labels, state))
            loss = terms["flow"] + 4 * (terms["duration"] + terms["control"] + terms["pitch_shape"])
            if joint:
                clean = model.recorded(labels, state, predicted.detach())
                acoustic, _, _, acoustic_terms = reconstruction(model, text, corrupt(clean), clean[..., 0], state, style, real, mel, window)
                loss = loss + acoustic
                terms.update(acoustic_terms)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()
        save = step % args.save_every == 0 or step == args.text_steps + args.joint_steps
        if step % 100 and not save:
            continue
        record = dict(step=step, loss=loss.item(), seconds=time.monotonic() - start, **{k: v.item() for k, v in terms.items()})
        print(json.dumps(record), flush=True)
        with (args.output / "metrics.jsonl").open("a") as journal:
            journal.write(json.dumps(record) + "\n")
        if save:
            export_model(model, args.output / "inference.pt", step, train.annotation)
            if joint:
                write_sample(args.output, step, args.sample_script)
            if args.hf_run:
                publish(args.output, args.hf_run, step)
        if tracker:
            tracker.log(record, step=step)
    if tracker:
        tracker.finish()


if __name__ == "__main__":
    main()
