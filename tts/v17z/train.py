"""v17z renderer fine-tune: from the v17y step-6000 checkpoint, on v17z labels, with control corruption, the v17y source and Paradee losses. Run from tts/ as `python -m v17z.train`."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import math
import json
from pathlib import Path
import time

import soundfile as sf
import torch
from torch import nn

from voca.data import AnnotatedDataset, BucketSampler, collate, pin, to_device
from voca.losses import MelConvergenceLoss, StyleCritics, slm_feature_loss
from voca.speak import load_model, speak
from voca.styletts import Decoder, frames_of
from voca.train import StyleTrainingSystem, adamw, atomic_save, export_model, grid_consistency, load_optimizer, start_tracking, update_ema

from v17z.augment import corrupt
from v17x.objective import LabelledDataset, PhonationMel
from voca.paradee_losses import buzz_losses


def phase_rate(step, length):
    warmup = min(500, max(1, length // 2))
    if step <= warmup:
        return 2e-4 * step / warmup
    return 1e-4 * (1 + math.cos(math.pi * (step - warmup) / (length - warmup + 1)))


def training_crop(model, batch, crop):
    c = model.config
    with torch.no_grad():
        tokens, durations = batch["tokens"], batch["durations"]
        hidden, mask = model.encode(tokens, batch["lexical"], batch["token_lengths"], batch["speakers"])
        owner, _, lengths = model.align(durations, mask, frames=batch["prosody"].shape[1])
        size = min(crop, batch["host"]["shortest"])
        anchor, offset = torch.rand(2, len(tokens), device=tokens.device)
        offset = torch.where(anchor < .25, 1., torch.where(anchor < .40, 0., offset))
        start = ((lengths - size + 1) * offset).long().minimum(lengths - size)[:, None]
        frame = start + torch.arange(size, device=tokens.device)
        text = model.decoder_text(hidden, tokens, durations, owner.gather(1, frame), frame)
        cond = frames_of(batch["prosody"], frame)
        style = model.style[batch["speakers"]]
        real = batch["wave"].gather(1, start * c.hop + torch.arange(size * c.hop, device=tokens.device))
    return text, corrupt(cond), style, batch["pitch_trusted"].gather(1, frame), real, cond[...,0].contiguous()


def objective(model, inputs, mel, window):
    text, cond, style, state, real, clean_pitch = inputs
    c = model.config
    g = model.decoder.generator
    features = model.decoder.features(text, cond[...,:3], style)
    source = g.excitation(model.frequency(cond[..., 0]), cond[..., 1], features, jitter=cond[...,3], seed=torch.randint(32768,(len(cond),1),device=cond.device))
    wave = g.render(features, style, source)
    perceptual, states = slm_feature_loss(wave, real, c.sample_rate)
    convergence = mel(wave, real, state)
    trusted = (state == 1) | (state == 2)
    harmonic, modulation = buzz_losses(wave, real, model.frequency(clean_pitch), trusted, c.hop, c.sample_rate)
    with torch.autocast(wave.device.type, enabled=False):
        power = lambda x: x.float().reshape(len(x), -1, c.hop).square().mean(-1).add(1e-7).log()
        level = (power(wave)-power(real)).abs().mean()
    shift = grid_consistency(c.sample_rate, window, g, wave, features, style, source, cond[..., 1])
    return (5 * convergence + perceptual + shift + .25 * harmonic + modulation + .1 * level, dict(wave=wave, real=real, slm=states),
            dict(mel_convergence=convergence, slm=perceptual, shift=shift, harmonic=harmonic, modulation=modulation, level=level))


class CroppedSteps:
    """Replay the common full-size crop. Rare shapes run eagerly to bound graph memory.

    The text side still sees the exact unpadded-beyond-batch inputs. Capturing only
    after cropping lets different utterance lengths share the same update graph.
    Keep one graph. Release before evaluation so its cuFFT plans stay valid.
    """
    def __init__(self, update, model, critics, batch, crop):
        self.update = update
        self.model = model
        self.critics = critics
        self.shape = (batch, crop)
        self.captured = None
        self.gan_phase = False
        self.eager_only = False
        self.stream = torch.cuda.Stream(device=next(model.parameters()).device)
        self.plans = torch.backends.cuda.cufft_plan_cache[self.stream.device.index]

    def release(self):
        torch.cuda.synchronize(self.stream.device)
        self.model.zero_grad(set_to_none=True)
        self.critics.zero_grad(set_to_none=True)
        self.captured = None
        self.plans.clear()

    def __call__(self, inputs, step, gan, ramp):
        if self.gan_phase != gan or self.plans.size >= self.plans.max_size:
            self.release()
            self.gan_phase = gan
        head_update = gan and step % StyleTrainingSystem.SLM_EVERY == 0
        if self.eager_only or head_update or inputs[1].shape[:2] != self.shape:
            return self.update(inputs, step, gan, ramp)
        if self.captured is not None:
            graph, static, outputs = self.captured
            for dst, src in zip(static, inputs):
                dst.copy_(src)
            graph.replay()
            return outputs
        # The eager update initializes all optimizer moments and library kernels.
        # Capture records the next update without executing it or advancing weights.
        current = torch.cuda.current_stream(self.stream.device)
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            static = tuple(x.clone() for x in inputs)
            for x in inputs:
                x.record_stream(self.stream)
            metrics = self.update(static, step, gan, ramp)
            # Outlier crops and speech-head updates still need the eager allocator.
            # Keep room for a second workspace before allocating the graph pool.
            device = self.stream.device
            if torch.cuda.mem_get_info(device)[0] < torch.cuda.max_memory_allocated(device):
                self.eager_only = True
                print("Insufficient free memory for both eager and graph workspaces; continuing eagerly", flush=True)
                current.wait_stream(self.stream)
                return metrics
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.stream, capture_error_mode="thread_local"):
                outputs = self.update(static, step, gan, ramp)
        current.wait_stream(self.stream)
        self.captured = graph, static, outputs
        return metrics


def training_batches(train, sampler, count, device, fixed_buckets=False):
    def draw():
        items, shape = sampler.next()
        batch = collate([train[i] for i in items], shape if fixed_buckets else None)
        for key in ("mel", "word_prosody", "frame_lengths"):
            del batch[key]
        return sampler.state(), pin(batch) if device.type == "cuda" else batch

    if count:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(draw)
            for index in range(count):
                result = pending.result()
                if index + 1 < count:
                    pending = pool.submit(draw)
                yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    for name in ("base", "train", "output", "parent", "labels"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--crop", type=int, default=192)
    parser.add_argument("--gan-start", type=int, default=8001)
    parser.add_argument("--gan-ramp", type=int, default=3000)
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--hf-run")
    parser.add_argument("--cuda-graphs", action="store_true")
    parser.add_argument("--lambda-migration", action="store_true",
                        help="Continue the step-4000 local warmup with cloud batch, crop and schedule")
    args = parser.parse_args()
    if args.cuda_graphs and torch.device(args.device).type != "cuda":
        parser.error("--cuda-graphs requires a CUDA device")
    deadline = time.monotonic()+1500
    while not (args.labels/"praat-ac-cc.complete").exists():
        if time.monotonic() >= deadline:
            raise RuntimeError("revised phonation sidecars missing")
        time.sleep(5)
    torch.manual_seed(17)
    device = torch.device(args.device)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(args.base).requires_grad_(False)
    config = model.config
    if config.style_generator in ("wavehax_nonorm", "wavehax_pack4_fixed"):
        model.decoder.requires_grad_(True)
    else:
        config = model.config = replace(model.config, style_generator="wavehax", generator_fft=512, generator_hop=256, generator_rates=())
        model.decoder = Decoder(config)
    from v17y.ending import Endings
    manifest_config = replace(config, f0_min=50.)
    config = model.config = replace(config, irregular_source=True, f0_min=25.)
    model.endings = Endings(len(config.speakers))
    model.endings.load_state_dict(torch.load(args.labels/"endings.pt",weights_only=True))
    model.to(device)
    model.training = True  # skip redundant manifest checks in encode/align; frozen submodules stay in eval mode
    model.decoder.train()
    digest = hashlib.sha256(args.base.read_bytes()).hexdigest()
    train = LabelledDataset(args.train, manifest_config, args.labels)
    sampler = BucketSampler(train.lengths, train.token_counts, train.speakers, 18000, args.batch, 29, alpha=1.)
    # Critics and data start at the same seed for all three arms.
    torch.manual_seed(47)
    critics = StyleCritics(config.sample_rate).to(device)
    optim = adamw([dict(params=model.decoder.parameters())], device, lr=2e-4, betas=(.8, .99), weight_decay=.01)
    disc = adamw([dict(params=critics.parameters())], device, lr=2e-4, betas=(.8, .99), weight_decay=0.)
    mel = PhonationMel(config.sample_rate).to(device)
    window = torch.hann_window(512, device=device)
    recipe = dict(arm=config.style_generator, base_sha256=digest,
                  config=config.to_dict(), steps=args.steps, crop=args.crop, batch=args.batch,
                  gan_start=args.gan_start, gan_ramp=args.gan_ramp, dataset=train.fingerprint,
                  critic_share=.5, feature_matching=2.,
                  weights=dict(gan=1., slm_gan=1., mel_convergence=5., slm=1., shift=1.))
    # Only decoder weights need an EMA because the text side is frozen.
    ema = {k: v.clone() for k, v in model.decoder.state_dict().items()}
    step = 0
    last = out / "last.pt"
    audio_seconds = 0.
    recipe.update(parent_step=6000, parent_sha256=hashlib.sha256(args.parent.read_bytes()).hexdigest(),
                  control_corruption=dict(crop_probability=.35,span_frames=[2,7],kinds=["flip","nudge","octave","hold","unknown"]), harmonic=.25, modulation=1., level=.1, fine_uncertain=.15, peak_lr=5e-5)
    if not last.exists():
        ck = torch.load(args.parent, map_location="cpu", weights_only=True)
        assert ck["step"] == 6000 and ck["recipe"]["arm"] == "wavehax_pack4_fixed"
        model.decoder.load_state_dict(ck["decoder"])
        ema = {k: v.to(device) for k,v in ck["ema"].items()}
        critics.load_state_dict(ck["critics"])
        load_optimizer(disc, ck["disc"])
        load_optimizer(optim, ck["optim"])
        del ck
    if last.exists():
        ck = torch.load(last, weights_only=True, map_location="cpu")
        migration = (args.lambda_migration and ck["step"] == 4000 and not ck["disc"]["state"]
                     and ck["recipe"] == dict(recipe, batch=6, crop=160, steps=28000,
                                              gan_start=11201, gan_ramp=2800))
        if ck["recipe"] != recipe and not migration:
            raise ValueError("resume recipe differs from checkpoint")
        step = ck["step"]
        audio_seconds = ck["audio_seconds"]
        model.decoder.load_state_dict(ck["decoder"])
        ema = {k: v.to(device) for k, v in ck["ema"].items()}
        critics.load_state_dict(ck["critics"])
        load_optimizer(disc, ck["disc"])
        load_optimizer(optim, ck["optim"])
        sampler.load_state(ck["sampler"])
        del ck
    # Discard metrics from updates after the last completed checkpoint on replay.
    journal = out / "metrics.jsonl"
    if journal.exists():
        committed = [line for line in journal.read_text().splitlines(keepends=True)
                     if line.endswith("\n") and json.loads(line)["step"] <= step]
        temporary = journal.with_suffix(".tmp")
        temporary.write_text("".join(committed))
        temporary.replace(journal)
    (out / "recipe.json").write_text(json.dumps(recipe, indent=2))
    (out / "config.json").write_text(json.dumps(config.to_dict(), indent=2))
    name = "eng-decoder-v16-wavehax-lambda" if args.lambda_migration else "eng-decoder-v16-wavehax"
    if config.style_generator in ("wavehax_nonorm", "wavehax_pack4_fixed"):
        name = f"eng-decoder-v17m-{out.name}-r2"
    tracker = None if args.benchmark else start_tracking("eng-decoder-v17z-robust", recipe)
    line = json.loads(Path("data/decoder_v12_validation.jsonl").read_text().splitlines()[0])
    start = time.monotonic()
    resumed = step
    def update(inputs, step, gan, ramp):
        optim.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, aux, metrics = objective(model, inputs, mel, window)
            if gan:
                loss, terms = StyleTrainingSystem.adversarial(loss, aux, None, critics, disc, step, recipe, ramp)
                metrics.update(terms)
            else:
                loss.backward()
        grad = nn.utils.clip_grad_norm_(model.decoder.parameters(), 5.)
        torch._assert_async(grad.isfinite(), "non-finite decoder gradient")
        optim.step()
        return {k: v.detach() for k, v in dict(metrics, grad_norm=grad, loss=loss).items()}

    graph = CroppedSteps(update, model, critics, args.batch, args.crop) if args.cuda_graphs else None
    ramp_tensor = torch.empty((), device=device)
    batches = training_batches(train, sampler, args.steps - resumed, device, args.lambda_migration)
    for step, (sampler_state, host_batch) in enumerate(batches, resumed + 1):
        torch.manual_seed(53 + step)
        batch = to_device(host_batch, device)
        rate = .25 * phase_rate(step, args.steps)
        for opt in (disc, optim):
            if device.type == "cuda":
                opt.param_groups[0]["lr"].fill_(rate)
            else:
                opt.param_groups[0]["lr"] = rate
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            inputs = training_crop(model, batch, args.crop)
        gan = step >= args.gan_start
        ramp_tensor.fill_(min(1., max(0., (step - args.gan_start + 1) / args.gan_ramp)))
        metrics = (graph or update)(inputs, step, gan, ramp_tensor)
        update_ema(ema, model.decoder, min(.999, step / (step + 10.)))
        audio_seconds += inputs[4].numel() / config.sample_rate  # real waveform samples
        checkpoint = step % args.save_every == 0 or step == args.steps
        if args.benchmark:
            torch.cuda.synchronize()
            print(json.dumps(dict(step=step, seconds=time.monotonic()-start, gan=gan, loss=float(metrics["loss"]), peak_gib=torch.cuda.max_memory_allocated()/2**30)), flush=True)
            if step == args.steps:
                return
            continue
        if step % 50 and not checkpoint:
            continue
        record = {k: float(v.detach()) if torch.is_tensor(v) else v for k, v in metrics.items()}
        record.update(step=step, lr=rate, crop_hours=audio_seconds / 3600, seconds_per_step=(time.monotonic() - start) / (step - resumed))
        if device.type == "cuda":
            record["peak_allocated_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
        if checkpoint:
            if graph:
                graph.release()
            weights = {**model.state_dict(), **{"decoder." + k: v for k, v in ema.items()}}
            export_model(model, out / "inference.pt", step, train.annotation, weights)
            shipped = load_model(out / "inference.pt", "cpu")
            audio, _ = speak(shipped, line["grams"], "cpu", take=0)
            sf.write(out / f"sample-{step:05}.wav", audio, config.sample_rate)
            del shipped
        with journal.open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        print(json.dumps(record), flush=True)
        if tracker:
            if checkpoint:
                import wandb
                tracker.log({**record, "sample": wandb.Audio(audio, sample_rate=config.sample_rate)}, step=step)
            else:
                tracker.log(record, step=step)
        if checkpoint:
            atomic_save(dict(step=step, audio_seconds=audio_seconds, recipe=recipe, decoder=model.decoder.state_dict(), ema=ema,
                             optim=optim.state_dict(), disc=disc.state_dict(), critics=critics.state_dict(),
                             sampler=sampler_state), last)
        if checkpoint and args.hf_run:
            from huggingface_hub import HfApi
            HfApi().upload_folder(repo_id="anchpop/lexide-tts-runs", folder_path=out,
                                  path_in_repo=args.hf_run, commit_message=f"Wavehax step {step}", allow_patterns=["last.pt", "inference.pt", "sample-*.wav", "config.json", "recipe.json", "metrics.jsonl", "code.diff", "launch.sh", "code.tar.gz"])
    if tracker:
        tracker.finish()


if __name__ == "__main__":
    main()
