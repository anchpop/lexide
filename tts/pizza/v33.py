"""Fresh v33 English speech training. One immutable, shared encoder after the codec stage."""

import argparse
import copy
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from . import tiny, v33_corrector, v33_predictor, v33_student
from .config import Config
from .encoder import TextEncoder
from .text import frontend_fingerprint
from .v33_codec import Codec
from .v33_data import SPEAKERS, digest


class Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.speakers = config.speakers
        self.encoder = TextEncoder(config.vocab_size, 192, tiny=True)
        self.style = nn.Embedding(len(self.speakers), 16)
        self.codec = Codec()

    def condition(self, tokens, lexical, owner, spelling, features, speaker):
        h = self.encoder(tokens, lexical, owner, spelling, features)
        seq = torch.stack((tokens, owner), -1)
        return h, self.codec.condition(h, self.style(speaker), seq, spelling.size(1), features)


def load(path, stage):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    if ck["version"] != "v33" or ck["stage"] != stage or ck["frontend"] != frontend_fingerprint():
        raise ValueError(f"not a matching v33 {stage}: {path}")
    model = {
        "codec": lambda **kwargs: Model(Config.from_dict(kwargs)),
        "predictor": v33_predictor.Generator,
        "corrector": v33_corrector.Corrector,
        "student": v33_student.Student,
    }[stage](**ck["config"])
    model.load_state_dict(ck["model"])
    return model.eval().requires_grad_(False)


def load_codec(path):
    return load(path, "codec")


@torch.no_grad()
def predict(codec, predictor, inputs, corrector=None):
    h, cond = codec.condition(*inputs)
    ctx, mu, sd = v33_predictor.inputs(codec, cond, inputs[4])
    z = mu + sd * predictor(ctx, cond[-1].sum(-1) > 0)
    controls, duration = codec.codec.render(z, *cond)
    if controls.size(1) > codec.config.max_frames:
        raise ValueError("utterance exceeds frame limit")
    if corrector is not None:
        controls = corrector(inputs[0], inputs[-1], duration, controls)
    return h, duration, controls


def pad(rows, field, device):
    fill = -1 if field == "owner" else 0
    return pad_sequence([r[field] for r in rows], batch_first=True, padding_value=fill).to(device)


def text_inputs(rows, device):
    inputs = [pad(rows, k, device) for k in ("tokens", "lexical", "owner", "spelling", "features")]
    return [*inputs, torch.tensor([r["speaker"] for r in rows], device=device)]


def batch(rows, device):
    return text_inputs(rows, device), pad(rows, "durations", device), pad(rows, "controls", device)


class Flat:
    """Ragged clip cache on the accelerator; padding indexes the zero sentinel."""

    def __init__(self, rows, field, width, device):
        self.length = np.array([len(r[field]) for r in rows])
        self.offset = self.length.cumsum() - self.length
        self.x = torch.zeros(int(self.length.sum()) + 1, width, device=device)

    def index(self, ids):
        j = np.arange(self.length[ids].max())[None, :]
        ix = np.where(j < self.length[ids, None], j + self.offset[ids, None], -1)
        return torch.as_tensor(ix, device=self.x.device)

    def put(self, ids, x):
        idx = self.index(ids)
        live = idx >= 0
        self.x[idx[live]] = x[live]

    def get(self, ids):
        idx = self.index(ids)
        return self.x[idx], idx >= 0


@torch.no_grad()
def cache(rows, codec, predictor, device):
    """Only the predictor sees posterior targets. Corrector gets free-running predictions."""
    if predictor is None:
        word = Flat(rows, "spelling", 609 + tiny.WIDTH, device)
        token = Flat(rows, "tokens", 259, device)
        frame = Flat(rows, "controls", 4, device)
    else:
        examples = [None] * len(rows)
    order = np.argsort([len(r["tokens"]) for r in rows])
    for start in range(0, len(rows), 48):
        ids = order[start : start + 48]
        inputs, d, c = batch([rows[i] for i in ids], device)
        if predictor is None:
            _, cond = codec.condition(*inputs)
            ctx, mu, sd = v33_predictor.inputs(codec, cond, inputs[4])
            z, _ = codec.codec.posterior(*codec.codec.targets(c, d, cond[2]), *cond)
            word.put(ids, torch.cat(((z - mu) / sd, ctx), -1))
            token.put(ids, torch.cat((cond[0], torch.stack((cond[2], cond[3], d), -1).float()), -1))
            frame.put(ids, c)
        else:
            _, duration, controls = predict(codec, predictor, inputs)
            ref, valid = v33_corrector.align(duration, controls, d, c)
            duration, controls, ref, valid = (x.cpu() for x in (duration, controls, ref, valid))
            for j, i in enumerate(ids):
                n, t = len(rows[i]["tokens"]), int(duration[j].sum())
                examples[i] = (
                    rows[i]["tokens"],
                    torch.tensor(rows[i]["speaker"]),
                    duration[j, :n].clone(),
                    controls[j, :t].clone(),
                    ref[j, :t].clone(),
                    valid[j, :t].clone(),
                )
    if predictor is not None:
        return examples
    if not all(t.x.isfinite().all() for t in (word, token, frame)):
        raise ValueError("invalid predictor cache")
    return word, token, frame


def batches(lengths, size, seed):
    rng = np.random.default_rng(seed)
    while True:
        order = rng.permutation(len(lengths))
        blocks = []
        for start in range(0, len(order), size * 64):
            pool = sorted(order[start : start + size * 64], key=lengths.__getitem__)
            blocks.extend(pool[i : i + size] for i in range(0, len(pool), size))
        rng.shuffle(blocks)
        yield from blocks


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


# Number of updates, batch, save interval, scheduler horizon. Retain the 7k
# predictor checkpoint's original 20k cosine trajectory rather than retiming it.
# Those are for the 44,963 English clips. PIZZA_CLIPS is the number of training clips: fewer clips get fewer updates, by the
# square root, except the corrector, which always makes three passes.
CLIPS = int(os.environ.get("PIZZA_CLIPS", 44963))
SCALE = (CLIPS / 44963) ** 0.5
SCHEDULE = {
    "codec": (round(30000 * SCALE), 48, 2000, round(30000 * SCALE)),
    "predictor": (round(7000 * SCALE), 64, 1000, round(20000 * SCALE)),
    "corrector": (-(-CLIPS // 24) * 3, 24, 500, -(-CLIPS // 24) * 3),
}


def train(args):
    stage, data, out, device = args.stage, args.data, args.out, args.device
    count, size, interval, horizon = SCHEDULE[stage]
    steps = args.steps or count
    size = args.batch or size
    if not 0 < steps <= count or size < 1:
        raise ValueError("invalid step or batch override")
    torch.manual_seed(args.seed)
    metadata = json.loads((data / "manifest.json").read_text())
    identity = tiny.fingerprint()
    if (
        metadata["tiny_sha256"] != identity
        or metadata["frontend"] != frontend_fingerprint()
        or metadata["speakers"] != list(SPEAKERS)
        or (metadata["smoke"] and not args.steps)
    ):
        raise ValueError("speech corpus mismatch or smoke data used for production")
    parents = {
        name + ".pt": digest(out / (name + ".pt"))
        for name in ("encoder", "codec", "predictor")[: 1 + list(SCHEDULE).index(stage)]
    }
    for file in parents:
        ck = torch.load(out / file, weights_only=True, map_location="cpu")
        if (
            ck["tiny_sha256"] != identity
            or ck["frontend"] != frontend_fingerprint()
            or any(parents[k] != h for k, h in ck.get("parents", {}).items())
        ):
            raise ValueError(f"inconsistent parent: {file}")
        if file == "encoder.pt" and ck["corpus_sha256"] != metadata["text_sha256"]:
            raise ValueError("encoder trained on another corpus")
        if file != "encoder.pt" and ck["manifest_sha256"] != digest(data / "manifest.json"):
            raise ValueError("different corpus manifest")
        if not args.steps and ck["step"] != (10000 if file == "encoder.pt" else SCHEDULE[file[:-3]][0]):
            raise ValueError(f"incomplete parent: {file}")
    codec = predictor = None
    cfg = Config(speakers=SPEAKERS)
    if stage == "codec":
        model = Model(cfg)
        model.encoder.load_state_dict(ck["encoder"])
        config = cfg.to_dict()
    else:
        codec = load_codec(out / "codec.pt").to(device)
        if stage == "predictor":
            config = dict(d=192)
            model = v33_predictor.Generator(**config)
        else:
            predictor = load(out / "predictor.pt", "predictor").to(device)
            config = dict(vocab=cfg.vocab_size, speakers=len(SPEAKERS))
            model = v33_corrector.Corrector(**config)
    model.to(device).train()
    ema = None if stage == "corrector" else copy.deepcopy(model).eval().requires_grad_(False)
    amp = device.startswith("cuda") and stage != "corrector"
    params = list(model.parameters())
    groups = [{"params": params, "rate": 3e-4}]
    if stage == "codec":
        groups = [
            {"params": model.encoder.parameters(), "rate": 3e-5},
            {"params": [*model.codec.parameters(), *model.style.parameters()], "rate": 3e-4},
        ]
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.98), fused=amp)
    recipe = dict(
        stage=stage,
        version="v33",
        parents=parents,
        tiny_sha256=identity,
        config=config,
        frontend=frontend_fingerprint(),
        manifest_sha256=digest(data / "manifest.json"),
        seed=args.seed,
        batch=size,
        steps=steps,
        trainable=sum(p.numel() for p in params),
    )
    print(json.dumps(recipe), flush=True)
    train_path = out / f"{stage}.training.pt"
    first = 1
    if args.resume:
        if ema is None:
            raise ValueError("corrector has no resume state")
        saved = torch.load(train_path, weights_only=True, map_location="cpu")
        if saved["recipe"] != recipe:
            raise ValueError("resume recipe differs")
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        optimizer.load_state_dict(saved["optimizer"])
        first = saved["step"] + 1
        torch.set_rng_state(saved["rng"])
        if amp:
            torch.cuda.set_rng_state(saved["cuda_rng"])
    elif (out / f"{stage}.pt").exists() and stage != "corrector":
        raise FileExistsError(f"{stage} already exists; use --resume or a fresh output")

    if first > steps:
        # Parent may be absent if the machine stopped between two atomic saves.
        atomic(out / f"{stage}.pt", dict(**recipe, step=steps, model=ema.state_dict()))
        return

    def dataset(split):
        path = data / f"{split}.pt"
        if digest(path) != metadata["splits"][split]["sha256"]:
            raise ValueError(f"bad {split} dataset")
        rows = torch.load(path, weights_only=True, map_location="cpu")
        if len(rows) != metadata["splits"][split]["count"]:
            raise ValueError(f"wrong {split} count")
        lengths = [len(r["tokens"]) for r in rows]
        cached = cache(rows, codec, predictor, device) if codec else rows
        if predictor is not None:
            lengths = [len(r[3]) for r in cached]
        return cached, lengths

    validation, val_lengths = dataset("validation")
    training, lengths = dataset("train")
    order = batches(lengths, size, args.seed)
    for _ in range(first - 1):
        next(order)
    torch.set_float32_matmul_precision("high")

    def objective(m, samples, ids):
        if stage == "predictor":
            return v33_predictor.objective(m, codec.codec, samples, ids)
        rows = [samples[i] for i in ids]
        if stage == "codec":
            inputs, d, c = batch(rows, device)
            _, cond = m.condition(*inputs)
            stats = m.codec.objective(c, d, *cond)
            return torch.cat((stats.sum()[None], stats))
        x, ref, valid = v33_corrector.collate(rows)
        pred = m(*(v.to(device) for v in x))
        stats = v33_corrector.statistics(pred, ref.to(device), valid.to(device))
        return torch.stack(tuple(v33_corrector.metrics(stats).values()))

    keys = {
        "codec": "loss pitch voice energy jitter timing kl edge",
        "predictor": "loss latent acoustic pitch voice energy jitter delta timing rate",
        "corrector": "loss voice_mse voice_mae energy_mae delta_mae",
    }[stage].split()
    start, running = time.monotonic(), []
    for step in range(first, steps + 1):
        scale = min(1.0, step / (200 if stage == "corrector" else 500)) * (
            0.55 + 0.45 * math.cos(math.pi * step / horizon)
        )
        for group in optimizer.param_groups:
            group["lr"] = scale * group["rate"]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            stats = objective(model, training, next(order))
        (stats[0] / (256 if stage == "codec" else 1)).backward()
        grad = nn.utils.clip_grad_norm_(params, 1 if stage == "corrector" else 5, error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            if ema is not None:
                torch._foreach_lerp_(list(ema.parameters()), params, max(0.001, 10 / (step + 9)))
            running.append(torch.cat((stats.detach(), grad[None])))
        save = step % interval == 0 or step == steps
        if step == first or step % 100 == 0 or save:
            values = torch.stack(running).mean(0).tolist()
            running.clear()
            report = dict(step=step, seconds=time.monotonic() - start, **dict(zip(keys + ["grad"], values)))
            if save:
                inference = (ema if ema is not None else model).eval()
                ids = np.argsort(val_lengths)
                with torch.no_grad(), torch.random.fork_rng(devices=[torch.cuda.current_device()] if amp else []):
                    if stage == "codec":
                        torch.manual_seed(args.seed + 1)
                    metrics = sum(
                        objective(inference, validation, ix) * len(ix)
                        for ix in (ids[i : i + size] for i in range(0, len(ids), size))
                    ) / len(ids)
                report["validation"] = dict(zip(keys, metrics.tolist()))
                model.train()
            line = json.dumps(report, allow_nan=False)
            print(line, flush=True)
            with (out / f"{stage}.jsonl").open("a") as f:
                print(line, file=f)
            if save:
                if ema is not None:
                    atomic(
                        train_path,
                        dict(
                            recipe=recipe,
                            step=step,
                            model=model.state_dict(),
                            ema=ema.state_dict(),
                            optimizer=optimizer.state_dict(),
                            rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state() if amp else None,
                        ),
                    )
                atomic(out / f"{stage}.pt", dict(**recipe, step=step, model=inference.state_dict()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=list(SCHEDULE), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--seed", type=int, default=330)
    p.add_argument("--resume", action="store_true")
    train(p.parse_args())
