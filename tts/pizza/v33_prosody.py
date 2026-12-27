"""Train the prosody student on a finished v33 encoder, codec and corrector (``pizza.v33_run``).

    python -m pizza.v33_prosody --root ROOT --labels LABELS --yap tts_sentences.jsonl

A flow learns the recordings' word latents from a large text model's features, and reads sentences nobody recorded, eight
times each. The student, which only sees the small BERT that ships, learns from those readings and from the recordings.
Repeat the command to continue: finished stages are kept.
"""

import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn

from . import tiny, v33_predictor
from .adapt_public import inputs
from .encoder import normalized
from .text import frontend_fingerprint, tokenize
from .v33 import SCALE, SPEAKERS, Flat, atomic, batches, load_codec, pad, text_inputs
from .v33_data import digest
from .v33_student import LATENT, Flow, Student, energy_score

TEACHER = "BAAI/bge-m3"
SENTENCES, READINGS = 300_000, 8
STEPS = {"teacher": round(11000 * SCALE), "student": 40000}
RECORDED = 0.15  # of the student's updates are on recordings


class Reader:
    """A large text model's word vectors: half and three quarters of the way up, averaged over a word's pieces and the
    punctuation after it."""

    def __init__(self, name, device):
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name, dtype=torch.bfloat16).to(device).eval().requires_grad_(False)
        depth = self.model.config.num_hidden_layers
        self.layers = (round(depth / 2), round(depth * 3 / 4))
        self.width = self.model.config.hidden_size * 2

    @staticmethod
    def starts(text, words):
        """Where each word starts; a word the text spells differently starts where the last one ended."""
        text, at, out = text.lower().replace("’", "'"), 0, []
        for word in words:
            word = (word or "").lower().replace("’", "'")
            found = text.find(word, at)
            out.append(at if found < 0 else found)
            if found >= 0:
                at = found + len(word)
        return out

    @torch.inference_mode()
    def encode(self, texts, words):
        """-> [B, W, width], padded with zeros."""
        encoded = self.tokenizer(texts, return_offsets_mapping=True, padding=True, return_tensors="pt")
        offsets = encoded.pop("offset_mapping").numpy()
        states = self.model(**encoded.to(self.model.device), output_hidden_states=True).hidden_states
        states = torch.cat([nn.functional.layer_norm(states[k].float(), states[k].shape[-1:]) for k in self.layers], -1)
        count = max(map(len, words))
        owner = np.full(offsets.shape[:2], -1)
        for i, (text, spoken) in enumerate(zip(texts, words)):
            real = offsets[i, :, 1] > offsets[i, :, 0]
            index = np.searchsorted(self.starts(text, spoken), offsets[i, :, 1] - 1, side="right") - 1
            owner[i, real] = np.maximum(index, 0)[real]
        pool = torch.tensor(owner[:, None] == np.arange(count)[None, :, None], device=states.device).float()
        # A word inside its neighbour's piece reads the neighbour's vector.
        filled = pool.sum(-1) > 0
        source = torch.where(filled, torch.arange(count, device=filled.device), 0).cummax(1).values
        out = pool @ states / pool.sum(-1, keepdim=True).clamp_min(1)
        out = out.gather(1, source[..., None].expand_as(out))
        lengths = torch.tensor([len(w) for w in words], device=out.device)
        return out * (torch.arange(count, device=out.device) < lengths[:, None])[..., None]


class Host(Flat):
    """A ragged table in host memory, half precision, read onto the GPU."""

    def __init__(self, rows, field, width):
        super().__init__(rows, field, width, "cpu")
        self.x = self.x.half()

    def put(self, ids, x):
        super().put(ids, x.half().cpu())

    def get(self, ids):
        return tuple(x.pin_memory().to("cuda", non_blocking=True) for x in super().get(ids))


class Corpus:
    """What the frozen text side says about every row, and for recordings what was performed."""

    @torch.inference_mode()
    def __init__(self, rows, codec, reader=None):
        self.rows, self.lengths = rows, [len(r["tokens"]) for r in rows]
        recorded = "durations" in rows[0]
        self.word = Host(rows, "words", 577 + tiny.WIDTH)
        self.token = Host(rows, "tokens", 259)
        self.frame = Host(rows, "controls", 4) if recorded else None
        self.latent = Host(rows, "words", LATENT) if recorded else None
        self.large = Host(rows, "words", reader.width) if reader else None
        order = np.argsort(self.lengths)
        for start in range(0, len(rows), 64):
            ids = order[start : start + 64]
            some = [rows[i] for i in ids]
            x = text_inputs(some, "cuda")
            _, cond = codec.condition(*x)
            ctx, mu, sd = v33_predictor.inputs(codec, cond, x[4])
            self.word.put(ids, ctx)
            durations = pad(some, "durations", "cuda") if recorded else torch.zeros_like(x[0])
            self.token.put(ids, torch.cat((cond[0], torch.stack((cond[2], cond[3], durations), -1).float()), -1))
            if recorded:
                controls = pad(some, "controls", "cuda")
                z, _ = codec.codec.posterior(*codec.codec.targets(controls, durations, cond[2]), *cond)
                self.latent.put(ids, (z - mu) / sd)
                self.frame.put(ids, controls)
            if reader:
                self.large.put(ids, reader.encode([r["text"] for r in some], [r["words"] for r in some]))
        for table in (self.word, self.token, self.frame, self.latent, self.large):
            if table is not None and not table.x.isfinite().all():
                raise ValueError("invalid prosody cache")

    def get(self, ids):
        ctx, keep = self.word.get(ids)
        token, live = self.token.get(ids)
        phone, owner, durations = token[..., 256:].long().unbind(-1)
        group = (owner[..., None] == torch.arange(keep.size(1), device=owner.device)) & live[..., None]
        pool = group.transpose(1, 2) / group.sum(1).clamp_min(1).sqrt()[..., None]
        ctx = ctx.float()
        mu, lv = ctx[..., 513:577].chunk(2, -1)
        cond = (token[..., :256].float(), live[..., None], phone.bool(), owner, pool)
        return dict(ctx=ctx, keep=keep, cond=cond, mu=mu, sd=(0.5 * lv).exp(), durations=durations)


def recordings(data, labels, split="train"):
    rows = torch.load(data / f"{split}.pt", weights_only=True)
    text = {r["id"]: r for r in map(json.loads, open(labels / f"{split}.jsonl", encoding="utf-8"))}
    return [dict(r, text=text[r["id"]]["text"], words=text[r["id"]]["words"]) for r in rows]


def sentences(yap, labels, count, seed=911):
    """Sentences nobody recorded, half of them for the first speaker, whose voice is the default."""
    seen = {normalized(json.loads(l)["text"]) for s in ("train", "validation") for l in open(labels / f"{s}.jsonl", encoding="utf-8")}
    pool = []
    for line in open(yap, encoding="utf-8"):
        key = normalized(json.loads(line)["text"] or "")
        if key and key not in seen:
            seen.add(key)
            pool.append(line)
    rng = random.Random(seed)
    rng.shuffle(pool)
    bert, rows = tiny.get(tiny.fingerprint(), "cuda"), []
    for line in pool:
        if len(rows) == count:
            break
        row = json.loads(line)
        try:
            p = tokenize(row["grams"])
        except (ValueError, IndexError, KeyError):
            continue
        if 3 <= len(p.words) <= 44 and len(p) <= 235:
            values = dict(zip(("tokens", "lexical", "owner", "spelling"), inputs(p)))
            speaker = rng.choice([0] * (len(SPEAKERS) - 1) + list(range(1, len(SPEAKERS))))
            rows.append(dict(values, text=row["text"], words=list(p.words), speaker=speaker))
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["tokens"]))
    for start in range(0, len(order), 128):
        some = [rows[i] for i in order[start : start + 128]]
        for row, h in zip(some, bert.encode([(r["words"], r["tokens"].tolist(), r["owner"].tolist()) for r in some]).cpu()):
            row["features"] = h[: len(row["words"])].clone()
    return rows


def fit(model, loss, steps, path, recipe, seed=330):
    """AdamW with warmup and a cosine to a twentieth of the rate; the average of the weights is what is kept."""
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    model = model.cuda().train()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    params = list(model.parameters())
    optimizer = torch.optim.AdamW(params, betas=(0.9, 0.98), fused=True)
    start, total = time.monotonic(), 0.0
    print(json.dumps(recipe), flush=True)
    for step in range(1, steps + 1):
        rate = 0.525 + 0.475 * math.cos(math.pi * step / steps)
        optimizer.param_groups[0]["lr"] = 3e-4 * min(1, step / 500) * rate
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            value = loss(model)
        value.backward()
        nn.utils.clip_grad_norm_(params, 5, error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), params, max(0.001, 10 / (step + 9)))
        total += value.detach()
        if step % 500 == 0 or step == steps:
            print(json.dumps(dict(step=step, loss=float(total) / ((step - 1) % 500 + 1), seconds=time.monotonic() - start)), flush=True)
            total = 0.0
    atomic(path, dict(**recipe, step=steps, model=ema.state_dict()))
    return ema


def teacher(corpus, steps, path, recipe):
    order = batches(corpus.lengths, 64, 330)

    def loss(model):
        ids = next(order)
        b, large, target = corpus.get(ids), corpus.large.get(ids)[0], corpus.latent.get(ids)[0]
        return model.loss(torch.cat((b["ctx"][..., :577], large.float()), -1), b["keep"], target.float())

    return fit(Flow(features=corpus.large.x.size(1)), loss, steps, path, recipe)


@torch.inference_mode()
def read(model, corpus, reader):
    """The teacher's readings of every sentence, [words, READINGS * 32]."""
    out = Host(corpus.rows, "words", READINGS * LATENT)
    order, generator = np.argsort(corpus.lengths), torch.Generator("cuda").manual_seed(77)
    for start in range(0, len(order), 128):
        ids = order[start : start + 128]
        b, some = corpus.get(ids), [corpus.rows[i] for i in ids]
        large = reader.encode([r["text"] for r in some], [r["words"] for r in some])
        with torch.autocast("cuda", torch.bfloat16):
            z = model.draw(torch.cat((b["ctx"][..., :577], large), -1), b["keep"], READINGS, generator=generator)
        out.put(ids, z.unflatten(0, (len(ids), READINGS)).transpose(1, 2).flatten(2))
    if not out.x.isfinite().all():
        raise ValueError("invalid readings")
    return out


def student(recorded, novel, readings, codec, steps, path, recipe, m=4):
    rng, size = np.random.default_rng(3), 64
    ours, theirs = batches(recorded.lengths, size, 330), batches(novel.lengths, size, 7)

    def loss(model):
        real = rng.random() < RECORDED
        corpus, ids = (recorded, next(ours)) if real else (novel, next(theirs))
        b = corpus.get(ids)
        up = lambda key, n: b[key].repeat_interleave(n, 0)
        if real:
            controls = recorded.frame.get(ids)[0].float()
            reference = codec.targets(controls, b["durations"], b["cond"][2])
        else:
            chosen = rng.choice(READINGS, m, replace=False)
            z = readings.get(ids)[0].float().unflatten(-1, (READINGS, LATENT))[:, :, chosen].transpose(1, 2).flatten(0, 1)
            cond = (q.repeat_interleave(m, 0) for q in b["cond"])
            with torch.no_grad():
                x, dt = codec.decode(up("mu", m) + up("sd", m) * z, *cond)
            reference = x, dt
        z = up("mu", m) + up("sd", m) * model.draw(b["ctx"], b["keep"], m)
        return energy_score(codec, z, b, reference)[0]

    return fit(Student(), loss, steps, path, recipe)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("root", "labels", "yap"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--teacher", default=TEACHER, help="Hugging Face text model the flow reads")
    p.add_argument("--smoke", action="store_true", help="a few updates on 2,000 sentences; use a separate root")
    args = p.parse_args()
    data, out = args.root / "data", args.root / "out"
    os.environ.setdefault("PIZZA_TINY", str((data / "tiny").resolve()))
    steps = {k: 20 if args.smoke else v for k, v in STEPS.items()}
    model = load_codec(out / "codec.pt").cuda()
    recipe = dict(
        version="v33", frontend=frontend_fingerprint(), tiny_sha256=tiny.fingerprint(), teacher=args.teacher,
        parents={"codec.pt": digest(out / "codec.pt")}, labels_sha256=digest(args.labels / "train.jsonl"),
        yap_sha256=digest(args.yap), smoke=args.smoke,
    )  # fmt: skip

    def finished(name):
        if not (out / f"{name}.pt").exists():
            return None
        state = torch.load(out / f"{name}.pt", weights_only=True, map_location="cpu")
        if any(state[k] != v for k, v in recipe.items()):
            raise ValueError(f"{name}.pt is from another recipe; use a fresh root")
        return state

    if finished("student"):
        print("student already finished")
        return
    reader = Reader(args.teacher, "cuda")
    recorded = Corpus(recordings(data, args.labels), model, reader)
    if state := finished("teacher"):
        flow = Flow(**state["config"]).cuda().eval()
        flow.load_state_dict(state["model"])
    else:
        config = dict(features=reader.width)
        flow = teacher(recorded, steps["teacher"], out / "teacher.pt", dict(recipe, stage="teacher", config=config))
    recorded.large = None  # the student never sees it
    novel = Corpus(sentences(args.yap, args.labels, 2000 if args.smoke else SENTENCES), model)
    readings = read(flow, novel, reader)
    del reader, flow
    torch.cuda.empty_cache()
    student(recorded, novel, readings, model.codec, steps["student"], out / "student.pt", dict(recipe, stage="student", config={}))


if __name__ == "__main__":
    main()
