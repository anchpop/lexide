"""Distill the *finished* speech encoders on what the public text front end gives.

The teacher is a finished v33 codec.pt, whose text encoder every later stage shares, or an FP32 v32 bundle;
the speech model, codec, predictor and renderer are not updated here. No pronunciation
training is performed here. The frontend receives raw text, never teacher grams.
"""

import argparse
from collections import Counter
import copy
import difflib
import json
from pathlib import Path
import random
import subprocess
import sys

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from . import tiny
from .v33_data import digest
from .encoder import TextEncoder, add_lexical_embeddings, embed_tokens, normalized, word_bytes
from .text import HINTS, LANGUAGE, LEXICAL, PHONE_IDS, SYMBOLS, tokenize


def shared(t, s):
    """Align equal tokens and one-for-one phone replacements; not insertions."""
    result = []
    for op, a, b, c, d in difflib.SequenceMatcher(None, t, s, autojunk=False).get_opcodes():
        if op == "equal":
            result.extend(zip(range(a, b), range(c, d)))
        elif op == "replace" and b - a == d - c:
            result.extend((i, j) for i, j in zip(range(a, b), range(c, d)) if t[i] in PHONE_IDS and s[j] in PHONE_IDS)
    return result


def select(corpus, validation, limit, rng):
    """Sample distinct texts over the full corpus, excluding speech validation."""
    with validation.open(encoding="utf-8") as f:
        seen = {normalized(json.loads(line)["text"]) for line in f}
    rows, count = [], 0
    with corpus.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            key = normalized(row["text"])
            if not key or key in seen:
                continue
            seen.add(key)
            count += 1
            i = count - 1 if count <= limit else rng.randrange(count)
            if i < limit:
                if i == len(rows):
                    rows.append(row)
                else:
                    rows[i] = row
    rng.shuffle(rows)
    return rows


def inputs(p, public=False):
    lex = torch.tensor(p.lexical())
    if public:
        lex[:, HINTS] = 0
    return (torch.tensor(p.ids), lex, torch.tensor(p.word), torch.tensor([word_bytes(w) for w in p.words]))


def front(voice=None, features=True):
    """The command that turns {"text"} rows into rows with the "grams" the public voice reads, or an "error". With a
    voice, it also gives the readings the voice's heads choose ("corrected"), and its word features ("features")."""
    root = Path(__file__).resolve().parents[1]
    if LANGUAGE in ("hin", "zho-hans", "jpn", "kor", "tha"):
        command = f"{root}/frontends/target/release/examples/pairs {LANGUAGE}"
    else:
        command = f"LANGUAGE_CODE={LANGUAGE} {sys.executable} {root}/plain/stock_espeak.py /dev/stdin /dev/stdout"
    if voice:
        command += f" | {root}/runtime/target/release/examples/pizza_frontend {voice.resolve()}"
        command += "" if features else " --no-features"
    return ["bash", "-o", "pipefail", "-c", command]


def pairs(rows, command, bert, max_tokens):
    out, stats, pending = [], Counter(), []

    def flush():
        context = bert.encode([(x.words, x.ids, x.word) for t, s, _ in pending for x in (t, s)]).cpu()
        for (t, s, alignment), h, g in zip(pending, context[::2], context[1::2]):
            out.append(((*inputs(t), h[: len(t.words)].clone()), (*inputs(s, True), g[: len(s.words)].clone()), alignment))
        pending.clear()

    texts = "".join(json.dumps({"text": row["text"]}) + "\n" for row in rows)
    replies = subprocess.run(command, input=texts, stdout=subprocess.PIPE, encoding="utf-8", check=True).stdout
    for row, reply in zip(rows, map(json.loads, replies.split("\n")[:-1]), strict=True):
        if "error" in reply:
            stats["frontend_errors"] += 1
            continue
        try:
            # "corrected": the pronunciation heads' choice, where a voice has them.
            teacher, student = tokenize(row["grams"]), tokenize(reply.get("corrected", reply["grams"]))
        except (ValueError, IndexError, KeyError):
            stats["invalid"] += 1
            continue
        if not teacher.words or not student.words or max(len(teacher), len(student)) > max_tokens:
            stats["length"] += 1
            continue
        alignment = shared(teacher.ids, student.ids)
        if len(alignment) < 0.90 * max(len(student), len(teacher)):
            stats["unaligned"] += 1
            continue
        stats["accepted"] += 1
        stats["same_phones"] += teacher.ids == student.ids
        # Words the front end could not match to a spelling: BERT reads each as [UNK].
        stats["unspelled_teacher"] += None in teacher.words
        stats["unspelled_student"] += None in student.words
        pending.append((teacher, student, alignment))
        if len(pending) == 64:
            flush()
    if pending:
        flush()
    print(json.dumps(stats), flush=True)
    return out


class RenderEncoder(nn.Module):
    """The actual v20 Stack (external research snapshot on PYTHONPATH)."""

    def __init__(self, speakers):
        super().__init__()
        from voca.config import Config
        from voca.model import Stack

        c = Config()
        self.tokens = nn.Embedding(len(SYMBOLS), 192, padding_idx=0)
        add_lexical_embeddings(self, 192)
        self.voices = nn.Embedding(speakers, 192)
        self.encoder = Stack(c, 4)
        self.tiny = nn.Linear(tiny.WIDTH, 192, bias=False)
        nn.init.zeros_(self.tiny.weight)

    def forward(self, tokens, lexical, owner, features, speakers):
        keep = tokens != 0
        x = embed_tokens(self, tokens, lexical) + self.voices(speakers)[:, None]
        w = self.tiny(features)
        projected = w.gather(1, owner.clamp_min(0)[..., None].expand(-1, -1, 192))
        x = x + projected * (owner >= 0)[..., None]
        return self.encoder(x * keep[..., None], keep)


class Encoders(nn.Module):
    def __init__(self, vocab, speakers):
        super().__init__()
        self.encoder = TextEncoder(vocab, 192, tiny=True)
        nn.init.zeros_(self.encoder.tiny.weight)
        self.render = RenderEncoder(speakers)
        self.speakers = speakers

    def forward(self, items, speakers):
        tokens, lexical, owner, spelling, features = (
            pad_sequence(column, batch_first=True, padding_value=-1 if j == 2 else 0).to(speakers.device)
            for j, column in enumerate(zip(*items))
        )
        h = self.encoder(tokens, lexical, owner, spelling, features)
        return h, self.render(tokens, lexical, owner, features, speakers)


def load_v32(path):
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(path, framework="pt") as f:
        m = json.loads(f.metadata()["manifest"])
        if (
            not m["hints"]
            or m["frontend"]["language"] != LANGUAGE
            or m["lexical"] != list(LEXICAL)
            or m["frontend"]["symbolTable"] != list(SYMBOLS)
        ):
            raise ValueError("need a matching hinted v32 teacher")
        for name, value in load_file(tiny.root() / "model.safetensors").items():
            if name.startswith(("bert.encoder.", "bert.embeddings.")) and not torch.equal(f.get_tensor(name), value):
                raise ValueError("teacher BERT differs from PIZZA_TINY")
        model = Encoders(f.get_tensor("encoder.tokens.weight").size(0), len(m["speakers"]))
        keys = set(f.keys())
        state = {k: f.get_tensor(k) for k in model.state_dict() if k in keys}
        if set(model.state_dict()) - state.keys() - {"encoder.tiny.weight", "render.tiny.weight"}:
            raise ValueError("incomplete or quantized v32 teacher")
        model.load_state_dict(state, strict=False)
    return model, m["maxTokens"]


class Shared(nn.Module):
    """One target for both v33 branches; clone the encoder, not the speech heads."""

    def __init__(self, model):
        super().__init__()
        self.encoder = model.encoder
        self.speakers = len(model.speakers)

    def forward(self, items, speakers):
        inputs = [
            pad_sequence(column, batch_first=True, padding_value=-1 if i == 2 else 0).to(speakers.device)
            for i, column in enumerate(zip(*items))
        ]
        return (self.encoder(*inputs),)


def load_v33(path):
    from .v33 import SCHEDULE, load_codec

    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["tiny_sha256"] != tiny.fingerprint() or state["step"] not in (2, SCHEDULE["codec"][0]):
        raise ValueError("wrong or incomplete codec")
    codec = load_codec(path)
    return Shared(codec), codec.config.max_tokens, dict(codec_sha256=digest(path), tiny_sha256=state["tiny_sha256"])


def loss(teacher, student, rows, speakers):
    t, s, alignment = zip(*rows)
    with torch.no_grad():
        targets = teacher(t, speakers)
    pred = student(s, speakers)
    b, i, j = torch.tensor([(b, i, j) for b, pairs in enumerate(alignment) for i, j in pairs], device=speakers.device).T
    return torch.stack(
        [
            (x[b, j] - y[b, i]).square().sum() / y[b, i].square().sum().clamp_min(1e-8)
            for x, y in zip(pred, targets, strict=True)
        ]
    )


@torch.no_grad()
def freeze_targets(teacher, rows, device, batch):
    """Precompute exact aligned FP32 teacher vectors once, on length-sorted inputs.

    The v33 hidden state is independent of voice. Store contiguous real targets,
    not views of padded batches, and release each batch's Yap inputs as we go.
    """
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0][0]))
    for start in range(0, len(rows), batch):
        block = order[start : start + batch]
        t, s, alignments = zip(*(rows[i] for i in block))
        h = teacher(t, torch.zeros(len(block), dtype=torch.long, device=device))[0].cpu()
        for i, y, inputs, match in zip(block, h, s, alignments):
            src, dst = zip(*match)
            rows[i] = (y[list(src)], inputs, torch.tensor(dst))
        if start % (batch * 250) == 0:
            print(json.dumps(dict(cached_targets=start + len(block), total=len(rows))), flush=True)


def cached_loss(student, rows, device):
    targets, public, indices = zip(*rows)
    pred = student(public, torch.zeros(len(rows), dtype=torch.long, device=device))[0]
    # Index just the aligned phone pairs, matching the uncached loss exactly.
    b = torch.repeat_interleave(torch.arange(len(rows)), torch.tensor([len(x) for x in indices]))
    y = torch.cat(targets).to(device)
    x = pred[b.to(device), torch.cat(indices).to(device)]
    return (x - y).square().sum() / y.square().sum().clamp_min(1e-8)


def epoch(rows, batch, seed):
    """Shuffle within nearby lengths, then shuffle batches. No dropped tail."""
    rng = random.Random(seed)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][1][0]))
    blocks = []
    for start in range(0, len(order), 8 * batch):
        group = order[start : start + 8 * batch]
        rng.shuffle(group)
        blocks.extend(group[i : i + batch] for i in range(0, len(group), batch))
    rng.shuffle(blocks)
    return blocks


def fit_shared(teacher, student, optimizer, data, args, provenance):
    import time
    from .v33 import atomic

    freeze_targets(teacher, data, args.device, args.batch)
    val = sorted(data[: args.held_out], key=lambda row: len(row[1][0]))
    train = data[args.held_out :]

    @torch.no_grad()
    def score():
        # Accumulate the numerator and denominator before dividing, so the
        # held-out score does not depend on how sentences are bucketed.
        num = den = 0.0
        for i in range(0, len(val), args.batch):
            rows = val[i : i + args.batch]
            weight = sum(float(target.square().sum()) for target, _, _ in rows)
            num += float(cached_loss(student, rows, args.device)) * weight
            den += weight
        return num / max(den, 1e-8)

    args.output.parent.mkdir(exist_ok=True, parents=True)
    state_path = args.output.with_suffix(".training.pt")
    params = dict(
        **provenance,
        corpus=digest(args.corpus),
        validation=digest(args.validation),
        heads=args.heads and digest(args.heads),
        batch=args.batch,
        limit=args.limit,
        held_out=args.held_out,
        train=len(train),
        steps=args.steps,
    )
    first = 1
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state["params"] != params:
            raise ValueError("public adaptation resume inputs differ")
        student.load_state_dict(state["student"])
        optimizer.load_state_dict(state["optimizer"])
        first = state["step"] + 1
        before = state["before"]
    else:
        before = score()
    print(json.dumps(dict(first=first, held_out_before=before)), flush=True)
    per_epoch = (len(train) + args.batch - 1) // args.batch
    start = time.monotonic()
    for step in range(first, args.steps + 1):
        number, offset = divmod(step - 1, per_epoch)
        if offset == 0 or step == first:
            batches = epoch(train, args.batch, 32 + number)
        optimizer.zero_grad(set_to_none=True)
        error = cached_loss(student, [train[i] for i in batches[offset]], args.device)
        error.backward()
        nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == first or step % 100 == 0 or step == args.steps:
            line = dict(step=step, relative_mse=float(error.detach()), seconds=time.monotonic() - start)
            if step % 1000 == 0 or step == args.steps:
                line["validation"] = score()
                atomic(
                    state_path,
                    dict(
                        step=step,
                        params=params,
                        before=before,
                        student=student.state_dict(),
                        optimizer=optimizer.state_dict(),
                    ),
                )
            print(json.dumps(line, allow_nan=False), flush=True)
    return [before], [score()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("teacher", "corpus", "validation", "output"):
        p.add_argument("--" + arg, required=True, type=Path)
    p.add_argument("--heads", type=Path, help="pronunciation heads to apply (scripts/train_heteronyms.py)")
    p.add_argument("--voice", type=Path, help="exported voice that has them")
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--limit", type=int, default=100000)
    p.add_argument("--held-out", type=int, default=1000)
    p.add_argument("--batch", type=int, default=32)
    a = p.parse_args()
    if min(a.steps, a.batch, a.held_out) < 1 or a.output.exists():
        p.error("need positive steps/batch/held-out and a fresh output")
    if bool(a.heads) != bool(a.voice):
        p.error("--heads and --voice go together")
    torch.manual_seed(32)
    rng = random.Random(32)
    if a.teacher.suffix == ".pt":
        teacher, max_tokens, provenance = load_v33(a.teacher)
    else:
        teacher, max_tokens = load_v32(a.teacher)
        provenance = dict(teacher_sha256=digest(a.teacher))
    student = copy.deepcopy(teacher).to(a.device).requires_grad_(True).eval()
    teacher.to(a.device).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(student.parameters(), lr=2.5e-5, weight_decay=0.0)
    rows = select(a.corpus, a.validation, a.limit, rng)
    data = pairs(rows, front(a.voice, features=False), tiny.get(tiny.fingerprint(), a.device), max_tokens)
    del rows
    if len(data) <= a.held_out:
        p.error("too few aligned examples to train and evaluate")

    @torch.no_grad()
    def score():
        total = 0
        for start in range(0, len(val), a.batch):
            batch = val[start : start + a.batch]
            voices = torch.arange(start, start + len(batch), device=a.device) % teacher.speakers
            total = total + loss(teacher, student, batch, voices) * len(batch)
        return (total / len(val)).tolist()

    if isinstance(teacher, Shared):
        n_train = len(data) - a.held_out
        before, after = fit_shared(teacher, student, optimizer, data, a, provenance)
    else:
        val, train = data[: a.held_out], data[a.held_out :]
        before = score()
        for step in range(1, a.steps + 1):
            voices = torch.randint(teacher.speakers, (a.batch,), device=a.device)
            optimizer.zero_grad(set_to_none=True)
            errors = loss(teacher, student, rng.choices(train, k=a.batch), voices)
            errors.sum().backward()
            nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if step % 500 == 0 or step == a.steps:
                print(json.dumps(dict(step=step, relative_mse=errors.tolist())), flush=True)
        n_train, after = len(train), score()
    report = dict(
        hints=False,
        bert=digest(tiny.root() / "model.safetensors"),
        heads_sha256=a.heads and digest(a.heads),
        **provenance,
        steps=a.steps,
        train=n_train,
        held_out=a.held_out,
        before=before,
        after=after,
    )
    print(json.dumps(report, allow_nan=False))
    state = {k: v.cpu().contiguous() for k, v in student.state_dict().items()}
    a.output.parent.mkdir(exist_ok=True, parents=True)
    tmp = a.output.with_suffix(".tmp")
    from safetensors.torch import save_file

    save_file(state, tmp, metadata={"manifest": json.dumps(report)})
    tmp.replace(a.output)


if __name__ == "__main__":
    main()
