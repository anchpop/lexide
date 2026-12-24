"""The text encoder and its masked word and phone pretraining on text alone.

    python -m pizza.encoder prepare /path/to/yap/tts_sentences.jsonl data/eng_sentences.jsonl \\
        --validation features/eng_labels/validation.jsonl --output features/eng_text.pkl
    python -m pizza.encoder train features/eng_text.pkl runs/encoder

Each phone reads its token, its lexical features, a sinusoidal position and its word's spelling (UTF-8 bytes,
summarized by a byte convolution and one attention block over the words). Pretraining hides 17% of the words
(spelling and phones) and another 10% of the phones; a phone classifier reads the output and a word classifier
(the 4,096 commonest training words) reads the word states.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import pickle
import time
import unicodedata

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .text import LEXICAL, SYMBOL_TO_ID, UNK, frontend_fingerprint, tokenize
from .tiny import WIDTH

SPELLING = 32               # bytes kept of each word
HIDDEN_WORD = 257           # the first spelling byte of a masked word


def word_bytes(word):
    """A word's first ``SPELLING`` UTF-8 bytes shifted by one, zero padded; all zeros for no word (None)."""
    b = [v + 1 for v in (word or "").encode()[:SPELLING]]
    return b + [0] * (SPELLING - len(b))


def add_lexical_embeddings(module, channels):
    """One embedding per parallel token feature (``pizza.text.LEXICAL``) on ``module``.
    Every feature but stress embeds "none" as zero, so a token without it (a
    language without tone, a pause without a part of speech, a masked word)
    gets nothing added."""
    for name, size in LEXICAL.items():
        setattr(module, name, nn.Embedding(size, channels, padding_idx=None if name == "stress" else 0))


def embed_tokens(module, tokens, lexical):
    """tokens [B, N], lexical [B, N, len(LEXICAL)] -> [B, N, C]."""
    return module.tokens(tokens) + sum(getattr(module, name)(lexical[..., i]) for i, name in enumerate(LEXICAL))


class Block(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, width))
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)

    def forward(self, x, keep):
        b, n, d = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, 4, d // 4).permute(2, 0, 3, 1, 4).unbind()
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=keep[:, None, None, :])
        x = self.norm1(x + self.proj(y.transpose(1, 2).reshape_as(x)))
        return self.norm2(x + self.ff(x)) * keep[:, :, None]


def positioned(x):
    d = x.size(-1)
    phases = torch.arange(x.size(1), device=x.device)[:, None] * torch.exp(
        torch.arange(0, d, 2, device=x.device) * (-math.log(10000) / d))
    return x + torch.stack((phases.sin(), phases.cos()), -1).flatten(1).to(x.dtype)


class TextEncoder(nn.Module):
    """tokens [B, N], lexical [B, N, len(LEXICAL)], owner [B, N] (each phone's word, -1 for other tokens, as
    ``pizza.text.tokenize`` numbers them) and spelling [B, W, SPELLING] (``word_bytes``) -> [B, N, ``channels``]."""

    def __init__(self, vocab_size, channels, tiny=False):
        super().__init__()
        self.tokens = nn.Embedding(vocab_size, 256, padding_idx=0)
        add_lexical_embeddings(self, 256)
        self.byte = nn.Embedding(258, 32, padding_idx=0)
        self.spelling = nn.Conv1d(32, 128, 3, padding=1)
        self.word_block = Block(128, 384)
        self.tiny = nn.Linear(WIDTH, 128, bias=False) if tiny else None
        self.fuse = nn.Linear(128, 256, bias=False)
        self.a, self.b = Block(256, 1024), Block(256, 1024)
        self.acoustic = nn.Conv1d(256, channels, 1)
        self.convs = nn.ModuleList(nn.ModuleList([nn.Conv1d(channels, channels, 3, padding=1) for _ in range(2)]) for _ in range(4))

    def word_states(self, spelling, features=None):
        b, n, c = spelling.shape
        y = self.byte(spelling).reshape(b * n, c, -1).transpose(1, 2)
        y = self.spelling(y).relu().masked_fill(~spelling.reshape(b * n, 1, c).bool(), 0).amax(-1)
        y = y.reshape(b, n, -1)
        if self.tiny is not None:
            if features is None or features.shape != (b, n, WIDTH):
                raise ValueError('expected BERT features [batch, words, WIDTH]')
            y = y + self.tiny(features)
        return self.word_block(positioned(y), spelling.any(-1))

    def phone_states(self, tokens, lexical, owner, words):
        keep = tokens != 0
        y = self.fuse(words[torch.arange(len(words), device=tokens.device)[:, None], owner.clamp_min(0)])
        x = positioned(embed_tokens(self, tokens, lexical) + y * (owner >= 0)[:, :, None])
        for _ in range(3):
            x = self.b(self.a(x, keep), keep)
        mask = keep[:, None, :]
        x = self.acoustic(x.transpose(1, 2)) * mask
        for conv1, conv2 in self.convs:
            x = (x + conv2(conv1(x).relu() * mask)).relu() * mask
        return x.transpose(1, 2)

    def forward(self, tokens, lexical, owner, spelling, features=None):
        return self.phone_states(tokens, lexical, owner, self.word_states(spelling, features))


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def prepare(args):
    """Sentences (rows with ``text`` and ``grams``), deduplicated by their letters; those whose text a speech
    validation manifest has are the validation split. First accepted reading wins: put the current Yap export first."""
    held_out = {normalized(json.loads(line)["text"]) for path in args.validation for line in open(path, encoding="utf-8")}
    vocabulary, seen, splits = {None: 0}, set(), {"train": [], "validation": []}
    for path in args.sentences:
        for line in open(path, encoding="utf-8"):
            row = json.loads(line)
            key = normalized(row["text"])
            if not key or key in seen:
                continue
            try:
                p = tokenize(row["grams"])
            except (IndexError, KeyError, ValueError):
                continue
            if not p.words or None in p.words or len(p) > args.max_tokens or len(p.words) > args.max_words:
                continue
            seen.add(key)
            seq = np.array([p.ids, p.word, *zip(*p.lexical())], dtype=np.int16).T.copy()
            words = np.array([vocabulary.setdefault(w, len(vocabulary)) for w in p.words], dtype=np.int32)
            splits["validation" if key in held_out else "train"].append((words, seq))
    with open(args.output, "wb") as f:
        pickle.dump({"frontend": frontend_fingerprint(), "words": list(vocabulary), **splits}, f, protocol=5)
    print({split: len(rows) for split, rows in splits.items()}, len(vocabulary), "words")


def collate(rows, device):
    """(word ids [B, W], tokens, owner, lexical [B, N, ...]) padded."""
    w = max(len(words) for words, _ in rows)
    n = (max(len(seq) for _, seq in rows) + 7) // 8 * 8
    words = np.zeros((len(rows), w), np.int64)
    seq = np.zeros((len(rows), n, 2 + len(LEXICAL)), np.int64)
    seq[:, :, 1] = -1
    for i, (ids, s) in enumerate(rows):
        words[i, :len(ids)] = ids
        seq[i, :len(s)] = s
    seq = torch.as_tensor(seq, device=device)
    return torch.as_tensor(words, device=device), seq[..., 0], seq[..., 1], seq[..., 2:]


class Pretraining(nn.Module):
    def __init__(self, vocab_size, channels, classes, tiny=False):
        super().__init__()
        self.encoder = TextEncoder(vocab_size, channels, tiny)
        self.phone = nn.Linear(channels, vocab_size)
        self.word = nn.Linear(128, classes)

    def objective(self, batch, spellings, word_class, features=None, hide=None):
        """Masked phone and word cross-entropies, and per head [correct, targets, masked] counts."""
        ids, tokens, owner, lexical = batch
        if hide is None:
            hide = (torch.rand_like(ids, dtype=torch.float) < 0.17) & (ids != 0)
        spelling = spellings[ids].masked_fill(hide[:, :, None], 0)
        spelling[:, :, 0].masked_fill_(hide, HIDDEN_WORD)
        mask = (hide.gather(1, owner.clamp_min(0)) | (torch.rand_like(tokens, dtype=torch.float) < 0.10)) & (owner >= 0)
        lexical = lexical.masked_fill(mask[:, :, None], 0)
        # Each optional column (part of speech, rarity, boundary) is dropped for 15% of the sentences.
        lexical[:, :, 3:] *= torch.rand((len(ids), 1, len(LEXICAL) - 3), device=ids.device) >= 0.15
        words = self.encoder.word_states(spelling, features)
        phones = self.encoder.phone_states(tokens.masked_fill(mask, SYMBOL_TO_ID[UNK]), lexical, owner, words)
        losses, counts = [], []
        for head, states, targets, select in ((self.phone, phones, tokens, mask), (self.word, words, word_class[ids], hide)):
            target = targets[select]
            logits = head(states[select]).float()
            valid = target != -100
            losses.append(F.cross_entropy(logits, target, reduction="sum") / valid.sum().clamp_min(1))
            counts.extend([(logits.argmax(-1) == target).sum(), valid.sum(), select.sum()])
        return sum(losses), torch.stack(counts)


def train(args):
    from .config import Config
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    with open(args.corpus, "rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1048576), b""):
            digest.update(chunk)
        f.seek(0)
        corpus = pickle.load(f)
    if corpus["frontend"] != frontend_fingerprint():
        raise ValueError(f"{args.corpus} was prepared by another front end; prepare it again")
    spellings = torch.tensor([word_bytes(w) for w in corpus["words"]], device=args.device)
    word_class = torch.full((len(corpus["words"]),), -100, dtype=torch.long)
    for j, (word, _) in enumerate(Counter(i for words, _ in corpus["train"] for i in words).most_common(args.classes)):
        word_class[word] = j
    word_class = word_class.to(args.device)
    c = Config()
    from . import tiny
    identity = tiny.fingerprint() if args.tiny else ''
    bert = tiny.get(identity, args.device) if identity else None
    model = Pretraining(c.vocab_size, c.channels, args.classes, bool(identity)).to(args.device)

    def objective(rows):
        batch = collate(rows, args.device)
        features = hide = None
        if bert is not None:
            # Replace whole hidden words before contextualization: zeroing just
            # their pooled outputs would leak the answers through neighbours.
            hide = torch.rand(batch[0].shape) < 0.17
            items = [([corpus['words'][i] for i in ids], seq[:, 0], seq[:, 1], mask)
                     for (ids, seq), mask in zip(rows, hide)]
            features = bert.encode(items)
            hide = hide.to(args.device) & (batch[0] != 0)
        return model.objective(batch, spellings, word_class, features, hide)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, fused=args.device.startswith("cuda"))
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    for step in range(1, args.steps + 1):
        rows = [corpus["train"][i] for i in rng.integers(len(corpus["train"]), size=args.batch)]
        optimizer.param_groups[0]["lr"] = args.learning_rate * min(step / 250, 1) * (0.15 + 0.85 * (1 + math.cos(math.pi * step / args.steps)) / 2)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16, enabled=args.device.startswith("cuda")):
            loss, _ = objective(rows)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % 250 == 0:
            print(json.dumps(dict(step=step, loss=loss.item(), seconds=time.monotonic() - start)), flush=True)
        if step % 1000 == 0 or step == args.steps:
            partial = args.output / "encoder.tmp"
            torch.save({"encoder": model.encoder.state_dict(), "tiny_sha256": identity, "corpus_sha256": digest.hexdigest(),
                        "frontend": frontend_fingerprint(), "step": step}, partial)
            partial.replace(args.output / "encoder.pt")
    model.eval()
    torch.manual_seed(args.seed + 1)
    counts = torch.zeros(6, device=args.device, dtype=torch.long)
    validation = corpus["validation"]
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=args.device.startswith("cuda")):
        for i in range(0, len(validation), args.batch):
            counts += objective(validation[i:i + args.batch])[1]
    phone, word = counts[:3].tolist(), counts[3:].tolist()
    print(json.dumps(dict(masked_phone_accuracy=phone[0] / max(phone[1], 1), masked_word_accuracy=word[0] / max(word[1], 1))))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("sentences", type=Path, nargs="+")
    p.add_argument("--validation", type=Path, nargs="*", default=[], help="Speech manifests whose texts are held out")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-tokens", type=int, default=96)
    p.add_argument("--max-words", type=int, default=24)
    t = commands.add_parser("train")
    t.add_argument("corpus", type=Path)
    t.add_argument("output", type=Path)
    t.add_argument("--tiny", action="store_true", help="use frozen PIZZA_TINY word features")
    t.add_argument("--device", default="cuda")
    t.add_argument("--steps", type=int, default=40000)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--learning-rate", type=float, default=4e-4)
    t.add_argument("--classes", type=int, default=4096)
    t.add_argument("--seed", type=int, default=181)
    args = parser.parse_args()
    (prepare if args.command == "prepare" else train)(args)


if __name__ == "__main__":
    main()
