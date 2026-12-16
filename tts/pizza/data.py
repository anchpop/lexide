"""Training data: the annotation manifest, acoustic feature files and phonation labels, joined.

Tokens, their features (``pizza.text.LEXICAL``), word spellings and durations come from an annotation manifest
written by ``pizza.build``; pitch, voicing, frame states and cycle jitter from the ``pizza.labels`` sidecars next to
it; the waveform and energy from the feature files the labels' ``annotations.json`` points to.
"""

import bisect
import collections
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from .encoder import word_bytes
from .model import REGIONS, word_owner
from .text import LANGUAGE, LEXICAL, PHONE_IDS, frontend_fingerprint


def reading(owner, durations, pitch, voice):
    """A recording's reading [2 * REGIONS] (``pizza.model``): per region the mean log(1 + phone length) and the mean
    log pitch over confidently voiced frames. A region without voiced frames takes its neighbours' pitch."""
    valid = owner >= 0
    rank = (np.cumsum(valid) - 1).clip(0) / max(1, valid.sum() - 1)
    weights = (1 - abs(rank[:, None] * (REGIONS - 1) - np.arange(REGIONS))).clip(0) * valid[:, None]
    frames = np.repeat(weights, durations, axis=0)

    def average(w, values):
        sums = w.sum(0)
        y = w.T @ values / sums.clip(1e-5)
        good = np.flatnonzero(sums)
        return np.interp(np.arange(REGIONS), good, y[good]) if len(good) else y
    return np.stack((average(weights, np.log1p(durations.astype(float))),
                     average(frames * (voice[:, None] > 0.7), pitch)), axis=1).flatten().astype(np.float32)


class Dataset:
    def __init__(self, manifest, config):
        self.manifest = Path(manifest)
        self.labels = self.manifest.parent
        metadata_path = self.labels / "annotations.json"
        if not metadata_path.exists():
            raise ValueError("not a labelled annotation manifest (pizza.labels writes one)")
        metadata = json.loads(metadata_path.read_text())
        if not metadata.get("complete"):
            raise ValueError("annotation run is incomplete")
        self.annotation = metadata["fingerprint"]
        self.root = self.labels / metadata["acoustic_root"]   # relative to the manifest
        self.labels = self.labels / metadata.get("label_root", ".")
        # Physical LF-delimited records: Unicode separators inside text are data.
        self.rows = [json.loads(line) for line in self.manifest.read_text(encoding="utf-8").split("\n") if line.strip()]
        self.config = config
        if not self.rows:
            raise ValueError("empty dataset")
        frontend = frontend_fingerprint()
        for row in self.rows:
            if "durations" not in row or row.get("frontend") != frontend:
                raise ValueError(f"tokens were produced by a different front end (this one is {LANGUAGE}'s, PIZZA_LANGUAGE); re-run annotation")
            if row.get("acoustic") != config.acoustic_fingerprint:
                raise ValueError("acoustic feature settings differ from this configuration")
            if row.get("annotation") != self.annotation:
                raise ValueError("manifest rows come from a different annotation run")
            if not len(row["tokens"]) == len(row["durations"]) == len(row["lexical"]):
                raise ValueError(f"token/duration length mismatch: {row['id']}")
            if len(row["words"]) != 1 + max(word_owner(torch.tensor(row["tokens"])).tolist(), default=-1):
                raise ValueError(f"words do not match the phone groups: {row['id']}")
            if any(not 0 <= v < size for features in row["lexical"] for v, size in zip(features, LEXICAL.values(), strict=True)):
                raise ValueError(f"lexical feature out of range: {row['id']}")
            if sum(row["durations"]) != row["frames"] or min(row["durations"]) < 0:
                raise ValueError(f"durations do not cover the frames exactly: {row['id']}")
            if any(d < 1 for t, d in zip(row["tokens"], row["durations"]) if t in PHONE_IDS):
                raise ValueError(f"phoneme without frames: {row['id']}")
            if not 0 < len(row["tokens"]) <= config.max_tokens or not 0 < row["frames"] <= config.max_frames:
                raise ValueError(f"utterance exceeds model limits: {row['id']}")
            if max(row["tokens"]) >= config.vocab_size or min(row["tokens"]) < 1 or row["speaker"] not in config.speakers:
                raise ValueError(f"invalid token or speaker {row['speaker']!r} (the configuration's: {config.speakers}): {row['id']}")
        ids = [r["id"] for r in self.rows]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate IDs in manifest")
        identity = hashlib.sha256(self.manifest.read_bytes())
        for row in self.rows:
            identity.update(hashlib.sha256(self.sidecar(row).read_bytes()).digest())
        self.fingerprint = identity.hexdigest()
        self.lengths = [r["frames"] for r in self.rows]
        self.token_counts = [len(r["tokens"]) for r in self.rows]
        self.speakers = [r["speaker"] for r in self.rows]
        self._cache = {}

    def sidecar(self, row):
        return (self.labels / row["path"]).with_suffix(".npz")

    def __len__(self):
        return len(self.rows)

    def preload(self, workers=8):
        """Read every clip into memory up front (about 10 ms each otherwise lands on the first training steps)."""
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(self.__getitem__, range(len(self))))

    def __getitem__(self, index):
        if index not in self._cache:
            self._cache[index] = self.load_item(index)
        return self._cache[index]

    def load_item(self, index):
        row, c = self.rows[index], self.config
        path = (self.root / row["path"]).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError("feature file escapes the acoustic root")
        stored = torch.load(path, map_location="cpu", weights_only=True)
        t = row["frames"]
        if stored["prosody"].shape != (t, 3) or stored["wave"].shape != (t * c.hop,):
            raise ValueError(f"feature dimensions differ from the manifest: {path.name}")
        with np.load(self.sidecar(row)) as side:
            pitch, voice, state, jitter = (side[k] for k in ("pitch", "voice", "state", "jitter"))
        if not len(pitch) == len(state) == t:
            raise ValueError(f"labels differ from the manifest: {row['id']}")
        tokens, lexical, durations = (torch.tensor(row[key], dtype=torch.long) for key in ("tokens", "lexical", "durations"))
        owner = word_owner(tokens)
        energy = (stored["prosody"][:, 2] - c.energy_mean) / c.energy_scale
        return {
            "tokens": tokens, "owner": owner, "lexical": lexical, "durations": durations, "speaker": c.speakers.index(row["speaker"]),
            "spelling": torch.tensor([word_bytes(w) for w in row["words"]], dtype=torch.long).reshape(-1, 32),
            "wave": stored["wave"],
            # Label log pitch, voicing, normalized log energy and cycle jitter, and each frame's pizza.labels state.
            "controls": torch.stack((torch.from_numpy(pitch), torch.from_numpy(voice), energy, torch.from_numpy(jitter)), -1).float(),
            "state": torch.from_numpy(state).long(),
            "reading": torch.from_numpy(reading(owner.numpy(), durations.numpy(), pitch, voice)),
        }


def collate(items, shape=None):
    """A padded batch on the CPU: to the longest item, or to ``shape`` (a sampler's fixed tokens and frames).
    ``host`` repeats the lengths and the longest window every item fits, for shapes decided without the GPU."""
    tokens = shape["tokens"] if shape else max(x["tokens"].numel() for x in items)
    frames = shape["frames"] if shape else max(len(x["state"]) for x in items)
    words = max(len(x["spelling"]) for x in items)
    hop = items[0]["wave"].numel() // len(items[0]["state"])

    def pad(key, size, fill=0):
        out = items[0][key].new_full((len(items), size, *items[0][key].shape[1:]), fill)
        for row, item in zip(out, items):
            row[:len(item[key])] = item[key]
        return out
    batch = {key: pad(key, tokens) for key in ("tokens", "lexical", "durations")}
    batch.update(owner=pad("owner", tokens, -1), spelling=pad("spelling", words), wave=pad("wave", frames * hop),
                 **{key: pad(key, frames) for key in ("controls", "state")})
    batch["frame_lengths"] = torch.tensor([len(x["state"]) for x in items])
    batch["speakers"] = torch.tensor([x["speaker"] for x in items])
    batch["reading"] = torch.stack([x["reading"] for x in items])
    shortest = shape["shortest"] if shape else int(batch["frame_lengths"].min())
    return {**batch, "host": {"shortest": shortest}}


def pin(batch):
    return {key: value if key == "host" else value.pin_memory() for key, value in batch.items()}


def to_device(batch, device):
    """Pinned (``pin``) batches copy without making the CPU wait."""
    return {key: value if key == "host" else value.to(device, non_blocking=True) for key, value in batch.items()}


class TemperedSampler:
    """Items drawn with replacement: group g (a voice) gets a share of the draws
    proportional to its total ``sizes`` to the power ``alpha``, spread evenly
    over its items. alpha 1 is uniform by size, 0 gives every group the same
    share; between, as multilingual ASR balances languages, a small group is
    seen more often than its size alone would give without being repeated as
    often as a large one is seen. ``shares``: each group's expected share of the draws."""

    def __init__(self, groups, sizes, alpha, seed):
        totals, counts = collections.Counter(), collections.Counter(groups)
        for group, size in zip(groups, sizes, strict=True):
            totals[group] += size
        weight = {g: totals[g] ** alpha for g in totals}
        self.shares = {g: weight[g] / sum(weight.values()) for g in sorted(totals)}
        cdf = torch.tensor([self.shares[g] / counts[g] for g in groups], dtype=torch.float64).cumsum(0)
        self.cdf = cdf / cdf[-1]
        self.generator = torch.Generator().manual_seed(seed)

    def draw(self, count):
        """``count`` item indices, a LongTensor."""
        u = torch.rand(count, generator=self.generator, dtype=torch.float64)
        return torch.searchsorted(self.cdf, u).clamp(max=len(self.cdf) - 1)


class BucketSampler:
    """Random batches of fixed shapes, drawn with replacement (``TemperedSampler``
    over ``groups``, each utterance's speaker; by frames).

    Utterances fall into ``buckets`` length ranges of about equal counts. Each
    bucket has one shape: frames and tokens padded to its longest utterance,
    ``max_batch`` utterances (fewer when that would exceed ``frame_budget``
    padded frames), and ``shortest``, its shortest utterance (the longest window
    every batch from it fits). A drawn utterance waits in its bucket until that
    bucket has a full batch. A handful of shapes is what lets the training step
    be replayed from CUDA graphs; the weights only change which utterances are
    drawn, never a shape. The generator state and the waiting utterances are
    checkpointed, so a resumed run sees the same data.
    """

    def __init__(self, lengths, tokens, groups, frame_budget, max_batch, seed, alpha, buckets=16):
        order = sorted(range(len(lengths)), key=lambda i: (lengths[i], tokens[i]))
        buckets = min(buckets, len(order))
        self.bucket, self.shapes = [0] * len(order), []
        ends = [(k + 1) * len(order) // buckets for k in range(buckets)]
        # One more shape where it restores the most frames to short sentences: the shortest bucket's windows are only as
        # long as its shortest utterance.
        floor = lengths[order[0]]
        cut = max(range(1, ends[0]), key=lambda i: (lengths[order[i]] - floor) * (ends[0] - i), default=0)
        ends = ([cut] if cut and lengths[order[cut]] > floor else []) + ends
        ordered_lengths = [lengths[i] for i in order]
        top = ends[-2] if len(ends) > 1 else 0
        ends = sorted(set(ends) | {i for limit in (1000, 1350, 1800)
                                   if top < (i := bisect.bisect_right(ordered_lengths, limit)) < len(order)})
        for k, (begin, end) in enumerate(zip([0, *ends], ends)):
            members = order[begin:end]
            for i in members:
                self.bucket[i] = k
            frames = max(lengths[i] for i in members)
            self.shapes.append({"size": max(1, min(max_batch, frame_budget // frames)), "frames": frames,
                                "tokens": max(tokens[i] for i in members), "shortest": min(lengths[i] for i in members)})
        self.items = TemperedSampler(groups, lengths, alpha, seed)
        self.generator = self.items.generator
        self.waiting = [[] for _ in self.shapes]

    def next(self):
        """(indices, shape) of the next batch."""
        while True:
            index = int(self.items.draw(1))
            k = self.bucket[index]
            self.waiting[k].append(index)
            if len(self.waiting[k]) == self.shapes[k]["size"]:
                batch, self.waiting[k] = self.waiting[k], []
                return batch, self.shapes[k]

    def state(self):
        return {"generator": self.generator.get_state(), "waiting": [list(w) for w in self.waiting]}

    def load_state(self, state):
        self.generator.set_state(state["generator"].cpu())
        self.waiting = [list(w) for w in state["waiting"]]
