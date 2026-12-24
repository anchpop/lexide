"""Prepare the clean English split from labelled recordings; no learned speech weights."""

import argparse
import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch

from . import tiny
from .config import Config
from .data import Dataset
from .text import frontend_fingerprint, LANGUAGE

SPEAKERS = ("achernar", "iapetus", "kore", "leda", "orus", "puck")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for data in iter(lambda: f.read(1048576), b""):
            h.update(data)
    return h.hexdigest()


def prepare(labels, out, limit):
    out.mkdir(exist_ok=True, parents=True)
    identity = tiny.fingerprint()
    bert = tiny.get(identity, "cpu")
    report = dict(
        language=LANGUAGE,
        speakers=SPEAKERS,
        frontend=frontend_fingerprint(),
        tiny_sha256=identity,
        smoke=bool(limit),
        splits={},
    )
    seen = set()
    for split in ("validation", "train"):
        manifest = labels / f"{split}.jsonl"
        c = Config(speakers=SPEAKERS)
        if limit:
            # A small, independently runnable slice for testing the entire pipeline.
            ds = Dataset.__new__(Dataset)
            meta = json.loads((labels / "annotations.json").read_text())
            ds.config, ds.labels = c, labels / meta.get("label_root", ".")
            ds.root = labels / meta["acoustic_root"]
            with manifest.open() as f:
                ds.rows = [json.loads(next(f)) for _ in range(limit)]
            ds.fingerprint = "smoke"
        else:
            ds = Dataset(manifest, c)
        print(split, len(ds), flush=True)

        def load(i, ds=ds):
            row = ds.rows[i]
            item = ds.load_item(i)
            item.pop("reading")
            item["id"] = row["id"]
            target = out / "wave" / (row["id"] + ".pt")
            if not target.resolve().is_relative_to((out / "wave").resolve()):
                raise ValueError("bad clip path")
            target.parent.mkdir(parents=True, exist_ok=True)
            wave = item.pop("wave").float()
            if not torch.isfinite(wave).all() or not torch.isfinite(item["controls"]).all():
                raise ValueError(row["id"])
            torch.save(wave.mul(32767).round().clamp(-32768, 32767).short(), target)
            return item

        items = []
        with ThreadPoolExecutor(8) as pool:
            for i in range(0, len(ds), 64):
                batch = list(pool.map(load, range(i, min(i + 64, len(ds)))))
                words = [row["words"] for row in ds.rows[i : i + len(batch)]]
                enc = bert.encode([(w, x["tokens"].tolist(), x["owner"].tolist()) for x, w in zip(batch, words)])
                if not torch.isfinite(enc).all():
                    raise ValueError("invalid BERT features")
                for item, h, w in zip(batch, enc, words):
                    if item["id"] in seen:
                        raise ValueError("duplicate clip")
                    seen.add(item["id"])
                    item["features"] = h[: len(w)].clone()
                items.extend(batch)
                if i % 2048 == 0:
                    print(split, len(items), flush=True)
        path = out / f"{split}.pt"
        torch.save(items, path)
        report["splits"][split] = dict(
            dataset=ds.fingerprint, count=len(items), sha256=digest(path), frames=sum(len(x["controls"]) for x in items)
        )
        del ds, items
    report["text_sha256"] = digest(out / "text.pkl")
    (out / "manifest.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    prepare(args.labels, args.output, args.limit)
