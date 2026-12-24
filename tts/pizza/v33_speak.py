"""Synthesize script rows (with ``grams``, and optionally ``speaker`` and ``take``) with a finished v33 run.

    python -m pizza.v33_speak --root ROOT --script script.jsonl --output out/x
"""

import argparse
import json
import os
from pathlib import Path

import soundfile as sf
import torch

from . import tiny
from .adapt_public import inputs
from .text import tokenize
from .v33 import load, load_codec, predict, text_inputs
from .v33_renderer import load_renderer


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("root", "script", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    out = args.root / "out"
    os.environ.setdefault("PIZZA_TINY", str((args.root / "data/tiny").resolve()))
    bert = tiny.get(tiny.fingerprint(), args.device)
    codec = load_codec(out / "codec.pt").to(args.device)
    student, corrector = (load(out / f"{k}.pt", k).to(args.device) for k in ("student", "corrector"))
    renderer = load_renderer(out / "renderer/inference.pt", out / "codec.pt").to(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    for n, row in enumerate(map(json.loads, open(args.script, encoding="utf-8"))):
        phones = tokenize(row["grams"])
        values = dict(zip(("tokens", "lexical", "owner", "spelling"), inputs(phones)))
        values["features"] = bert.encode([(phones.words, phones.ids, phones.word)])[0].float()
        values["speaker"] = codec.speakers.index(row.get("speaker", codec.speakers[0]))
        x = text_inputs([values], args.device)
        torch.manual_seed(row.get("take", 0))
        hidden, durations, controls = predict(codec, student, x, corrector)
        wave = renderer(hidden, x[0], durations, controls, x[-1]).squeeze().float().cpu()
        sf.write(args.output / f"{row.get('id', n)}.wav", (wave / wave.abs().max() * 0.9).numpy(), renderer.config.sample_rate)


if __name__ == "__main__":
    main()
