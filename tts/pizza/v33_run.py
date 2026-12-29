"""One local, resumable entry point for v33. Does not rent a machine or fetch any models.

See scripts/V33.md for setup. A prepared workspace needs only --root to train.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch

from . import tiny
from .text import LANGUAGE, frontend_fingerprint
from .v33 import SCHEDULE
from .v33_data import digest
from .v33_renderer import TOTAL as RENDERER_STEPS


def invoke(*command):
    argv = [str(x) for x in command]
    print("+", argv, flush=True)
    subprocess.run(argv, check=True)


def python(*args):
    invoke(sys.executable, "-u", *args)


def check_selection(labels, legacy):
    metadata = json.loads((labels / "annotations.json").read_text())
    if not metadata.get("complete"):
        raise ValueError("incomplete labels")
    report = metadata.get("filter")
    if not report or report["settings"]["profile"] not in ("recall", "balanced"):
        if not legacy:
            raise ValueError("run pizza.filter_data first, or explicitly select --legacy-unfiltered for reproduction")
    elif legacy:
        raise ValueError("--legacy-unfiltered requires original labels, not a filtered view")
    if report and report["train_sha256"] != digest(labels / "train.jsonl"):
        raise ValueError("training selection changed after filtering")


def prepare(args, data):
    if not (args.labels and args.yap and args.tiny):
        raise ValueError("preparation requires --labels, --yap and --tiny")
    if (data / "manifest.json").exists():
        raise FileExistsError("prepared dataset already exists; use a fresh root to rebuild")
    check_selection(args.labels, args.legacy_unfiltered)
    (data / "tiny").mkdir(exist_ok=True, parents=True)
    for f in ("config.json", "vocab.txt", "model.safetensors", "tokenizer_config.json", "factors.pt"):
        # Stock BERTs lack the last two; pizza.bert writes them.
        if f not in ("tokenizer_config.json", "factors.pt") or (args.tiny / f).exists():
            shutil.copyfile(args.tiny / f, data / "tiny" / f)
    # Never mix an older eng_sentences.jsonl into this corpus. A single current
    # export is authoritative. The held-out recording texts are excluded by key.
    validation = args.labels / "validation.jsonl"
    python("-m", "pizza.encoder", "prepare", args.yap, "--validation", validation, "--output", data / "text.pkl")
    python("-m", "pizza.v33_data", args.labels, data, *(["--limit", 64] if args.smoke else []))
    record_sources(data, args.yap, validation)


def record_sources(data, yap, validation):
    path = data / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest.update(yap_sha256=digest(yap), validation_sha256=digest(validation), text_sha256=digest(data / "text.pkl"))
    manifest["train_sha256"] = digest(validation.parent / "train.jsonl")
    manifest["filter"] = json.loads((validation.parent / "annotations.json").read_text()).get("filter")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2))
    tmp.replace(path)


def train(args, data, out):
    manifest = data / "manifest.json"
    signed = json.loads(manifest.read_text())
    identity = tiny.fingerprint()
    if (
        signed["smoke"] != args.smoke
        or signed["tiny_sha256"] != identity
        or signed["frontend"] != frontend_fingerprint()
        or signed["text_sha256"] != digest(data / "text.pkl")
    ):
        raise ValueError("wrong or stale training data")
    if not args.smoke and not signed.get("yap_sha256"):
        raise ValueError("production data lacks Yap provenance")
    if args.yap and not args.smoke and digest(args.yap) != signed["yap_sha256"]:
        raise ValueError("stale text cache; rebuild using a fresh root")
    if args.labels and not args.smoke and digest(args.labels / "validation.jsonl") != signed["validation_sha256"]:
        raise ValueError("stale validation split")
    if args.labels and signed.get("train_sha256") and digest(args.labels / "train.jsonl") != signed["train_sha256"]:
        raise ValueError("different training selection; use a fresh root")
    out.mkdir(parents=True, exist_ok=True)
    common = ["--device", args.device]
    if args.smoke:
        common.extend(["--steps", 2, "--batch", 4])
    parents = {}
    for stage in ("encoder", *SCHEDULE, "renderer"):
        path = out / ("renderer/inference.pt" if stage == "renderer" else stage + ".pt")
        final = (
            (4 if stage == "renderer" else 2)
            if args.smoke
            else (10000 if stage == "encoder" else RENDERER_STEPS if stage == "renderer" else SCHEDULE[stage][0])
        )
        done = False
        if path.exists():
            state = torch.load(path, map_location="cpu", weights_only=True)
            if stage == "renderer":
                valid = state["codec_sha256"] == parents["codec.pt"]
            elif stage == "encoder":
                valid = state["tiny_sha256"] == identity and state["corpus_sha256"] == signed["text_sha256"]
            else:
                valid = (
                    state["version"] == "v33"
                    and state["stage"] == stage
                    and state["parents"] == parents
                    and state["manifest_sha256"] == digest(manifest)
                    and state["steps"] == final
                )
            if not valid or state["step"] > final:
                raise ValueError(f"unrelated checkpoint: {path}")
            done = state["step"] == final
            del state
        if done:
            print("Verified completed", stage, flush=True)
        elif stage == "encoder":
            python(
                "-m",
                "pizza.encoder",
                "train",
                data / "text.pkl",
                out,
                "--tiny",
                *([] if args.smoke else ["--steps", final]),
                *common,
            )
        elif stage == "renderer":
            python(
                "-m",
                "pizza.v33_renderer",
                "--data",
                data / "train.pt",
                "--codec",
                out / "codec.pt",
                "--output",
                out / "renderer",
                "--device",
                args.device,
                *(["--smoke"] if args.smoke else []),
            )
        else:
            resume = ["--resume"] if (out / f"{stage}.training.pt").exists() else []
            python("-m", "pizza.v33", "--stage", stage, "--data", data, "--out", out, *common, *resume)
        parents[stage + ".pt"] = digest(path)
        if stage == args.through:
            break


def publish(args, data, out):
    """The voice for typed text: a copy of the shared encoder adapted to the public front end, without yap's hints.
    Pronunciation heads first learn which reading of an ambiguous spelling its sentence asks for."""
    if not (args.yap and args.labels):
        raise ValueError("public adaptation requires --yap and --labels")
    parts = [("codec", "codec.pt"), ("student", "student.pt"), ("corrector", "corrector.pt"), ("renderer", "renderer/inference.pt")]
    export = ["scripts/export_v33.py", *(x for name, file in parts for x in ("--" + name, out / file)), "--int8"]
    # The unadapted voice, which reads yap's grams.
    voice, heads, student = out / "yap-int8.safetensors", out / "heteronyms/heads.safetensors", out / "public-encoder.safetensors"
    python(*export, "--out", voice)
    invoke("cargo", "build", "--manifest-path", "runtime/Cargo.toml", "--release", "--example", "pizza_frontend")
    invoke("cargo", "build", "--manifest-path", "frontends/Cargo.toml", "--release", "--example", "pairs")
    headed, reads = [], []
    # A language without a list has no spellings that context decides.
    if Path(f"pizza/heteronyms/{LANGUAGE}.json").exists():
        if not heads.exists():
            python("scripts/train_heteronyms.py", "--language", LANGUAGE, "--out", heads.parent, "--voice", voice,
                   *(["--known", args.known] if args.known else []), "--text", args.yap, *args.text)
        reader = out / "reader-int8.safetensors"
        headed, reads = ["--heteronyms", heads], ["--heads", heads, "--voice", reader]
        python(*export, *headed, "--out", reader)
    # The exporter validates the speech, BERT and classifier digests on reuse.
    if not student.exists():
        smoke = ["--steps", 2, "--batch", 4, "--limit", 64, "--held-out", 4] if args.smoke else []
        python("-m", "pizza.adapt_public", "--teacher", out / "codec.pt", "--corpus", args.yap,
               "--validation", args.labels / "validation.jsonl", "--output", student, "--device", args.device,
               *reads, *smoke)
    python(*export, "--public-encoder", student, *headed, "--out", out / "public-int8.safetensors")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    for name in ("tiny", "labels", "yap"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--known", type=Path, help="ambiguous spellings people have labelled (scripts/train_heteronyms.py)")
    p.add_argument("--text", type=Path, nargs="*", default=[], help="web text with ambiguous spellings to label, a sentence or two per line")
    p.add_argument("--device", default="cuda")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--legacy-unfiltered", action="store_true", help="prepare from legacy labels without local filtering")
    p.add_argument("--through", choices=["prepare", "encoder", *SCHEDULE, "renderer", "public"], default="renderer")
    args = p.parse_args()
    data, out = args.root / "data", args.root / "out"
    os.environ["PIZZA_TINY"] = str((data / "tiny").resolve())
    os.environ["HF_HUB_OFFLINE"] = "1"
    if not (data / "manifest.json").exists():
        prepare(args, data)
    if args.through != "prepare":
        train(args, data, out)
    if args.through == "public":
        publish(args, data, out)


if __name__ == "__main__":
    main()
