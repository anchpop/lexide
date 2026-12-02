"""Synthesize script rows (with ``grams``) to WAV files. A row's ``speaker``, ``take`` and ``pitch_range``, where it
has them, override the options (a listening panel).

    python -m pizza.speak --checkpoint runs/renderer/inference.pt --script data/eng_script.jsonl --split validation --output out/x
"""

import argparse
import json
from pathlib import Path
import time
import numpy as np
import soundfile as sf
import torch

from .config import Config, check_format
from .encoder import word_bytes
from .model import Pizza
from .text import frontend_fingerprint, frontend_identity, tokenize


def load_model(path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    check_format(state, path)
    if state["frontend"]["fingerprint"] != frontend_fingerprint():
        raise ValueError(f"{path} was trained with another front end (language {state['frontend'].get('language')}, version "
                         f"{state['frontend'].get('version', 1)}; this process reads {frontend_identity()['language']}, version "
                         f"{frontend_identity()['version']}): set PIZZA_LANGUAGE to its language, or retrain it")
    model = Pizza(Config.from_dict(state["config"]))
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval()


def inputs(model, grams, device="cpu"):
    """Tokenized grams -> (tokens, owner, lexical, spelling) for one sentence."""
    p = tokenize(grams)
    if not p.words or len(p) > model.config.max_tokens:
        raise ValueError("no words, or more tokens than the model reads")
    return (torch.tensor([p.ids], device=device), torch.tensor([p.word], device=device), torch.tensor([p.lexical()], device=device),
            torch.tensor([[word_bytes(w) for w in p.words]], device=device))


def speak(model, grams, device="cpu", speaker=None, take=0, seed=0, pitch_range=1.0, speed=1.0):
    """``speaker``: a name from the model's configuration (default: its first). ``take`` seeds the reading (None: the
    central one), ``seed`` the source noise and cycle jitter. Returns the audio, leading silence trimmed and peak
    normalized, and the durations."""
    speaker = torch.tensor([model.config.speakers.index(speaker or model.config.speakers[0])], device=device)
    tokens, owner, lexical, spelling = inputs(model, grams, device)
    text, controls, style, durations = model.prepare(tokens, owner, lexical, spelling, speaker, take, pitch_range, speed)
    audio = torch.cat(list(model.chunks(text, controls, style, seed)), 1)[0].cpu().numpy()
    audio = audio[leading_silence(audio, durations[0].cpu().numpy(), tokens[0].tolist(), model) * model.config.hop:]
    return audio * min(1.0, 0.99 / max(float(np.abs(audio).max()), 1e-9)), durations


def leading_silence(audio, durations, ids, model, margin=4, floor_db=-50.0):
    """Frames of silence to skip before playback: up to ``margin`` frames before
    the earlier of the first phone (as predicted) and the first two frames in a
    row above ``floor_db`` dBFS, so a quiet initial fricative or a breath before
    it is kept. The model predicts about 280 ms of leading silence (Gemini's
    recordings have it); this saves about 220 ms of latency."""
    hop = model.config.hop
    first_phone = int(durations[:next(i for i, t in enumerate(ids) if bool(model.phone_tokens[t]))].sum())
    frames = len(audio) // hop
    level = 10 * np.log10(np.maximum(np.mean(audio[:frames * hop].reshape(frames, hop) ** 2, axis=1), 1e-12))
    loud = np.flatnonzero((level[:-1] > floor_db) & (level[1:] > floor_db))
    return max(0, min(first_phone, int(loud[0]) if len(loud) else first_phone) - margin)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--script", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--speaker", help="one of the checkpoint's speakers (default: its first)")
    parser.add_argument("--pitch-range", type=float, default=1.0)
    parser.add_argument("--take", type=int, default=0, help="another take, another reading of every sentence")
    args = parser.parse_args()
    model = load_model(args.checkpoint, args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(args.script, encoding="utf-8")]
    rows = [r for r in rows if args.split is None or r.get("split") == args.split][:args.limit]
    seconds = compute = 0.0
    with open(args.output / "manifest.jsonl", "w", encoding="utf-8") as manifest:
        for n, row in enumerate(rows):
            start = time.perf_counter()
            audio, _ = speak(model, row["grams"], args.device, row.get("speaker", args.speaker), take=row.get("take", len(rows) * args.take + n),
                             pitch_range=row.get("pitch_range", args.pitch_range))
            compute += time.perf_counter() - start
            seconds += len(audio) / model.config.sample_rate
            filename = f"{row.get('id', n)}.wav"
            sf.write(args.output / filename, audio, model.config.sample_rate)
            manifest.write(json.dumps({**row, "wav": filename}, ensure_ascii=False) + "\n")
    print(f"{len(rows)} clips, {seconds:.1f} s of audio in {compute:.1f} s ({seconds / max(compute, 1e-9):.0f}x real time on {args.device})")


if __name__ == "__main__":
    main()
