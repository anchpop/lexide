"""Render the listening panel with each item's speaker, pitch range and take."""

import argparse
import json
from pathlib import Path

import soundfile as sf
import torch

from pizza.speak import COMMA_PAUSE, STOP_PAUSE, leading_silence, load_model


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "items", "inputs", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    model = load_model(args.checkpoint)
    args.output.mkdir(parents=True, exist_ok=True)
    items = json.loads(args.items.read_text())
    inputs = json.loads(args.inputs.read_text())
    for number, (item, row) in enumerate(zip(items, inputs, strict=True), 1):
        if item["id"] != row["id"] or item["seeds"][0] != row["take"]:
            raise ValueError(f"panel metadata differs at item {number}")
        tokens = torch.tensor(row["tokens"])
        speaker = model.config.speakers.index(item["speaker"])
        audio, _, info = model.synthesize(
            tokens,
            torch.tensor(row["lexical"]),
            torch.tensor([tokens.shape[1]]),
            torch.tensor([speaker]),
            take=row["take"],
            pitch_range=row["pitch_range"],
            comma_pause=COMMA_PAUSE,
            stop_pause=STOP_PAUSE,
        )
        samples = audio[0].numpy()
        trim = leading_silence(samples, info["durations"][0].numpy(), tokens[0].tolist(), model)
        sf.write(
            args.output / f"{number:02}-{item['id']}.wav", samples[trim * model.config.hop :], model.config.sample_rate
        )


if __name__ == "__main__":
    main()
