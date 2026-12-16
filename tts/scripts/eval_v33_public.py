"""Audit public adaptation on held-out recordings, not just its distillation objective.

Run from tts with PYTHONPATH=.  Both public arms use the same corrected eSpeak
phones, pooled runtime BERT features and no lexical hints. Only the encoder differs.
Reload the blockwise int8 tensors into the Python reference graph, not a simulated
quantizer. The full-precision teacher gets the original annotation inputs. Compare
free-running predictions on normalized utterance time, without imposing oracle
phone durations on either model. These diagnostics are not perceptual scores.
"""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from safetensors.torch import load_file
import torch
from torch.nn import functional as F

from pizza import v33
from pizza.adapt_public import inputs, shared
from pizza.encoder import normalized
from pizza.text import tokenize
from pizza.v33_data import digest


def unpack(path):
    blocks = load_file(path)
    out = {}
    for k, v in blocks.items():
        if not k.startswith(("encoder.", "codec.", "style.", "prior.", "fix.")) or k.endswith(".scale64"):
            continue
        if v.dtype == torch.int8:
            v = (v.view(-1, 64).float() * blocks[k + ".scale64"][:, None]).reshape(v.shape)
        out[k] = v
    return out


def stack(root, weights=None):
    models = [v33.load(root / f"{name}.pt", name) for name in ("codec", "predictor", "corrector")]
    if weights is not None:
        for model, prefix in zip(models, ("", "prior.", "fix.")):
            # Posterior-only layers are absent from the export and never called.
            updates = {k: weights[prefix + k] for k in model.state_dict() if prefix + k in weights}
            missing = model.load_state_dict(updates, strict=False).missing_keys
            unused = ("codec.enc.", "codec.input.", "codec.timing.", "codec.compress.", "codec.logvar.")
            if any(not k.startswith(unused) for k in missing):
                raise ValueError(missing)
    return models


def compare(pred, target):
    # Absolute log-pitch error (semitones) on reference voiced frames only.
    duration = abs(len(pred) - len(target)) / len(target)
    warped = F.interpolate(pred.T[None], size=len(target), mode="linear", align_corners=False)[0].T
    pitch, voice, energy, _ = (warped - target).abs().unbind(-1)
    voiced = target[:, 1] > 0.5
    return dict(
        relative_duration=duration,
        voice_mae=voice.mean().item(),
        energy_mae=energy.mean().item(),
        pitch_mae_st=float(pitch[voiced].mean() * (12 / np.log(2))) if voiced.any() else np.nan,
    )


def predict(models, args):
    codec, prior, corrector = models
    h, _, c = v33.predict(codec, prior, args, corrector)
    return h[0], c[0]


def summarize(rows):
    # Paired deltas, resampling normalized sentence keys so multiple voices of
    # one sentence are not treated as independent observations.
    groups = np.unique([key for key, _, _ in rows], return_inverse=True)[1]
    rng = np.random.default_rng(33)
    n = int(groups.max() + 1)
    draws = rng.integers(n, size=(5000, n))
    result = {}
    for key in rows[0][1]:
        x = np.asarray([[a[key], b[key]] for _, a, b in rows])
        ok = np.isfinite(x).all(axis=1)
        if not ok.any():
            continue
        a, b = x[ok].T
        count = np.bincount(groups[ok], minlength=n)
        delta = np.bincount(groups[ok], weights=b - a, minlength=n)
        denominator = count[draws].sum(1)
        boot = delta[draws].sum(1)[denominator > 0] / denominator[denominator > 0]
        result[key] = dict(
            n=len(a), before=a.mean(), after=b.mean(), delta_ci95=np.quantile(boot, [0.025, 0.975]).tolist()
        )
    return dict(clips=len(rows), texts=n, metrics=result)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "validation", "espeak"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    root = args.root / "out"
    data = args.root / "data"
    manifest = json.loads((data / "manifest.json").read_text())
    if digest(data / "validation.pt") != manifest["splits"]["validation"]["sha256"]:
        raise ValueError("different validation data")
    if not manifest["smoke"] and digest(args.validation) != manifest["validation_sha256"]:
        raise ValueError("validation labels changed")
    with args.validation.open(encoding="utf-8") as f:
        texts = {r["id"]: r["text"] for r in map(json.loads, f)}
    recordings = torch.load(data / "validation.pt", weights_only=True, map_location="cpu")
    teacher = stack(root)
    frozen = unpack(root / "yap-int8.safetensors")
    public = unpack(root / "public-int8.safetensors")
    if frozen.keys() != public.keys() or any(
        not torch.equal(v, public[k]) for k, v in frozen.items() if not k.startswith("encoder.")
    ):
        raise ValueError("non-encoder weights changed")
    arms = [stack(root, w) for w in (frozen, public)]
    scores, hidden, responses = [], [], {}
    command = ["node", "scripts/pizza_frontend.mjs", root / "public-int8.safetensors", args.espeak]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8") as proc:
        for row in recordings:
            text = texts[row["id"]]
            key = normalized(text)
            if text not in responses:
                print(json.dumps({"text": text}), file=proc.stdin, flush=True)
                responses[text] = json.loads(proc.stdout.readline())
            response = responses[text]
            s = tokenize(response["corrected"])
            features = torch.tensor(response["features"], dtype=torch.float32)
            teacher_inputs, _, _ = v33.batch([row], "cpu")
            public_inputs = [v[None] for v in (*inputs(s, public=True), features)] + [teacher_inputs[-1]]
            h, reference = predict(teacher, teacher_inputs)
            alignment = shared(row["tokens"].tolist(), s.ids)
            aligned = len(alignment) >= 0.9 * max(len(row["tokens"]), len(s))
            pair, states = [], []
            for arm in arms:
                y, c = predict(arm, public_inputs)
                pair.append(
                    {
                        name + "_" + k: v
                        for name, target in [("teacher", reference), ("speech", row["controls"])]
                        for k, v in compare(c, target).items()
                    }
                )
                if aligned:
                    i, j = zip(*alignment)
                    states.append(
                        dict(
                            relative_mse=float(
                                (h[list(i)] - y[list(j)]).square().sum() / h[list(i)].square().sum().clamp_min(1e-8)
                            )
                        )
                    )
            scores.append((key, *pair))
            if aligned:
                hidden.append((key, *states))
    if proc.returncode:
        raise RuntimeError("runtime failed")
    print(
        json.dumps(
            dict(
                controls=summarize(scores),
                aligned_encoder=summarize(hidden),
                student_sha256=digest(root / "public-int8.safetensors"),
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
