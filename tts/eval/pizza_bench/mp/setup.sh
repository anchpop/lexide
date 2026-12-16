#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p assets source
uv venv --python "${PYTHON:-3.12}"
uv pip install --index-url https://download.pytorch.org/whl/cpu --no-deps torch==2.5.1+cpu torchaudio==2.5.1+cpu
uv pip install -r requirements.txt
revision=bd4d90d93214b37f7a159cf205ae85762c2c10aa
curl -fLsS "https://codeload.github.com/shivammehta25/Matcha-TTS/tar.gz/$revision" | tar -xz --strip-components=1 -C source
(cd source && ../.venv/bin/python setup.py build_ext --inplace)
for f in matcha_ljspeech.ckpt generator_v1; do
    curl -fLsS --retry 2 "https://github.com/shivammehta25/Matcha-TTS-checkpoints/releases/download/v1.0/$f" -o "assets/$f"
done
for f in en_US-ljspeech-medium.onnx{,.json}; do
    curl -fLsS --retry 2 "https://huggingface.co/rhasspy/piper-voices/resolve/58a8b9408e89ae616f72cdef2df05ebce43aa58d/en/en_US/ljspeech/medium/$f" -o "assets/$f"
done
sha256sum -c checksums.txt
