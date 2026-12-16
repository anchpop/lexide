#!/usr/bin/env bash
set -euo pipefail
mkdir -p assets
fetch(){
 local repo=$1 revision=$2;shift 2
 for f; do
   local path="assets/$repo/$f"; mkdir -p "$(dirname "$path")"
   curl -fsSL --retry 3 "https://huggingface.co/$repo/resolve/$revision/$f" -o "$path"
 done
}
fetch drmhse/nano-edge-tts 89dae1dada876046ed65d99b88350609427348b7 config.json nano-edge-tts.safetensors nano_edge_tts.py
fetch sahilmahendrakar/Paradee-8M-v1.3 b569f5efb789af5ba643a44af348427242ceb784 config.json onnx/paradee_int8.onnx
fetch hexgrad/Kokoro-82M f3ff3571791e39611d31c381e3a41a3af07b4987 config.json voices/af_heart.pt kokoro-v1_0.pth
sha256sum -c assets.sha256
# Seed the official loaders' offline HF cache at the pinned public Kokoro revision.
rev=f3ff3571791e39611d31c381e3a41a3af07b4987
base=.hf/hub/models--hexgrad--Kokoro-82M
mkdir -p "$base"/{refs,snapshots}
printf %s "$rev" > "$base/refs/main"
ln -sfn "$(realpath assets/hexgrad/Kokoro-82M)" "$base/snapshots/$rev"
