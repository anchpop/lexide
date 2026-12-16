#!/usr/bin/env bash
set -eu
mkdir -p local
cd local
for f in linnet-en-35m.fp16.safetensors tokenizer.model linnet-en-f1.npy; do
    curl -fLsS --retry 3 "https://github.com/VoxRT/LinnetTTS/releases/download/weights-v2/$f" -o "$f"
done
sha256sum -c <<'HASHES'
c532bb167f7b676357dc06ef40270b933c1e45a02de9187b112afb717673f0e3  linnet-en-35m.fp16.safetensors
359994b0d226d0aa0b13d3a8401d6ad064ef2605b338ab7283bc64a67696850d  tokenizer.model
fa3496447599a5a2f8075168c9795b8b8dc3f30490a35c0b4ad79c5aaf376145  linnet-en-f1.npy
HASHES
