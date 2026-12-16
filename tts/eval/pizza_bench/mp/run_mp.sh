#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export BENCH_AUDIO=${BENCH_AUDIO:-$PWD/audio} PYTHONPATH="$PWD/source" MPLBACKEND=Agg
sha256sum -c checksums.txt
for model in piper matcha; do
    bash ../run.sh .venv/bin/python "bench_$model.py"
    mkdir -p ../clips
    cp "$BENCH_AUDIO/clips/$model.mp3" ../clips/
done
