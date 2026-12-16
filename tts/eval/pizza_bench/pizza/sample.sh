#!/usr/bin/env bash
set -euo pipefail
"${1:?path to target/release/examples/pizza}" "${2:?path to weights}" achernar \
  "Unfortunately the universe doesn't agree with me. We'll see which one of us is still standing when this is over." \
  | ffmpeg -v error -y -f f32le -ar 24000 -ac 1 -i - -b:a 48k "${3:-pizza.mp3}"
