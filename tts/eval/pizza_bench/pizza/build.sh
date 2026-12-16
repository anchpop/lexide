#!/usr/bin/env bash
# Build once, separately from the serialized benchmark.
set -euo pipefail
runtime=$(realpath "${1:?path to tts/runtime}")
target=${CARGO_TARGET_DIR:-$runtime/target}
cargo build --manifest-path "$runtime/Cargo.toml" --release --example pizza --locked
deps=$target/release/deps
rustc --edition 2024 -C opt-level=3 -C panic=abort -L "dependency=$deps" \
  --extern "lexide_tts=$deps/liblexide_tts.rlib" "$(dirname "$0")/bench.rs" -o "${2:-./pizza-bench}"
