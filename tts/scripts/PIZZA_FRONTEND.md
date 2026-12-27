# Replaying the site's text frontend offline

From `tts/`, using Node 22+ and an exported Pizza English voice:

```sh
cargo build --manifest-path runtime/Cargo.toml --release --example pizza_frontend
printf '%s\n' '{"text":"I read the whole book."}' | \
  node scripts/pizza_frontend.mjs "$BUNDLE" "$SITE_ESPEAK_DIR"
```

Use a **trusted local copy** of the deployed `pizza/espeak-ng/` directory (`index.mjs`, its JavaScript and WebAssembly module, and dictionaries), not the system `espeak-ng`. This command imports its JavaScript and uses the site's `selectedDictionaryOnly` setting. Set `PIZZA_FRONTEND_BIN` if your Cargo target directory is nonstandard. Keep one process alive, writing and reading one JSON object per line. Invalid input yields `{"error":"..."}`; failure to initialize the frontend is fatal.

- `{"text":"..."}` runs the whole site text path. The bundle supplies its voice name, inventory, tokenizer, BERT weights and optional `heteronyms` manifest. To test an external model instead, append the `train_heteronyms.py` output path after the eSpeak directory. A supplied model **replaces** any embedded heads. Use an unmodified, headless bundle for mining. Keep the same BERT and quantization for training and release.
- `{"text":"...","grams":[...]}` takes what `frontends/` made of a text and applies the heads.
- `{"grams":[...]}` alone takes explicit Yap grams, preserving the given readings (no eSpeak or heads), like Rust `PizzaVoice::speak`. Each gram needs `words`, `pos`, `count` and `phonemes`.
- Success yields `language`, `grams` (baseline), `corrected` (gram list after confidence-gated decisions), `words` (lowercase spoken occurrences) and `features` (one 128-float array per occurrence). `words` follows **phone groups**, not written tokens: punctuation has no row, unmatched groups can have an empty spelling, and clitics may merge. Never use a position from a separately tokenized transcript without checking alignment. `--no-features` suppresses feature output, not corrections.

At inference use `PizzaVoice::speak_text` (WebAssembly `speakText`) for text. It runs BERT once, rewrites only aligned phone groups, retokenizes on a change and checks that the WordPiece context hasn't changed. Explicit `speak` grams bypass the heads. `hints: false` in the voice manifest independently zeros POS, rarity and boundary columns for adapted public encoders; prior v32 voices retain their original hints.
