# Pizza v32 English inference export

`export_v32.py` emits **one** F32 safetensors file for the Rust runtime. No training or network access. The source checkpoints and training packages are external, not in this repository. Use a trusted research tree (`$R`) containing the exact artifacts in `inputs()`, `lexide-v29d/voca` and the v20 renderer export. The optional parity check also needs `lexide-v29d` model sources and validation data, `lexide-v32` model sources and comparison files, and the BERT config. The validation pickle must be trusted.

From `tts/` with PyTorch, NumPy and safetensors installed (tested PyTorch 2.8 CPU, safetensors 0.8.0; parity uses Transformers 5.27.1):

```sh
# Use the v20 research voca package for this command only.
PYTHONPATH="$R/lexide-v20" VOCA_LANGUAGE=eng python scripts/export_pizza_renderer.py \
    "$R/lexide-lambda-v20/results/inference.pt" "$OUT"
python scripts/export_v32.py --research "$R" --renderer "$OUT/render.safetensors" \
    --out "$OUT/pizza-v32.safetensors" --parity "$OUT/parity.json"
```

Omit `--parity` for a weights-only rebuild. Omit `--renderer` only for diagnosis: the resulting partial file cannot synthesize audio. Renderer and prosody must agree on speaker order, hop and sample rate. The manifest's `sha256` identifies the **renderer checkpoint**, not the complete bundle. Verify the final printed digest separately. The initial complete export has 453 tensors (75,056,200 bytes), SHA-256 `bf7ea26de68a842cd300ddf755550b1e1cbc0e3c0ddd774fa31c6963ed326d7e`.

- `encoder`, `style`, `codec`: v29a EMA step 30000. No posterior or reconstruction encoder. The style table and text encoder are for prosody, not the waveform renderer.
- `prior`: deterministic v29d step 7000 predictor of 32 residual coordinates per word. `fix`: v32 step 5622 learned voicing/energy residual only. `render`: frozen v20 step 28000.
- `bert`: encoder only from [Google BERT-Tiny uncased](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/tree/30b0a37ccaaa32f332884b96992754e246e48c5f), Apache-2.0. Retain attribution and the license when redistributing; MLM, NSP and pooler removed, vocabulary embedded. Use ordinary uncased WordPiece per frontend word with punctuation included in attention. CLS, SEP and punctuation have owner −1. Average last-layer states over each word's pieces in F32, then round through F16 (training cache precision).
- `__metadata__.manifest`: JSON string, including the English symbol/lexical spec, `bertVocab` in ID order, stock `espeak` mapping (`en-us`), six speakers, token/frame limits, sample rate and hop. eSpeak can supply grams but is **not** the original training frontend.

`parity.json` is an array of 21 single-sentence Python reference cases, not a deployment asset. Each includes source text and grams, `seq` rows `[symbol, wordOwner, stress, tone, accent, pos, rarity, boundary]`, lowercase words, speaker index, WordPiece IDs and owners, pooled features (128/word), prior `mu` and `sd` and predicted `z` (32/word), integer durations (frames/token), `base` and corrected `controls` (four/frame: log pitch relative to 200 Hz, voicing, normalized log energy, jitter). All numeric arrays except `seq` are flat, row-major. `--parity` verifies the original cached-feature path and fresh BERT path against the selected listening set before writing fixtures. Rust parity is a separate test. The fixture uses the original grams, not an eSpeak re-phonemization.

To test the Rust renderer separately, rerun the renderer exporter after producing `parity.json`. This writes `render-parity.safetensors` from the first fixture's durations and corrected controls.

```sh
PYTHONPATH="$R/lexide-v20" VOCA_LANGUAGE=eng python scripts/export_pizza_renderer.py \
    "$R/lexide-lambda-v20/results/inference.pt" "$OUT" --parity "$OUT/parity.json"
PIZZA_RENDER_DIR="$OUT" cargo test --manifest-path runtime/Cargo.toml --release \
    --lib renderer_parity -- --ignored --nocapture
```

### Rust inference and verification

From `tts/`, after **both** exports above, run all Pizza tests, including those requiring the external weights and fixtures:

```sh
export PIZZA_WEIGHTS="$OUT/pizza-v32.safetensors" PIZZA_PARITY="$OUT/parity.json" PIZZA_RENDER_DIR="$OUT"
cargo test --manifest-path runtime/Cargo.toml --release --lib pizza:: -- --include-ignored --nocapture
```

Use absolute paths: Cargo runs the tests in `runtime/`. The tests compare tokenizer alignment, BERT states, word latents, integer durations, pre/post-correction controls on all 21 examples, renderer intermediates on one example, and the complete original-grams-to-PCM path on that example. Normal `cargo test --lib` skips the artifact-dependent checks.

For a free-text native smoke test with `espeak-ng` on PATH (mono little-endian float32, 24 kHz):

```sh
cargo run --manifest-path runtime/Cargo.toml --release --example pizza -- \
    "$PIZZA_WEIGHTS" achernar 'Would you mind opening the window before you leave?' \
    | ffplay -f f32le -ar 24000 -ac 1 -
```

`lexide_tts::pizza::PizzaVoice::load` takes the verified exported model bytes. The Rust and WebAssembly `PizzaVoice` implementations share the same inference path. `speaker` selects one of the six trained English speakers, and `seed` changes only renderer excitation. Split long text before inference (limits: 512 phone/boundary tokens, 512 WordPieces including special tokens, 3000 acoustic frames). There is no legacy sampling, forced comma pause, vowel override or ending repair.

### Optional 8-bit download

Add `--int8` to the complete `export_v32.py` invocation above and change `--out` to `$OUT/pizza-v32-int8.safetensors`. The selected checkpoints produce 21,234,040 bytes, SHA-256 `a0059b9cd0c71910f4101df222dfade78fb7bdac9a2f38d140f4c89180ff45c2` (595 entries including 142 scales). Use the same `PizzaVoice::load` and `speak` API. Keep the original F32 export for the strict reference parity tests; `--parity` produces **unquantized** Python references even with `--int8`.

Contiguous tensors of rank ≥2 with ≥4096 elements divisible by 64 are stored as `I8` in their original shape. Each consecutive group of 64 values has one positive F32 multiplier in the flat sibling tensor `<name>.scale64`: absolute maximum divided by 127 (1 for a zero block). Divide by that multiplier and round to nearest, ties to even. Other tensors stay F32. The loader expands weights once before inference. This reduces transfer and disk cache size, not the steady-state compute precision or working set.

### Optional v32 public inputs

Add `--heteronyms heads.json` to embed learned English pronunciation heads for the eSpeak path. After speech training, `pizza.adapt_public` may additionally fit both encoders on those corrected inputs. Add `--public-encoders public.safetensors` together with `--heteronyms` and `--renderer` to install the fitted encoders before optional int8 conversion. This checks the classifier file's exact SHA-256, original F32 teacher and BERT identity. The new bundle disables POS/rarity/boundary hints and projects the same 128-dimensional pooled word features into each encoder. `--parity` is for the original teacher only. Omitting both flags preserves the original export.
