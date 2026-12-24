# On-device speech

## Pizza v33 — training baseline

The [v33 recipe](scripts/V33.md) trains one BERT-conditioned phoneme encoder through the prosody codec stage, then freezes it for both prosody prediction and rendering. The English reference run starts from fresh Pizza weights and uses the original 44,963 training clips. A separate [prosody student](scripts/V33.md#prosody-student) then learns to vary its delivery from a larger teacher; every part that reads text shares one small BERT. That model (19.6M parameters) runs in Python; the site still serves v32. See [offline filtering](scripts/FILTERING.md) for new datasets. Compare on the same Yap annotations before evaluating the separately adapted public eSpeak model.

## Pizza v32 — English inference

The [live demo](https://anchpop.github.io/lexide/pizza/) uses Achernar in English. The [Rust runtime](runtime/src/pizza/mod.rs) loads one SafeTensors bundle shared by all six supported voices. The browser downloads 8-bit weights and expands them to FP32 on load. The demo uses eSpeak NG for phonemization. Different frontends can produce different pronunciations even when the model weights match.

BERT-Tiny and the phonetic encoder condition a deterministic predictor (v29d) that selects 32 latent values per word. The v29a decoder expands these into durations and frame controls. A learned v32 residual adjusts energy and voicing without changing timing, pitch or jitter. The v20 renderer produces mono 24 kHz audio. Inference does not need a reference recording or the VAE training encoder.

See the [browser API](web/README.md) for usage and [export and parity instructions](scripts/V32_EXPORT.md) for rebuilding from external research artifacts. The Python training commands below describe the earlier model, **not** a recipe for reproducing v32.

## Earlier Python model

Lexide trains one speech model per language. The text encoder reads phones, lexical features and each word's spelling from yap grams. A flow draws the sentence's reading: the mean phone length and pitch of four overlapping regions, seeded by the take. From the reading, the voice and each word's prominence, a convolutional head predicts phone durations and pauses. A style-conditioned LSTM then predicts pitch, voicing, energy and cycle jitter on a 256-sample grid. The decoder renders mono 24 kHz audio with a style-conditioned convolutional trunk and a complex STFT head. The head processes the bottom 65 bins individually and the upper 192 bins in groups of four. Its oscillator draws every glottal cycle's period independently (`pizza/cycles.c`, compiled with `cc` on first use) and streams with carried state.

### Training

Run the Python commands from this directory with `PYTHONPATH=.` and `PIZZA_LANGUAGE` set to the inventory language. The following paths illustrate an English run.

1. Generate clip scripts, record each speaker, fetch phonetizer frame matrices and align the clips. `scripts/language_data.py` orchestrates these stages. Its build stage uses pYIN voicing for the original alignment, then writes the training features with fixed-decoder CREPE pitch. Each manifest row carries the clip's tokens, lexical features, word spellings and durations.
2. Run `pizza.labels` with the feature directory and the DeepFry checkout containing the epoch-220 classifier. It measures pitch and cycle jitter on every clip. It fills short voicing gaps and marks frames modal, Praat-recovered, creaky or unknown. Frames no tracker confirms stay unvoiced or unknown and are never forced voiced. It writes label sidecars and manifests next to them, and the acoustic tensors stay in the feature directory.
3. Pretrain the text encoder with `pizza.encoder` on the language's sentence dump. Texts in the speech validation manifest are held out.
4. Train the reading flow, durations and frame melody with `pizza.train` from the pretrained encoder. A scaffold decoder joins for the second phase so that its reconstruction loss also shapes the text encoder's states.
5. Train the decoder from scratch with `pizza.train_renderer` on the frozen text side and prosody. It trains on short spans of corrupted label controls, using reconstruction alone for the first 4,000 updates at a high learning rate. StyleTTS 2's critics then fade in over 1,000 updates, and the run ends after 8,000 adversarial updates, about 50 minutes on an A100. To resume, repeat the invocation with the same output directory and inputs.

```sh
export PYTHONPATH=. PIZZA_LANGUAGE=eng
python -m pizza.labels features/eng_multi /path/to/DeepFry features/eng_labels
python -m pizza.encoder prepare data/eng_sentences.jsonl --validation features/eng_labels/validation.jsonl --output features/eng_text.pkl
python -m pizza.encoder train features/eng_text.pkl runs/encoder
python -m pizza.train --train features/eng_labels/train.jsonl --encoder runs/encoder/encoder.pt \
  --sample-script data/decoder_v12_validation.jsonl --output runs/text
python -m pizza.train_renderer --base runs/text/inference.pt --labels features/eng_labels/train.jsonl \
  --sample-script data/decoder_v12_validation.jsonl --output runs/renderer
```

### Synthesis

`pizza.speak` renders script rows containing grams. A row's `speaker`, `take` and `pitch_range` override the command-line options, so a listening panel is a script with those fields.

```sh
python -m pizza.speak --checkpoint runs/renderer/inference.pt --script data/decoder_v12_validation.jsonl --output out
```

The Rust runtime and the web package also support the published `.voca` bundles, which were exported from the previous StyleTTS-based model. After building the web package, `node eval/bench.mjs BUNDLE REQUESTS` times synthesis on requests containing grams and options. The language-specific frontend code and licensing notices are in [frontends](frontends/README.md), the espeak adapter is in [web-espeak](web-espeak/README.md), and the browser API and parity commands are in [web](web/README.md).
