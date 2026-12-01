# On-device speech

Lexide trains one speech model per language. The text encoder reads phones and lexical features from yap grams. The prosody predictor draws a delivery, predicts word prominence and duration, then predicts pitch, voicing and energy on a 256-sample grid. The decoder renders mono 24 kHz audio with a style-conditioned convolutional trunk and a complex STFT head. The head processes the bottom 65 bins individually and the upper 192 bins in groups of four. The source supports cycle jitter and streaming state. Predicted readings use zero cycle jitter.

## Training

Run the Python commands from this directory with `PYTHONPATH=.` and `PIZZA_LANGUAGE` set to the inventory language. The following paths illustrate an English run.

1. Generate clip scripts, record each speaker, fetch phonetizer frame matrices and align the clips. `scripts/language_data.py` orchestrates these stages. Its build stage uses pYIN voicing for the original alignment, then writes the training features with fixed-decoder CREPE pitch. Each feature set includes train and validation manifests and an acoustic fingerprint.
2. Pretrain a phoneme encoder with `pizza.phonebert`. Train durations, word prosody, delivery and the initial decoder using `pizza.train` and the aligned CREPE feature set.
3. Run `pizza.labels` with the feature directory and the DeepFry checkout containing the epoch-220 classifier. It measures phonation and cycle jitter, fills short voicing gaps, and writes decoder labels and matching manifests. The acoustic tensors stay in the original feature directory.
4. Run `pizza.train_renderer` from the inference checkpoint. This stage freezes text and prosody, corrupts short spans of decoder controls, and trains the decoder with phonation-weighted mel, speech-model, adversarial, grid consistency, harmonic, modulation and level losses. To resume, repeat the invocation with the same output directory and inputs.

```sh
export PYTHONPATH=. PIZZA_LANGUAGE=eng
features=features/eng_gemini_multi_v1_crepe
python -m pizza.train --train "$features/train.jsonl" --validation "$features/validation.jsonl" \
  --phoneme-encoder runs/phonebert/encoder.pt --output runs/voices
python -m pizza.labels "$features" /path/to/DeepFry features/eng_phonation
python -m pizza.train_renderer --base runs/voices/inference.pt --labels features/eng_phonation \
  --sample-script data/decoder_v12_validation.jsonl --output runs/renderer
```

## Synthesis and deployment

`pizza.speak` renders script rows containing grams. For a listening panel with pretokenized inputs, use `eval/panel.py CHECKPOINT ITEMS INPUTS OUTPUT`. Check the streaming source with `eval/streaming.py CHECKPOINT`.

```sh
python -m pizza.speak --checkpoint runs/renderer/inference.pt --script data/decoder_v12_validation.jsonl --output out
python scripts/export_onnx.py runs/renderer/inference.pt out/voice --weights compact
```

Compact export writes the encode, predict, melody and render graphs and a content-addressed `.voca` bundle. The Rust runtime also reads published five-stage bundles with their original ending behavior. The web package uses the same runtime through WebAssembly. After building it, `node eval/bench.mjs BUNDLE REQUESTS` times synthesis on requests containing grams and options.

Public voices can use `pizza.distill` to learn the phonemes-only frontend. The language-specific frontend code and licensing notices are in [frontends](frontends/README.md), the espeak adapter is in [web-espeak](web-espeak/README.md), and the browser API and parity commands are in [web](web/README.md).
