# Pocket TTS (Kyutai)

Use the official [Pocket TTS 4.0.1 Python API](https://pypi.org/project/pocket-tts/4.0.1/) with its default sampler (one step, temperature 0.3), FP32 CPU, built-in Alba prompt, no optional dynamic quantization. The non-REfL small models and the default English model all use the October 2026 series. This replaces the older 100M January ONNX Bria five-step run, so the difference from the old chart is not an isolated speedup. The shared benchmark pins one logical CPU, **not** the two cores used in Kyutai's headline comparison. The stock generator may still use multiple worker threads on that CPU. Reuse the loaded model and initial voice state only; time each full raw-text `generate_audio` call to untrimmed mono PCM. Each fresh process sets Torch seed 42 after loading, not between requests. Generate the separate sample once, untimed, from the same defaults in another fresh process.

From this directory, on Linux x86-64, with CPython 3.14.10, FFmpeg with libmp3lame, and an empty dedicated HF cache:

```bash
python3.14 -m venv /tmp/pocket-env
source /tmp/pocket-env/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
export HF_HOME=/tmp/pocket-hf HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1
for model in pocket-2m pocket-7m pocket-18m pocket; do
  PYTHONPATH=.. python adapter.py "$model" --prepare
done
export HF_HUB_OFFLINE=1
for model in pocket-2m pocket-7m pocket-18m pocket; do
  ../run.sh python adapter.py "$model"
  ../run.sh python adapter.py "$model" --clip "../clips/$model.mp3"
done
```

`tokenizers` is pinned to 0.23.3 because 1.0 removes `get_vocab_size`, needed by the default English config. The preset loader uses the per-model `languages/<language>/embeddings/alba.safetensors` voice state, not a reference WAV. The package pins the public weights and voice states at `a7056f505a4a8ca72d8b5fb1440071d6f1a35739`, tokenizers at `08ffc58775e62aad9409511b9591c9af626270f3` (small) and `00eac05ed3d16bdc3f6b5d598874019c34a89214` (100M). On NixOS expose libstdc++ and zlib to Python wheels via LD_LIBRARY_PATH.

Attribution: [Pocket TTS weights by Kyutai](https://huggingface.co/kyutai/pocket-tts-without-voice-cloning) and [Casual voice by Alba MacKenna](https://huggingface.co/kyutai/tts-voices#alba-mackenna), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The clips are generated speech encoded to MP3, not recordings of Alba speaking these words.
