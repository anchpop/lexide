# Kokoro family (Linux x86-64, Python 3.12.15)

From this directory, install with uv (0.10.2 here; `git`, `curl`, `sha256sum`, `ffmpeg` also needed):

```sh
uv venv --python 3.12
uv pip install 'torch==2.9.1+cpu' 'torchaudio==2.9.1+cpu' --index https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
bash download.sh
for model in paradee kokoro nano-edge-tts; do
  bash ../run.sh .venv/bin/python adapter.py "$model"
done
for model in paradee kokoro nano-edge-tts; do
  bash ../run.sh .venv/bin/python adapter.py "$model" --clip-only
done
```

`download.sh` fetches pinned public assets including the author's `nano_edge_tts.py`, checks SHA-256, and makes a local HF-compatible Kokoro snapshot. Run again if moving the asset directory. `adapter.py` uses offline mode. On NixOS the Python wheels need GCC's runtime and zlib on LD_LIBRARY_PATH. No phonemizations, model outputs or speech segments are cached by the adapter. One loaded pipeline per process. Model loading and clip encoding excluded from timing; the framework measures each request from raw text through the complete PCM output. The optional clip-only process resets the PyTorch seed to 0 before model loading. No clipping, trimming, voice blends, gain changes or phonetic overrides applied in the adapter.

- [Kokoro-82M v1.0](https://huggingface.co/hexgrad/Kokoro-82M/tree/f3ff3571791e39611d31c381e3a41a3af07b4987): official `kokoro==0.9.4` `KPipeline(lang_code='a')`, PyTorch CPU FP32, default American English Misaki/eSpeak fallback. The default checkpoint is 327,212,226 bytes and voice file 523,425 bytes.
- [nano-edge-tts](https://huggingface.co/drmhse/nano-edge-tts/tree/89dae1dada876046ed65d99b88350609427348b7): author's `nano_edge_tts.load()` passed to that same KPipeline; this loads Kokoro, then swaps in the 7,012,276-byte decoder. The replacement file is not a complete TTS model. Not the standalone variant.
- [Paradee-8M v1.3](https://huggingface.co/sahilmahendrakar/Paradee-8M-v1.3/tree/b569f5efb789af5ba643a44af348427242ceb784): [official package](https://github.com/sahilmahendrakar/paradee/tree/2de547e45da92840a636c499eb0782e988be1e47) 1.3.1, default INT8 ONNX (8,462,503 bytes, explicitly recommended by the model card), one-thread CPU and default Misaki/Paradee fallback. The prior comparison used FP32. The package additionally ships G2P resources. Only model and config locations are supplied to the constructor.

All three use `af_heart`, default speed, 24 kHz. Model cards list Apache-2.0. This recipe redistributes neither weights nor third-party code.

Paradee’s released ONNX graph uses `RandomNormalLike`. The official inference path leaves its noise unseeded, so rerenders need not be bit-identical. Reproducing the recipe does not guarantee identical audio bytes or timings.
