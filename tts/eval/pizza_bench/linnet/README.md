# VoxRT Linnet en-35m

From this directory on x86-64 Linux (tested with CPython 3.14.10):

```sh
python3 -m venv .venv
.venv/bin/python -m pip install numpy==2.4.3 linnet-tts==0.3.0
bash assets.sh
bash launch.sh
```

Uses the [creator's Python quick start](https://github.com/VoxRT/LinnetTTS/tree/v0.3.0#quick-start), i.e. their production Rust wheel, not the unoptimized PyTorch reference. The [weights-v2 release](https://github.com/VoxRT/LinnetTTS/releases/tag/weights-v2) files are verified against release SHA-256 digests. Model and built-in F1 voice preparation are reused as designed. Each timed call includes tokenization, generation and decoding to mono 24 kHz float PCM. Default temperature 0.3, seed 0, model-provided CFG and EOS settings, with threads explicitly set to one. The shared wrapper also pins CPU affinity. On NixOS the launcher locates libstdc++ through GCC and libz through Python. Install soundfile separately if using the shared harness's optional BENCH_AUDIO output.
After timing, `bash launch.sh clip.py` renders the separate comparison text as one request, then encodes MP3 with FFmpeg (libmp3lame, 48 kbps, no trimming or normalization).
