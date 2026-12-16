# Pizza comparison — CPU throughput, December 2026

Fresh comparison of the 16 entries from the English site. The five short prompts in `provisional.txt` are the first five from the November rival listening set. We could not verify that they were the exact prompts used to make the old site's bars. All entries here used this same file. The longer listening sample is separate and **not timed**.

## Method

- Ryzen 9 3900X, Linux x86-64. `run.sh` serializes jobs (`flock`), pins to logical CPU 10 (`taskset`), disables GPU selection and limits common worker pools to one. A package may still use helper threads on the same logical CPU. These are CPU throughput numbers, not browser or GPU timings. The host isn't isolated: scheduling and boost vary. `results/` records load averages and request timings. We repeated the full suite after an unrelated parallel build finished rather than choosing the faster run per model.
- Load the engine, weights and voice once. Warm up once with the first sentence. Then synthesize all five in file order, one independent request at a time, for three passes. Start at raw English text, including the frontend and all synthesis steps, stop at the complete native-rate mono waveform. No manual phoneme corrections or audio cache. No extra trimming, format conversion, resampling, validation or encoding in the timer. The Python adapters use `perf_counter`; native Pizza times inside Rust, including its eSpeak subprocesses. Per-item `cpu` is diagnostic process time and may exclude subprocess work; **wall** time is the denominator.
- For each pass, divide the sum of delivered audio seconds (`samples / rate`) by the sum of request wall seconds. Report the median of those three ratios. This measures how much audio was delivered per second, not latency to first sound or time per word. Different speaking rates and silences affect the numerator. Small differences need not be repeatable. These are normal publisher workflows, **not** a contest for the best possible optimization or an equal-precision comparison.

## Reproduction

Use the per-family instructions below in isolated environments. Paths are relative to this directory unless otherwise specified. Supply `BENCH_CPU` if logical CPU 10 is unavailable. Use an absolute `BENCH_RESULTS` path to avoid overwriting recorded measurements. Without overrides, `python3 summary.py` validates all 240 timed requests in `results/` and emits the site speed array on stdout.

| Recipe | Path and settings |
| --- | --- |
| [Pizza](pizza/) | v32 Achernar, native Rust, INT8 weight storage expanded to FP32 at load |
| [Paradee, Kokoro and nano-edge-tts](kokoro/) | af_heart; publisher-recommended Paradee INT8, KPipeline with standard or replaced decoder |
| [Piper and Matcha](mp/) | LJSpeech; Piper medium, Matcha official 10-step inference and HiFi-GAN |
| [Pocket TTS](pocket/) | Kyutai Python, four October English models, Alba |
| [Linnet](linnet/) | VoxRT Rust wheel, en-35m, F1 |
| [KittenTTS and Supertonic](sk/) | KittenML 0.8 Bella; Supertonic 2/3 F1, official ONNX, 8 steps |

Changes of backend, model revision or quality settings since the previous chart mean old/new deltas do not isolate model improvements. See the recipes for the specific releases and upstream docs. Public weights and runtimes are not included; follow each publisher's terms.

### Listening files

Generate the optional clips in the family recipes (put the Pizza output in `clips/pizza.mp3`). All use the same two-sentence text as a single request. The models' native audio is encoded to 24 kHz mono 48 kbps MP3. Run `python3 levels.py` in this directory with FFmpeg installed to write `leveled/`. It adjusts MP3 frame gain without re-encoding, targeting roughly −20 dBFS RMS in 1.5 dB increments, limited by available sample peak headroom. It checks the decoded waveform against the expected constant gain. These operations are outside the benchmark.
