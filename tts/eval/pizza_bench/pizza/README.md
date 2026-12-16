### Pizza v32 (Linux x86-64)

The native program times each invocation inside the same loaded Rust process. The Python adapter only packages timings. Each invocation starts at raw text and includes eSpeak-NG `en-us` CLI startup per spoken span, IPA processing and synthesis through the final mono float waveform. No trimming or normalization. As with the other adapters, the `cpu` diagnostic is parent process CPU time; the chart uses elapsed wall time, including subprocesses. INT8 is weight storage: the loader dequantizes once, outside the timed passes, for FP32 inference. Achernar, excitation seed 0. One warmup with the first prompt, then three timed passes. Median of total audio divided by total wall time per pass.

From the benchmark directory, with `espeak-ng` (tested 1.52.0.1), stable Rust (tested 1.99.1), Python 3, and optionally FFmpeg on PATH, set `runtime` to the path to `tts/runtime` in Lexide and `model` to the downloaded INT8 SafeTensors file. Use the release target for a native build, without a custom `CARGO_TARGET_DIR`:

```sh
bash pizza/build.sh "$runtime" ./pizza-bench
bash run.sh python3 pizza/measure.py ./pizza-bench "$model" pizza
# Optional: generate the separate site listening clip (not a timing input).
bash pizza/sample.sh "$runtime/target/release/examples/pizza" "$model" pizza.mp3
```
