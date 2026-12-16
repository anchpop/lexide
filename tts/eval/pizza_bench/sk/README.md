### KittenTTS 0.8 and Supertonic 2/3

From this directory, with Python 3.12 and `uv`:

```sh
uv venv --python 3.12
uv pip install --no-deps -r requirements.txt
.venv/bin/python models.py fetch
../run.sh .venv/bin/python models.py
# Optional: site samples (requires FFmpeg)
../run.sh .venv/bin/python models.py clips
```

Pass one or more model IDs to `models.py` instead of no arguments for a subset. Fetch uses public Hugging Face snapshots; revisions are in the results metadata.

- [KittenML's lightweight model guide](https://github.com/KittenML/KittenTTS/blob/main/docs/onnx-models.md): `kittenml` ONNX-only install, `KittenTTS.generate` with Bella and default 1.0 speed (Bella maps to `expr-voice-2-f`; the shipped Nano config applies its own ×0.8 speed prior for this voice, while Micro and Mini have no speed priors). As in the original lineup, Nano uses the FP32 release. Micro and Mini use their packaged ONNX graphs. The adapter changes only ORT thread counts at construction because the library doesn't expose these. KittenML 0.8 weights are Apache-2.0.
- [Supertonic Python quick start](https://pypi.org/project/supertonic/1.3.1/): each version uses the package's own pinned publisher release, `TTS.synthesize` with F1, `lang='en'`, default 8 steps and 1.05 speed; NumPy seeded to 42 before model construction. We do not use the prior INT8 conversions or 5-step setting. Both models are under OpenRAIL-M ([2](https://huggingface.co/Supertone/supertonic-2/blob/main/LICENSE), [3](https://huggingface.co/Supertone/supertonic-3/blob/main/LICENSE)); use of outputs remains subject to those terms.
