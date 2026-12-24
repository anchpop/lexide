# Pizza train-set selection v1

Run from `tts/`, with `PIZZA_LANGUAGE` set. Use the original source, a new output directory and local audio. Neither `pizza.filter_data` nor `pizza.build` calls a network service. These are private reports containing text and phone traces. Do not publish them or the audio.

## Existing labeled or aligned set

`$SOURCE` contains `train.jsonl`, `validation.jsonl`, `annotations.json` and original features or labels. `$CLIPS` contains one subdirectory per clip set, each with `manifest.jsonl` and WAVs. The **duration-aligned** token IDs in `$SOURCE` are authoritative; no text rephonemization, new phonetizer inference, pitch tracking, or feature regeneration. The filter view references original acoustic and label roots, so keep them mounted; it is not a standalone archive.

```sh
export PIZZA_LANGUAGE=eng
# When migrating old matrices, do this once per trusted clip set outside the input tree:
python scripts/fetch_frames.py "$CLIPS/$SET" --language eng --frame-cache "$CACHE" --import-legacy
python scripts/fetch_frames.py "$CLIPS/$SET" --language eng --frame-cache "$CACHE" --offline
# Include all clip sets referenced by the training manifest before selecting.
python -m pizza.filter_data --source "$SOURCE" --data-root "$CLIPS" --frame-cache "$CACHE" \
  --output "$NEW_LABELS" --workers 6
# Compare another policy FROM THE SAME ORIGINAL, not the smaller filtered view.
python -m pizza.filter_data --source "$SOURCE" --data-root "$CLIPS" --frame-cache "$CACHE" \
  --output "$OTHER_LABELS" --filter-policy balanced
```

Use `--allow-legacy-frames` **instead of** `--frame-cache` only when explicitly trusting historical per-set `frames/<id>.json` pairings. Legacy records cannot prove original audio identity. Even for migration, the first association is trusted, then the shared store keys it by PCM, language and model. Use matching original WAVs, clip metadata, labels and features; cache validation doesn't prove that prior acoustic features came from these WAVs. For current verified per-set files omit both flags. Missing, damaged or incompatible cache records abort publication. No network fallback. **Without** `--offline` or `--import-legacy`, `fetch_frames.py` can make billable requests.

## New audio and downstream

`python -m pizza.build --set ... --output NEW --frame-cache "$CACHE"` defaults to high recall after the original gates. All baseline-eligible features including excluded takes are available for `--reuse` (audio checked). To retain an unfiltered parent for repeated selection, first build it with `--filter-policy legacy`, then select a view above. New inputs to `scripts/language_data.py --stages build` use profile-specific feature directories; legacy retains the old path. That script's **other** stages can spend money or upload data. For a parameter change use a fresh output, not an already completed runner directory.

`pizza.v33_run` takes the resulting **labeled** directory via `--labels "$NEW_LABELS"` and a fresh `--root`. Unfiltered reproduction requires original labels with `--legacy-unfiltered`. Existing prepared runs can resume without re-filtering. New runs record selection and train-manifest identity. No change to the held-out text/audio selection or adaptation protocol. `annotations.json` is the completion marker; the original alignment fingerprint remains separate from selection identity. Do not use an incomplete directory.

## Decisions and reports

Greedy CTC collapse and unit-cost alignment with diagonal tie preference find the longest uninterrupted insertion/deletion. Compare unconstrained and forced log probabilities **including blank and edge frames**: local regret is the largest sum of differences capped at 8/frame over 15 × 20 ms. A weak phone has mean target probability <0.10 over its inclusive emission span.

- `recall` (default) excludes if a gap spans ≥2 phones **or** two adjacent targets are weak and local regret ≥8. Weak pair and peak need not coincide.
- `balanced` requires regret ≥8 for that gap or ≥18 for the weak pair. `--min-gap`, `--gap-regret`, `--pair-regret`, `--weak-probability` override individual thresholds.
- `audit` scores like recall but only reports. `legacy` in `pizza.build` applies the original gates only. No hardcoded language substitutions, and no rule silently reinstates flagged takes.

Only training rows passing the old gates are considered. `filter.jsonl` records every candidate's ID, expected/greedy phones, edits, zero-based weak/peak indices, peak time window (end exclusive), score, matrix identity and reasons. A trailing insertion can be at phone offset N. `review.jsonl` includes all flags and cases where a word has a weak target in every one of at least three clips. `coverage.json` counts clips containing each phone/word, speaker, role and length band; counts are before/after incremental selection, **not** the full raw corpus. `replacement.jsonl` is a queue, not a generator: inspect `review_first`, `lost_words`, `lost_phones` and `no_remaining_take`. Two or more flagged clips in one normalized text family trigger repeated-prompt review. Lost entire speakers block publication. Do not blindly regenerate recurrent failures: inspect labels and valid reductions first, then source replacements with comparable coverage. `rejected.jsonl` retains prior rejects if available.

## Calibration limits

On 1,390 held-out examples clear before perturbation, script-only whole-word stress tests (fixed audio) gave counts below. **Not real-world accuracy.** Both checks share one recognizer; stress, tone, accent and pronunciation are not certified.

|Mismatch|Original gates|Balanced incl original|Recall incl original|
|---|---:|---:|---:|
|Extra speech|192|1185|1244|
|Missing different word|594|1288|1296|
|Missing duplicate|523|1263|1277|
|Wrong word|583|1235|1284|

On 9,600 additional Gemini sentences (8 languages × 6 voices × 200), 8,741 passed the old phone gates; recall flagged 854 more and balanced 322. Recall rates varied by language (1.7–17.8%) and speaker (8.4–11.6%); longest vs shortest phone-count quartiles 13.3% vs 5.5%, fastest vs slowest 11.2% vs 8.0%, widest vs narrowest estimated pitch range 10.9% vs 8.8%. Not independent: among 397 further shared prompts, all six voices failed for 13 under original, 21 balanced, 39 recall. A common natural reduction can trigger repeatedly (23/29 Portuguese *está* clips flagged). Use these settings knowingly and stratify replacements, not as a guarantee of correctness.

Offline regression: `python -m unittest discover -s tests -p test_filter_data.py`.
