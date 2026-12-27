# Distill contextual pronunciations from Yap

Use the current **Yap `out/<target>_for_<source>/tts_sentences.jsonl`** for the voice's target language, not just the recorded prompts or an older Lexide sentence dump. The labels are a teacher signal, not ground truth. No manually curated word lists or pronunciation rules enter the fitter.

The method is the same for every language; one where context never decides a reading simply ships no heads. `pizza/v33_run.py --through public` runs it. On its own, from `tts/`, with NumPy and SciPy (including `scipy.stats.binomtest`):

```sh
export OPENBLAS_NUM_THREADS=4 PIZZA_LANGUAGE=eng PIZZA_TINY=$ROOT/data/tiny PYTHONPATH=.:plain ESPEAK=... ESPEAK_DATA_PATH=...
cargo build --manifest-path runtime/Cargo.toml --release --example pizza_frontend
cargo build --manifest-path frontends/Cargo.toml --release --example pairs
python scripts/train_heteronyms.py --language eng --corpus "$YAP/out/eng_for_fra/tts_sentences.jsonl" \
  --voice "$HEADLESS_VOICE" --out "$OUT/heads.json"
python scripts/eval_heteronyms.py --workers 4 \
  --corpus "$YAP/out/eng_for_fra/tts_sentences.jsonl" --heads "$OUT/heads.json" \
  --frontend node scripts/pizza_frontend.mjs "$HEADLESS_VOICE" "$SITE_ESPEAK_DIR" "$OUT/heads.json" --no-features
```

`--frontend` consumes the rest of the command line. For package verification use the final voice in the second command and **omit the heads argument after the eSpeak directory**, so that the runtime actually uses the embedded heads. Keep `--heads` before `--frontend` to identify coverage. Compare the two evaluations. Do not feed a corrected model into mining. Run per language, supplying a matching runtime and voice; this implementation was exercised with English v32, not a multilingual BERT release.

The classifier depends on frozen BERT, not the trainable phoneme encoder. Once speech training is **finished**, adapt the final public encoder on the site's corrected inputs (`corrected`, not `grams`) with Yap-only hints disabled. Use exactly the same heads for export. Refit when changing BERT, quantization, corpus, inventory, or eSpeak. A voice with no admitted heads uses plain eSpeak.

## Selection and measurement

* Deduplicate by text. Group on the lowercased spoken-word sequence so case and standalone punctuation variants stay together; stable hash into roughly 60/20/20 train/validation/test. If raw spelling and phone-group counts differ, retry with the canonical `pizza.text.tokenize` (clitics, elisions, punctuation). Reject unresolved groups; require the complete runtime spoken word list to agree. This excludes some contractions, numbers, names and compounds. It does not eliminate paraphrases or template overlap.
* Discover alphabetic spellings with ≥32 training observations and ≥5 of a second phone string, including stress. Deterministically sample up to `--cap` sentences per spelling (800 by default), **including agreements**. Fit only where eSpeak actually disagrees. L2 multinomial logistic regression on 128-dimensional runtime embeddings predicts up to six supported readings. Keep eSpeak below 0.8 confidence.
* Select only on validation: at least ten occurrences, raw classifier beats the training-majority constant, confidence-gated corrections beat stock on a one-sided paired binomial screen, with Benjamini–Hochberg screening at 0.05 over spellings. This is a conservative selection heuristic, not a statistical guarantee on correlated observations. Cap weights and biases at `--budget` (150,000 by default), strongest evidence first.
* `heads.report.json` gives sampled per-word evidence, aggregate scores on admitted words and across all sampled candidates, plus parameter/byte counts. The separate evaluation replays **every eligible test sentence**, not just sampled candidates. All scores count exact space-separated phone strings, including stress and alternate realizations, not human judgments, audio accuracy or a guarantee of better speech.

## English v32 int8 check (original strict alignment)

The 537,523-row `eng_for_fra` export from Yap's nine-pack `647e4e1` regeneration contained both readings of *read* (1,162 /iː/ vs 502 /ɛ/ on aligned grams), *wind* (362 /ɪ/ vs 51 /aɪ/), and many others. The older recorded training data isn't uniformly correct: in packed English speech examples, 1,761 of 2,095 unique edge targets with a single matching spelling matched the intended metadata exactly (1,839 ignoring stress). Some differences were incidental variants, others real misses, e.g. *the Brazilian real*.

From 305 candidate spellings, six heads passed (1,548 parameters, 32,171 bytes compact JSON). On the uncapped test split with the heads embedded, 65,085 of 78,467 eligible sentences aligned and 339 changed. Of 362,425 scored words, 1,019 had a head, 340 were overridden. Overall exact matches rose from 361,451 to 361,779. Results are specific to this corpus and alignment filter.

| Word | Occurrences | Stock matches | Corrected matches | Wins | Losses |
|---|---:|---:|---:|---:|---:|
| excuse | 65 | 0 | 64 | 64 | 0 |
| live | 279 | 235 | 277 | 44 | 2 |
| lives | 113 | 79 | 112 | 33 | 0 |
| read | 222 | 179 | 198 | 22 | 3 |
| use | 171 | 113 | 169 | 56 | 0 |
| used | 169 | 50 | 164 | 115 | 1 |

The *excuse* result includes an initial vowel difference, not just the final consonant contrast. As a limited template sensitivity check, 114 of the 694 **sampled** test occurrences on these words had a same-length training candidate within one word substitution. Excluding them left 371 vs 562 matches on 580 occurrences.


## Canonical recovery

Pass `--strict` to **both** scripts before `--frontend` to reproduce the original raw-count-only v32 alignment above. Default recovery restored 150,062 of 150,767 English rows skipped for raw spelling/group count mismatch before checking eSpeak. It never supplies a guessed label after a failed alignment. Candidate spellings increased from 305 to 345. In the first pass, 269 had insufficient evidence after sampling/alignment, 26 failed validation and four (bow, close, lead, uses) failed the multiple-testing screen. Only 35 of the original 305 candidates overlapped Yap’s 339-spelling dictionary: many mixed phone strings are not heteronyms, and many real contrasts are too rare to train. Do not interpret the number of heads as the number of existing heteronyms.

On v32 int8, the recovered fit retained eight heads (adding *close* and *lead*), 2,064 parameters and 42,805 bytes of compact JSON. Uncapped runtime replay:

| Test eligibility | Aligned sentences | Scored words | Stock matches | Original six | Recovered eight |
|---|---:|---:|---:|---:|---:|
| Strict | 65,085 | 362,425 | 361,451 | 361,779 | 361,809 |
| Canonical | 91,772 | 522,041 | 520,823 | 521,237 | 521,270 |

In the expanded evaluation 16,970 of 108,742 eligible sentences still failed alignment. The eight heads changed 469 occurrences (458 wins and 11 losses vs stock); 1,016 of 1,508 covered occurrences matched before and 1,463 after. Additional rows change both sampling and the fitted classifiers, not the validation gates. These are follow-up checks on overlapping test data, not fresh independent trials. See the [pretraining pronunciation audit](PRONUNCIATION_AUDIT.md) for other languages and the distinction between recorded and text-only training data.
