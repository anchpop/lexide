# Distill contextual pronunciations from Yap

Use the current **Yap `out/<target>_for_<source>/tts_sentences.jsonl`** for the voice's target language, not just the recorded prompts or an older Lexide sentence dump. The labels are a teacher signal, not ground truth. No manually curated word lists or pronunciation rules enter the fitter.

From `tts/`, with NumPy and SciPy (including `scipy.stats.binomtest`), build the [offline site frontend](PIZZA_FRONTEND.md). Use the target release's tokenizer, frozen BERT weights **including quantization**, inventory and site eSpeak assets. For example:

```sh
export OPENBLAS_NUM_THREADS=1
cargo build --manifest-path runtime/Cargo.toml --release --example pizza_frontend
python scripts/train_heteronyms.py --language eng \
  --corpus "$YAP/out/eng_for_fra/tts_sentences.jsonl" --out "$OUT/heads.json" \
  --frontend node scripts/pizza_frontend.mjs "$HEADLESS_VOICE" "$SITE_ESPEAK_DIR"
python scripts/eval_heteronyms.py --workers 4 \
  --corpus "$YAP/out/eng_for_fra/tts_sentences.jsonl" --heads "$OUT/heads.json" \
  --frontend node scripts/pizza_frontend.mjs "$HEADLESS_VOICE" "$SITE_ESPEAK_DIR" "$OUT/heads.json" --no-features
```

`--frontend` consumes the rest of the command line. For package verification use the final voice in the second command and **omit the heads argument after the eSpeak directory**, so that the runtime actually uses the embedded heads. Keep `--heads` before `--frontend` to identify coverage. Compare the two evaluations. Do not feed a corrected model into mining. Run per language, supplying a matching runtime and voice; this implementation was exercised with English v32, not a multilingual BERT release.

The classifier depends on frozen BERT, not the trainable phoneme encoder. Once speech training is **finished**, adapt the final public encoder on the site's corrected inputs (`corrected`, not `grams`) with Yap-only hints disabled. Use exactly the same heads for export. Refit when changing BERT, quantization, corpus, inventory, or eSpeak. A voice with no admitted heads uses plain eSpeak.

## Selection and measurement

* Deduplicate by text. Group on the lowercased spoken-word sequence so case and standalone punctuation variants stay together; stable hash into roughly 60/20/20 train/validation/test. Discard sentences without an unambiguous one-to-one Yap group alignment; require the complete runtime spoken word list to agree. This excludes some contractions, numbers, names and compounds. It does not eliminate paraphrases or template overlap.
* Discover alphabetic spellings with ≥32 training observations and ≥5 of a second phone string, including stress. Deterministically sample up to `--cap` sentences per spelling (800 by default), **including agreements**. Fit only where eSpeak actually disagrees. L2 multinomial logistic regression on 128-dimensional runtime embeddings predicts up to six supported readings. Keep eSpeak below 0.8 confidence.
* Select only on validation: at least ten occurrences, raw classifier beats the training-majority constant, confidence-gated corrections beat stock on a one-sided paired binomial screen, with Benjamini–Hochberg screening at 0.05 over spellings. This is a conservative selection heuristic, not a statistical guarantee on correlated observations. Cap weights and biases at `--budget` (150,000 by default), strongest evidence first.
* `heads.report.json` gives sampled per-word evidence, aggregate scores on admitted words and across all sampled candidates, plus parameter/byte counts. The separate evaluation replays **every eligible test sentence**, not just sampled candidates. All scores count exact space-separated phone strings, including stress and alternate realizations, not human judgments, audio accuracy or a guarantee of better speech.

## English v32 int8 check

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
