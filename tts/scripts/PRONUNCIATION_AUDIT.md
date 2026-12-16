# Pretraining pronunciation audit (v33 preparation)

**English decision:** use the regenerated `eng_for_fra/tts_sentences.jsonl` for text pretraining. Do not regenerate it just for this run. If including older backfill, put it **last**: `pizza.encoder.prepare` takes the first passing normalized spelling. The v18 preparation log counted only 377 additional legacy examples. Never edit a phone string in a time-aligned speech dataset without checking the recording and realigning as needed.

## Stored speech inputs vs current Yap

Use the full training exports described by Yap `647e4e1`, `out/homographs-report.md`, not a judgment based on modification dates. Nine local exports contained 4,904,400 rows total including shared Portuguese data. The table uses English for French learners and each other target for English learners. Match by exact sentence text, then require equal ordered spoken spellings. “Target” means a matching spelling from the language’s own Yap `generate-data/data/*/heteronyms.json`, **not** a verified ambiguity in this sentence. Count exact phone differences, including stress.

| Language | Matched rows | Different words / compared words | Different targets / compared targets |
|---|---:|---:|---:|
| English | 34,077 | 30 / 323,199 | 2 / 4,910 |
| German | 13,074 | 10 / 92,021 | 1 / 92 |
| French | 14,737 | 100 / 117,596 | 5 / 1,118 |
| Italian | 13,414 | 111 / 87,539 | 44 / 192 |
| Brazilian Portuguese | 12,876 | 60 / 96,348 | 17 / 139 |
| Russian | 13,154 | 106 / 82,126 | 97 / 158 |
| Latin American Spanish | 12,277 | 2 / 87,336 | 0 / 3,166 |
| Spain Spanish | 12,332 | 3 / 87,479 | 0 / 3,165 |

English uses the actual `v18-consolidation/eng-labels/{train,validation}.jsonl` clips: decode `tokens` through `pizza.text.SYMBOLS`, prefix `lexical[:,0]` stress and group contiguous phones against `words`. Both target differences are *used to* (`/zd/` stored vs `/st/` now). The non-English check is one entry per distinct recorded text in `tts/data/<lang>_gemini*/manifest.jsonl` using `pizza.text.tokenize` on the stored and current grams, **not** final token tensors. Many high-risk differences cluster at Russian *потом*, *стоит*, Italian *subito* and Portuguese *gosto*. Review those recordings before training speech in those languages. Distinct words in the scripts not found in the current export, unalignable texts and out-of-inventory phones are not scored. The overlap does not cover all edge prompts.

The regenerated exports retain real contextual contrasts, but the teacher isn't perfect. Yap’s own annotated **development** contexts scored English 41/41, German 31/32, French 41/46, Italian 48/48, Brazilian Portuguese 35/35, Russian 50/51, and both Spanish voices 19/20. The English export contains the two standard readings of *read* and *wind*, and 638/677 dictionary reading pairs occur at least five times exactly. Missing exact matches can reflect connected speech. Confirmed residual mistakes include directional French *est*, German *Montage* in the context of Mondays, Russian *дорога* and Spanish *mi* as a musical note. These scores are not held-out accuracy estimates.

## Actual public frontend vs current Yap

Feed a deterministic sample of each export (`random.Random(13).random() < 0.013` in file order, reset per language) to the deployed `espeak-ng` WebAssembly module using `selectedDictionaryOnly`, with Rust `Espeak::chunks` and `Espeak::grams` configured by `plain.stock_espeak.parser_spec` plus the target inventory. Compare in the same full spoken-word alignment as above, **before** classifier corrections. These are differences from Yap, not necessarily errors; counting stress-stripped phone differences still includes alternate segmentations and allophones. The multilingual check exercises the pronunciation frontend, not a multilingual synthesis or BERT model.

| Language | Matched sentences / sampled | Words | Exact differences | Differences ignoring stress |
|---|---:|---:|---:|---:|
| English | 5,881 / 7,033 | 33,448 | 74 | 59 |
| German | 6,599 / 6,882 | 38,420 | 657 | 649 |
| French | 8,029 / 9,002 | 46,215 | 14,684 | 815 |
| Italian | 6,528 / 6,834 | 34,672 | 18 | 15 |
| Brazilian Portuguese | 6,727 / 6,965 | 37,872 | 16,208 | 12,560 |
| Russian | 6,462 / 6,559 | 31,568 | 2,016 | 2,015 |
| Latin American Spanish | 6,112 / 8,074 | 35,708 | 1,327 | 1,319 |
| Spain Spanish | 6,088 / 8,045 | 35,293 | 907 | 898 |

Portuguese varies systematically in nasals, glides, rhotics and stress; French is largely sentence stress; Russian includes lost palatalization and voicing differences. Spanish has nasal assimilation and `ʝ` vs `jː`; leading inverted punctuation can stick to the public spelling and prevent alignment. German includes recurrent vowel differences before rhotics. These are **not** all word-sense errors; prefer matched frontend training / learned adaptation and re-evaluation over growing a spelling table to cover systematic mismatches. Validate the target-language voice and its own BERT before deploying heads.

## Missing comparisons

No corresponding refreshed `tts_sentences.jsonl` and no supported site `parser_spec` were available locally for six other recorded targets. Only a consistency check against the **legacy** sentence dumps was possible: Hindi 0 / 240,168 differing words, Japanese 79 / 58,967, Korean 50 / 73,111, European Portuguese 0 / 1,649, Thai 0 / 257,834 and Simplified Chinese 20 / 115,062. Agreement with old data does not validate pronunciation. Generate and verify current exports and build matching runtime frontends before claiming coverage. European Portuguese is not Brazilian Portuguese.
