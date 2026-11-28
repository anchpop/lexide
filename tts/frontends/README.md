# Pizza text front ends

The native crate reads Hindi, Mandarin, Japanese, Korean and Thai. For text
synthesis, load the voice bundle with `lexide_tts::Voice::load` and pass it to
`pizza_frontend::speak_text(&voice, text, &options)`. `grams(language, text)`
exposes the same analysis for inspection and distillation.

```sh
cargo run --release --locked --example pairs -- hin < teacher.jsonl > student.jsonl
```

The pair builder reads only the text of each input row. Gram boundaries become
word breaks in the runtime tokenizer. Punctuation stays in reading order,
and stress, tone and Japanese accent marks stay attached to their phones.
Digits are read individually and ASCII Latin letters are spelled by name.

Native builds include the five languages by default. A build with
`--no-default-features --features web,jpn` embeds only Japanese.
The web package builds these separate WASM modules and opens them in the
selected voice's worker. Terminating the worker releases its dictionary.

## Dictionary inputs

All corpus frequencies and word lists used to prepare these assets come from
the validation-excluded distillation rows.

- Hindi embeds the schwa classifier and uses the ported Hindi stress rules.
- Mandarin embeds the g2pM network, character readings and pinyin-to-IPA
  tables from g2p. `tools/mandarin_words.py` extracts word spellings from
  training JSONL for segmentation and word-sensitive tone sandhi.
- Japanese uses JPreprocess 0.15's NAIST tokenizer offline to collect the
  most frequent dictionary entry for each observed surface, plus isolated
  kana and common-block kanji. Pipe raw sentences, one per line, into
  `cargo run --release --manifest-path tools/japanese-dictionary/Cargo.toml`.
  The browser segments using these entries, then runs JPreprocess's NJD
  pronunciation, accent and devoicing rules on the phrase. Each accent phrase
  becomes one gram, including its attached particles and auxiliaries. A single dictionary
  analysis per surface limits homograph and unfamiliar name coverage.
- Korean uses g2pk2 to precompute isolated irregular readings for the observed
  Hangul words. Run `tools/korean_dictionary.py` on training JSONL using
  g2p's pinned Korean environment and `python/korean` on `PYTHONPATH`.
  Hangul decomposition and sound-change rules run on arbitrary text in Rust.
- Thai uses word and syllable pronunciations from English Wiktionary.
  `tools/thai_dictionary.py` reads the Kaikki Thai JSONL extract and takes
  training JSONL on stdin for segmentation frequencies. It converts tone
  contours, affricates and diphthongs to the training notation. Unlisted
  compounds can split into known words or syllables. Uncovered characters
  may be omitted. The source Kaikki JSONL for this table has SHA-256
  `a9afaf7191a4e2d9d976a893a58fb68039bce657784ca8af7cab48d35e0a2e66`.

Each builder writes its dictionary on stdout. See NOTICE and licenses/ for
attributions and redistribution terms.
