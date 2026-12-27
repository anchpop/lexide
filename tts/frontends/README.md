# Pizza text front ends

The native crate reads Hindi, Mandarin, Japanese, Korean and Thai. For text
synthesis, pass the result of `grams(language, text)` to
`lexide_tts::pizza::PizzaVoice::speak`.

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
  tables from g2p. `data/words.txt` lists the written words, for segmentation
  and word-sensitive tone sandhi, with Yap's reading where g2pM usually gets
  the word wrong (mostly neutral tones: 喜欢, 朋友). Rebuild it by piping the
  validation-excluded Yap rows into
  `cargo run --release --example mandarin_words`, which also reports the
  held-out words read right (0.98, against 0.91 for g2pM alone).
- Japanese starts from JPreprocess 0.15's NAIST analysis of each training
  sentence and rereads the words that Yap reads differently. The table keeps
  the most frequent analysis of each spelling, plus isolated kana and
  common-block kanji, then gains the short phrases that its words get wrong on
  their own (一人, 何の). Pipe the validation-excluded Yap rows into
  `cargo run --release --manifest-path tools/japanese-dictionary/Cargo.toml`;
  it holds out one sentence in 40 and reports how many the table reads right
  (0.97, against 0.92 for single words and 0.95 for the full NAIST dictionary).
  The browser segments using these entries, then runs JPreprocess's NJD
  pronunciation, accent and devoicing rules on the phrase. Each accent phrase
  becomes one gram, including its attached particles and auxiliaries.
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
