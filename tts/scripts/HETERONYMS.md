# Which reading of an ambiguous spelling

The typed-text front ends read one word at a time, so *read*, *tear* or *стоит* come out the same in every sentence. A public voice therefore carries one linear classifier per ambiguous spelling, on the features its own BERT already computes for the sentence (`runtime/src/pizza/heteronyms.rs`). It costs a few hundred bytes a spelling and no measurable time.

`pizza/v33_run.py --through public` does all of this. On its own, from `tts/`:

```sh
export PIZZA_LANGUAGE=eng PIZZA_TINY=$ROOT/data/tiny PYTHONPATH=.:plain ESPEAK=... ESPEAK_DATA_PATH=...
cargo build --manifest-path runtime/Cargo.toml --release --example pizza_frontend
cargo build --manifest-path frontends/Cargo.toml --release --example pairs
llama-server -m gemma-4-26B-A4B-it-UD-Q3_K_M.gguf -ngl 99 --port 8099 --jinja --reasoning-budget 0 -np 8 -c 4096 --swa-full &
python scripts/train_heteronyms.py --language eng --voice "$HEADLESS_VOICE" --known known-eng.jsonl --out "$OUT/heteronyms" --text sentences.txt ...
```

## The lists

`pizza/heteronyms/LANG.json` has the spellings and, for each, its senses: a description and the readings that sense can have. Readings are phonemes as the voice reads them. Several readings of one sense are what it becomes next to other words (liaison, voicing, tone sandhi); the front end's stays if it is among them, otherwise the first is used. A sense without readings leaves the front end's.

List only what the meaning or grammar of the word decides. Hindi, Korean, Thai and Spanish have no list: their variation is regular, or too rare in text to learn.

## Labels

Occurrences are sampled from `--text`, up to `--cap` a spelling. People's labels come first (`--known`; for English, the 14,443 sentences of Google's [WikipediaHomographData](https://github.com/google-research-datasets/WikipediaHomographData), Apache-2.0). A language model on this machine labels the rest. It is asked twice, with the senses in either order, and an occurrence it answers differently is dropped.

On 1,561 of the human-labelled sentences the model above agrees with people 95.3% of the time, and 96.6% on the 97% it answers the same way twice. Classifiers average much of what is left: trained on its labels they get 92.6% of the human-labelled sentences right, trained on people's 94.8%, both in five-fold cross-validation over the same 7,791 sentences. The front end alone gets 63.6%.

Check a new language before trusting it. The model is weak on rare senses, so have a second labeller answer a blind sample balanced over the senses, and relabel the (spelling, sense) groups that disagree by writing the pronunciation out, not a number. In December 2026 that replaced about 1,500 labels in Russian, Mandarin and Japanese (nouns after Russian numerals, 空调, 長い間) and 135 in French, German, Italian and Portuguese. Edit `labels.json` and run the script again.

Some senses need no labels. English *read* is past where *wrote* or *saw* could stand, and present where *write* or *see* could, so its senses list such verbs (`like`) and real sentences with one of them, the verb replaced, are added to the training side. The simple past ("I read it last week") is rare among the sampled sentences; these took *read* from 99 to 104 of 113 held-out ones.

## Fitting

L2 multinomial logistic regression, on senses with at least five occurrences. With one such sense it is a constant, which still fixes a word the front end always gets wrong (Russian *уже* and *мою*). A fifth of the sentences, by a hash of the text, is held out. A spelling's classifier ships if it is right more often than the front end there, and is then fitted again on everything. Asking for a statistically clear gain instead threw away real ones: on 2,098 human-labelled sentences of the English spellings that rule left out, the classifiers are right 2,015 times and the front end 1,905. `report.json` has the counts per spelling.

The classifiers depend on the voice's BERT and its quantization, not on its phoneme encoder. Fit them again after changing BERT or the front end, then adapt the public encoder on what they produce: `adapt_public.py` and the exporter check that both used the same file.
