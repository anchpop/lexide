# eSpeak NG for browser phonemization

This GPL-3.0-or-later module supplies the caller's phonemizer for a distilled
lexide-speech voice. Serve the contents of `dist/` together, with
`application/wasm` for the WASM file. Load the module on first text playback.

```js
const {loadEspeak} = await import('./espeak/index.mjs')
const espeak = await loadEspeak('en-us')
const english = await loadVoice('eng', espeak)
await english.speak('Hello, can you hear me?')
```

`await espeak.phonemize(text)` returns the UTF-8 CLI trace, including clause
newlines, for `espeak-ng -v en-us -q --ipa --sep=_ -- "$text"`.
The speech package splits punctuation and parses that trace. The browser
fetches additional dictionaries on first use, including for language switches
within a stretch. Pass `{selectedDictionaryOnly: true, signal}` to limit dictionary
requests to the selected voice and cancel outstanding lookups on release. Supported voice names are `en-us` (default), `it`, `fr-fr`,
`de`, `es`, `es-419`, `pt-br`, and `ru`.

## Build

Use Emscripten, CMake, Make and a native C/C++ compiler. The script also makes
the native `espeak-ng` in the checkout's `build/`, which training runs:
`ESPEAK=espeak-ng/build/src/espeak-ng ESPEAK_DATA_PATH=espeak-ng/build`.

```sh
git clone https://github.com/espeak-ng/espeak-ng.git
git -C espeak-ng checkout ee9fa7cc4704d683020526f47a9655f14c8d5f4c
git -C espeak-ng apply "$PWD/phrases.patch"
nix shell nixpkgs#{emscripten,cmake,gnumake,gcc} -c ./build.sh ./espeak-ng
```

`phrases.patch` puts the word breaks back in the phrases the English and German
dictionaries write as one word ("in the", "was a", "should have", "es ist"). The
sounds stay the same but for "many of" (now with the /i/ of "many" alone) and
"four-in-a-row" (now /ɚ ɹ/), and a hyphenated "no-one" is still one word. Without the breaks, the front end finds fewer spoken than
written words, so it drops the spelling of every word in the stretch: BERT reads
them all as unknown and the heteronym classifiers skip them. That was 10.8% of
English sentences and 1.4% of German ones; it is now 0.2% and 0.1%.

The adapter and upstream license notices accompany the distribution.
[Upstream source at the pinned revision](https://github.com/espeak-ng/espeak-ng/tree/ee9fa7cc4704d683020526f47a9655f14c8d5f4c)
