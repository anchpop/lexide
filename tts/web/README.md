# lexide-speech

`loadVoice(language, source, options)` loads a browser worker and warms up the voice. The engine is the Rust crate in `../runtime`, compiled to WebAssembly. It returns mono Float32 PCM at 24 kHz and caches the model and WASM in OPFS by hash.

## Pizza v35 · English

The [speech demo](https://anchpop.github.io/lexide/pizza/) uses Pizza v35. Both `loadVoice('eng', 'yap')` for annotated input and `loadVoice('eng', espeak)` for text use the same English SafeTensors file. The model includes six speakers (see `voice.speakers`) and varies its delivery. Pass `speaker` and optionally `seed` (set one to reproduce a clip; unset, each call draws a new one). Legacy options such as `take` and `speed` are not supported. Supply one sentence per call; the engine limits the input to 512 tokens and the output to 3,000 frames.

### Language codes

Other languages use the previous `.voca` models. They remain available to package users but aren't part of the demo.

| Language | Package | espeak-ng |
| --- | --- | --- |
| English | `eng` | `en-us` |
| French | `fra` | `fr-fr` |
| German | `deu` | `de` |
| Italian | `ita` | `it` |
| Spanish (Spain) | `spa-es` | `es` |
| Spanish (Latin America) | `spa` | `es-419` |
| Portuguese (Brazil) | `por` | `pt-br` |
| Russian | `rus` | `ru` |

```ts
import {loadVoice, type Gram} from 'lexide-speech'

const yap = await loadVoice('eng', 'yap')
const grams: Gram[] = [{words: ['go'], pos: ['VERB'], count: 120, phonemes: 'ɡ ˈoʊ'}]
const audio = await yap.speak(grams)
yap.release()

const espeak = {phonemize: (text: string) => runEspeak(text, 'en-us')}
const voice = await loadVoice('eng', espeak)
const {samples, sampleRate} = await voice.speak('Wait, are you sure?', {speaker: 'achernar'})
voice.release()
```

Supply your own `runEspeak` implementation (`../web-espeak` is one). The callback receives one stretch of text. Configure your wrapper for the model language (`en-us` for English). Return stdout, including word spaces, stress marks and underscore separators. The training build used upstream espeak-ng commit `ee9fa7cc` with the argument list `["-v", voice, "-q", "--ipa", "--sep=_", "--", text]`. The package keeps punctuation from the original text and maps espeak units into the voice inventory.

All voices take `onProgress` at load time. The older **non-English** models take `speaker` (a name from `voice.speakers`), `take` (the delivery's seed: set one to reproduce a reading), `seed` (source noise and pitch jitter), `variety` (spread around the typical reading, 1; 0 is the typical reading), `speed` (0.25 to 4), `pitchShift`, `pitchRange` (0 to 3, 1), `pitchJitter` (0, off), `commaPause` and `stopPause` (extra seconds, 0.15 and 0.3), `voicedVowels` (true) and `fixEnding` (pull a rising ending toward the typical one, true).

### Hosting

Serve the files from `dist/` and the model from `voices/<sha256>.safetensors` beside them. The English hash is pinned in `src/catalog.ts`. The [published voices directory](https://github.com/anchpop/lexide/tree/gh-pages/pizza/v35-int8/voices) includes the BERT notice and Apache 2.0 license; distribute both with the bundle. Legacy `.voca` files also default to `voices/`; `LEXIDE_LEGACY_VOICES` at build time changes their base URL.

On GitHub Pages, publish the model and notices on `gh-pages` under `pizza/v35-int8/voices/` **before** pushing the matching source to `main`. The web-demo workflow verifies the bundle hash and publishes the package under `pizza/v35-int8/`. It preserves `pizza/v32-int8/`, `pizza/v32/` and `pizza/lexide-speech/` for cached older pages.

## Build and test

`pnpm build` needs `cargo` (with the `wasm32-unknown-unknown` target) and `wasm-pack` on `PATH`; it builds the engine into `dist/` and then compiles the TypeScript. `pnpm test:parity <scripts dir>` and `pnpm test:espeak <scripts dir>` check the Rust tokenizer and espeak mapping against pizza/text.py and plain/stock_espeak.py (they need `cargo` too). `pnpm test:browser <pizza-v35.safetensors> [built-in-voice.voca ...]` runs the built package in Chromium (`CHROMIUM_PATH`) and checks all six speakers, reproducibility, and the cache. Set `ESPEAK_DIST` to a built `../web-espeak/dist` directory to also test text input. Supplying legacy built-in voices verifies that selecting each one loads only its own front end and bundle.

### Voices with built-in text front ends

Hindi (`hin`), Mandarin (`zho-hans`), Japanese (`jpn`), Korean (`kor`)
and Thai (`tha`) take raw text through a language-specific Rust front end.
Pass `'text'` as the source. Each voice worker downloads its own front-end
module and embedded language data on demand. Call `release()` when switching
languages. To cancel a load in progress, pass an AbortSignal in the options.

```js
const voice = await loadVoice('hin', 'text')
const audio = await voice.speak('आज मौसम अच्छा है।')
voice.release()
```

Serve the `frontend-*.js`, `frontend-*_bg.wasm` and `frontend-notices.txt` files
alongside the shared runtime. The notices include attribution and license
texts for embedded dictionaries.
