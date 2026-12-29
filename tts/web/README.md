# lexide-speech

`loadVoice(language, source, options)` loads a browser worker and warms up the voice. The engine is the Rust crate in `../runtime`, compiled to WebAssembly. It returns mono Float32 PCM at 24 kHz and caches the model and WASM in OPFS by hash.

## Voices

The [speech demo](https://anchpop.github.io/lexide/pizza/) uses this package. Each language has one SafeTensors file of about 22 MB with the same six speakers (`voice.speakers`), and reads both annotated input and text. The voices vary their delivery: pass `speaker`, and `seed` to reproduce a clip (unset, each call draws a new one). Supply one sentence per call; the engine limits the length of its text and the output to 3,000 frames (37 s).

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
| Hindi | `hin` | built in |
| Mandarin | `zho-hans` | built in |
| Japanese | `jpn` | built in |
| Korean | `kor` | built in |
| Thai | `tha` | built in |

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

`loadVoice` also takes `onProgress`.

### Hosting

Serve the files from `dist/`. The voices come from `https://voices.yap.town/<sha256>.safetensors` (the public R2 bucket `pizza-voices`), whatever serves the package; `src/catalog.ts` pins the hashes. Upload a new voice **before** pushing the catalog that names it:

```sh
wrangler r2 object put "pizza-voices/$(sha256sum < voice.safetensors | cut -d' ' -f1).safetensors" --remote \
  --file voice.safetensors --content-type application/octet-stream --cache-control 'public, max-age=31536000, immutable'
```

A [notice and the Apache 2.0 license](https://github.com/anchpop/lexide/tree/gh-pages/pizza/v36/voices) cover the BERT inside the English voice; distribute both with it. The web-demo workflow checks that the voices are up and publishes the package under `pizza/v38/`. It preserves the older packages for cached pages.

## Build and test

`pnpm build` needs `cargo` (with the `wasm32-unknown-unknown` target) and `wasm-pack` on `PATH`; it builds the engine into `dist/` and then compiles the TypeScript. `pnpm test:parity <scripts dir>` and `pnpm test:espeak <scripts dir>` check the Rust tokenizer and espeak mapping against pizza/text.py and plain/stock_espeak.py (they need `cargo` too). `pnpm test:browser <voices dir>` runs the built package in Chromium (`CHROMIUM_PATH`) and checks every speaker, reproducibility, the cache, and that every language speaks. Set `ESPEAK_DIST` to a built `../web-espeak/dist` directory to also test text input through espeak.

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
