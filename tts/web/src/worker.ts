import init, {Voice} from './runtime.js'
import {wasmHash} from './assets.mjs'
import {readAsset} from './cache.js'
import {voices} from './catalog.js'
import type {Progress, Gram, SpeakOptions} from './index.js'

const progress = (progress: Progress) => self.postMessage({progress})
let phonemize: ((text: string) => string) | undefined
async function loadFrontend(language: string) {
  const module = await import(`./frontend-${language}.js`)
  await module.default()
  phonemize = text => module.phonemize(language, text)
}
async function load(language: string, text: boolean) {
  const hash = voices.get(language)
  if (!hash) throw new Error('No voice for ' + language)
  const root = await navigator.storage?.getDirectory?.().catch(() => undefined)
  const dir = await root?.getDirectoryHandle('lexide-speech', {create: true})
  const [bundle, wasm] = await Promise.all([
    readAsset(dir, 'voice', hash, new URL(`./voices/${hash}.safetensors`, import.meta.url), progress),
    readAsset(dir, 'wasm', wasmHash, new URL('./runtime_bg.wasm', import.meta.url), progress),
    text && loadFrontend(language),
  ])
  await init({module_or_path: wasm})
  progress({phase: 'sessions'})
  const engine = new Voice(new Uint8Array(bundle))
  progress({phase: 'warmup'})
  engine.warmup()
  if (dir) {
    const keep = new Set([...voices.values()].map(hash => 'voice-' + hash))
    keep.add('wasm-' + wasmHash)
    for await (const name of dir.keys()) {
      if (!keep.has(name)) {
        await navigator.locks.request('lexide-speech-' + name, async () => {
          await dir.removeEntry(name).catch((e: DOMException) => { if (e.name !== 'NotFoundError') throw e })
        })
      }
    }
  }
  return engine
}

// Each call sounds new unless the caller sets a seed.
function settings({seed = crypto.getRandomValues(new Uint32Array(1))[0], ...options}: SpeakOptions = {}) {
  if (!Number.isSafeInteger(seed)) throw new RangeError('Invalid seed')
  return JSON.stringify({...options, seed: seed >>> 0})
}

type Request = {id: number} & ({language: string, text: boolean} | {split: string} | {grams: Gram[], options?: SpeakOptions} |
  {text: string, ipa?: string[], options?: SpeakOptions})
let engine: Voice
let queue = Promise.resolve()
self.onmessage = ({data}: MessageEvent<Request>) => {
  queue = queue.then(async () => {
    try {
      if ('language' in data) {
        engine = await load(data.language, data.text)
        self.postMessage({id: data.id, value: {speakers: engine.speakers, espeak: engine.espeak}})
      } else if ('split' in data) {
        self.postMessage({id: data.id, value: engine.chunks(data.split)})
      } else {
        const samples = 'grams' in data ? engine.speak(JSON.stringify(data.grams), settings(data.options))
          : phonemize ? engine.speak(phonemize(data.text), settings(data.options))
          : engine.speakText(data.text, data.ipa!, settings(data.options))
        self.postMessage({id: data.id, value: {samples, sampleRate: engine.sampleRate}}, {transfer: [samples.buffer]})
      }
    } catch (e) {
      self.postMessage({id: data.id, error: e instanceof Error ? e.message : String(e)})
    }
  })
}
