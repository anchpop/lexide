// Run after pnpm build in web/. Supply a bundle and an array of {grams, options} requests.
import {readFile} from 'node:fs/promises'
import init, {Voice} from '../web/dist/runtime.js'

const [bundle, requests] = process.argv.slice(2)
await init({module_or_path: await readFile(new URL('../web/dist/runtime_bg.wasm', import.meta.url))})
const voice = new Voice(await readFile(bundle))
voice.warmup()
for (const {grams, options} of JSON.parse(await readFile(requests, 'utf8'))) {
  const input = JSON.stringify(grams)
  const controls = JSON.stringify(options ?? {})
  const start = performance.now()
  const samples = voice.speak(input, controls)
  const seconds = samples.length / voice.sampleRate
  console.log(JSON.stringify({seconds, msPerAudioSecond: (performance.now() - start) / seconds}))
}
