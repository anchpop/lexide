// Build with `cd tts/runtime && cargo build --release --example pizza_frontend`.
// node pizza_frontend.mjs BUNDLE SITE_ESPEAK_DIR [HEADS_JSON] [--no-features]
// One {text} or {grams} per line. Explicit grams bypass pronunciation corrections.
import {spawn} from 'node:child_process'
import {once} from 'node:events'
import {readFile} from 'node:fs/promises'
import {resolve} from 'node:path'
import {createInterface} from 'node:readline'
import {fileURLToPath, pathToFileURL} from 'node:url'

const [bundle, dir, ...options] = process.argv.slice(2)
if (!dir) throw new Error('expected BUNDLE SITE_ESPEAK_DIR [HEADS_JSON] [--no-features]')
// Run the unmodified site module (including its dictionaries) entirely offline.
globalThis.fetch = async url => new Response(await readFile(new URL(url)), {
  headers: {'Content-Type': String(url).endsWith('.wasm') ? 'application/wasm' : 'application/octet-stream'},
})
const {loadEspeak} = await import(pathToFileURL(resolve(dir, 'index.mjs')))
const binary = fileURLToPath(new URL('../runtime/target/release/examples/pizza_frontend', import.meta.url))
const child = spawn(process.env.PIZZA_FRONTEND_BIN || binary, [bundle, ...options], {stdio: ['pipe', 'pipe', 'inherit'], env: {...process.env, PIZZA_GREET: '1'}})
const replies = createInterface({input: child.stdout})[Symbol.asyncIterator]()
async function receive() {
  const {done, value} = await replies.next()
  if (done) throw new Error('Pizza frontend stopped unexpectedly')
  return JSON.parse(value)
}
async function request(row) {
  child.stdin.write(JSON.stringify(row) + '\n')
  return receive()
}
try {
  const {voice} = await receive()
  const espeak = await loadEspeak(voice, {selectedDictionaryOnly: true})
  for await (const line of createInterface({input: process.stdin})) {
    let result
    try {
      const {text, grams} = JSON.parse(line)
      if (typeof text === 'string') {
        const {chunks} = await request({text})
        const ipa = []
        for (const chunk of chunks) ipa.push(await espeak.phonemize(chunk))
        result = await request({text, ipa})
      } else result = await request({grams})
    } catch (error) {
      if (child.stdout.readableEnded) throw error
      result = {error: error.message}
    }
    if (!process.stdout.write(JSON.stringify(result) + '\n')) await once(process.stdout, 'drain')
  }
} finally {
  child.stdin.end()
}
