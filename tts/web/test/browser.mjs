// CHROMIUM_PATH=/path/to/chromium pnpm test:browser /path/to/pizza-v35.safetensors [built-in-voice.voca ...]
// Set ESPEAK_DIST to also exercise text through a local build of ../../web-espeak.
import assert from 'node:assert/strict'
import {createServer} from 'node:http'
import {readFile} from 'node:fs/promises'
import {basename, join, relative} from 'node:path'
import {fileURLToPath} from 'node:url'
import {chromium} from 'playwright-core'

const [pizzaPath, ...builtinPaths] = process.argv.slice(2)
if (!pizzaPath) throw new Error('Supply the English Pizza v35 SafeTensors bundle')
const dist = new URL('../dist/', import.meta.url)
const {english} = await import(new URL('catalog.js', dist))
const {legacyVoiceBase} = await import(new URL('assets.mjs', dist))
const location = relative(fileURLToPath(dist), fileURLToPath(legacyVoiceBase)).replaceAll('\\', '/')
const legacy = new URL(location + '/', 'http://localhost/pkg/').pathname
const files = new Map(builtinPaths.map(p => [legacy + basename(p), p]))
files.set(`/pkg/voices/${english}.safetensors`, pizzaPath)
const requests = []
const server = createServer(async (req, res) => {
  requests.push(req.url)
  res.setHeader('Access-Control-Allow-Origin', '*')
  if (req.url !== '/single') {
    res.setHeader('Cross-Origin-Opener-Policy', 'same-origin')
    res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp')
  }
  if (['/', '/single'].includes(req.url)) {
    res.setHeader('Content-Type', 'text/html')
    return res.end('<!doctype html><title>Voice test</title>')
  }
  let data
  if (files.has(req.url)) data = await readFile(files.get(req.url))
  else if (/^\/pkg\/[\w.-]+$/.test(req.url)) data = await readFile(new URL(basename(req.url), dist)).catch(() => undefined)
  else if (process.env.ESPEAK_DIST && /^\/espeak\/[\w.-]+$/.test(req.url)) {
    data = await readFile(join(process.env.ESPEAK_DIST, basename(req.url))).catch(() => undefined)
  }
  if (!data) { res.writeHead(404); return res.end() }
  res.setHeader('Content-Type', req.url.endsWith('js') ? 'text/javascript'
    : req.url.endsWith('.wasm') ? 'application/wasm' : 'application/octet-stream')
  res.setHeader('Content-Length', data.length)
  res.end(data)
})
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve))
const browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH, args: ['--disable-dev-shm-usage']})
try {
  const page = await browser.newPage()
  const origin = 'http://127.0.0.1:' + server.address().port
  await page.goto(origin)
  const rows = JSON.parse(await readFile(new URL('utterances.json', import.meta.url)))
  async function load() {
    return page.evaluate(async () => {
      const {loadVoice} = await import('/pkg/index.js')
      const start = performance.now()
      const events = []
      window.voice = await loadVoice('eng', {onProgress: e => {
        if (e.elapsedMs !== undefined || !e.asset) events.push({...e, time: performance.now() - start})
      }})
      return {total: performance.now() - start, events}
    })
  }
  const cold = await load()
  assert.equal(cold.events.filter(e => e.phase === 'download').length, 2)
  console.log('cold', JSON.stringify(cold))
  const spoken = await page.evaluate(async rows => {
    const results = []
    for (const [i, speaker] of voice.speakers.entries()) {
      const request = {speaker, seed: i}
      const {grams} = rows[i % rows.length]
      const [a, b] = [await voice.speak(grams, request), await voice.speak(grams, request)]
      if (a.sampleRate !== 24000 || !a.samples.some(x => Math.abs(x) > 0.001) || a.samples.some(x => !(Math.abs(x) <= 1))) {
        throw new Error('Bad audio for ' + speaker)
      }
      if (a.samples.length !== b.samples.length || a.samples.some((x, j) => x !== b.samples[j])) {
        throw new Error('Same speaker and seed differ for ' + speaker)
      }
      results.push(a.samples.length)
    }
    const errors = []
    for (const bad of [{speed: 1}, {speaker: 'nobody'}, {seed: 1.5}, {take: 0}]) {
      await voice.speak(rows[0].grams, bad).then(() => errors.push('accepted ' + JSON.stringify(bad)), () => {})
    }
    await voice.speak([{words: ['.'], pos: ['PUNCT'], count: 0, phonemes: ''}])
      .then(() => errors.push('accepted silence'), e => /speech|spoken words/.test(e.message) || errors.push(e.message))
    if (errors.length) throw new Error(errors.join('; '))
    return results
  }, rows)
  assert.equal(spoken.length, 6)
  console.log('reproducible samples per request', spoken)
  if (process.env.ESPEAK_DIST) {
    const lengths = await page.evaluate(async () => {
      const {loadVoice} = await import('/pkg/index.js')
      const {loadEspeak} = await import('/espeak/index.mjs')
      const voice = await loadVoice('eng', await loadEspeak('en-us', {selectedDictionaryOnly: true}))
      const lengths = []
      for (const text of ['Wait, are you sure?', '‘Don’t’ – d’Artagnan… (hello)!', 'It was only a line.']) {
        lengths.push((await voice.speak(text)).samples.length)
      }
      voice.release()
      return lengths
    })
    assert.ok(lengths.every(n => n > 0))
    console.log('espeak samples per sentence', lengths)
  }
  await page.evaluate(async () => {
    voice.release()
    const cache = await (await navigator.storage.getDirectory()).getDirectoryHandle('lexide-speech')
    await cache.getFileHandle('voice-obsolete', {create: true})
  })
  const start = requests.length
  const cached = await load()
  assert.equal(cached.events.filter(e => e.phase === 'opfs').length, 2)
  assert.ok(!requests.slice(start).some(url => /\.(wasm|voca|safetensors)$/.test(url)))
  console.log('cached', JSON.stringify(cached))
  assert.equal(await page.evaluate(async () => {
    const dir = await (await navigator.storage.getDirectory()).getDirectoryHandle('lexide-speech')
    const keys = []
    for await (const key of dir.keys()) keys.push(key)
    return keys.includes('voice-obsolete')
  }), false)
  await page.goto(origin + '/single')
  assert.equal(await page.evaluate(() => crossOriginIsolated), false)
  await load()
  assert.ok(await page.evaluate(async grams => (await voice.speak(grams)).samples.length > 0, rows[0].grams))
  await page.evaluate(() => voice.release())
  assert.ok(!requests.some(path => path.startsWith('/pkg/frontend-')))
  assert.equal(requests.filter(path => path.endsWith('.safetensors')).length, 1)
  const selectedVoices = requests.filter(path => path.endsWith('.voca'))
  for (const path of builtinPaths) {
    const voicePath = legacy + basename(path)
    assert.ok(!selectedVoices.includes(voicePath), 'English loaded ' + voicePath)
    const bundle = await readFile(path)
    const {textFrontend} = JSON.parse(bundle.subarray(4, 4 + bundle.readUInt32LE()).toString())
    assert.ok(textFrontend)
    const start = requests.length
    const audible = await page.evaluate(async lang => {
      const {loadVoice} = await import('/pkg/index.js')
      const voice = await loadVoice(lang, 'text')
      try { return (await voice.speak('A2', {take: 0})).samples.some(x => Math.abs(x) > 0.001) }
      finally { voice.release() }
    }, textFrontend)
    assert.ok(audible)
    const assets = requests.slice(start).filter(path => path.includes('/frontend-') || path.endsWith('.voca'))
    assert.deepEqual(assets.sort(), [voicePath, '/pkg/frontend-' + textFrontend + '.js', '/pkg/frontend-' + textFrontend + '_bg.wasm'].sort())
    console.log(textFrontend, 'loaded only its voice and front end')
  }
} finally {
  await browser.close()
  server.close()
}
