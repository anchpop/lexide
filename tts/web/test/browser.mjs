// CHROMIUM_PATH=/path/to/chromium pnpm test:browser /path/to/voices (holding <sha256>.safetensors)
// Set ESPEAK_DIST to also exercise text through a local build of ../../web-espeak.
import assert from 'node:assert/strict'
import {createServer} from 'node:http'
import {readFile} from 'node:fs/promises'
import {basename, join} from 'node:path'
import {chromium} from 'playwright-core'

const voicesDir = process.argv[2]
if (!voicesDir) throw new Error('Supply the directory of voice bundles')
const dist = new URL('../dist/', import.meta.url)
const {voices, voiceUrl} = await import(new URL('catalog.js', dist))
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
  if (/^\/pkg\/[\w.-]+$/.test(req.url)) data = await readFile(new URL(basename(req.url), dist)).catch(() => undefined)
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
  await page.context().route(voiceUrl('*'), async route => {
    const name = basename(route.request().url())
    requests.push(name)
    await route.fulfill({body: await readFile(join(voicesDir, name)), headers: {'Access-Control-Allow-Origin': '*'}})
  })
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
  assert.ok(!requests.slice(start).some(url => /\.(wasm|safetensors)$/.test(url)))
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
  for (const {language, voice, text} of JSON.parse(await readFile(new URL('../../../tagging/web-demo/www/pizza/languages.json', import.meta.url)))) {
    if (voice && !process.env.ESPEAK_DIST) continue
    const start = requests.length
    const seconds = await page.evaluate(async ({language, voice, text}) => {
      const {loadVoice} = await import('/pkg/index.js')
      const source = voice ? await (await import('/espeak/index.mjs')).loadEspeak(voice, {selectedDictionaryOnly: true}) : 'text'
      const speech = await loadVoice(language, source)
      try {
        const {samples, sampleRate} = await speech.speak(text)
        return samples.some(x => Math.abs(x) > 0.01) && samples.length / sampleRate
      } finally { speech.release() }
    }, {language, voice, text})
    assert.ok(seconds > 0.5)
    const assets = requests.slice(start).filter(path => /\/frontend-|safetensors$/.test(path))
    const expected = language === 'eng' ? [] : [voices.get(language) + '.safetensors']
    if (!voice) expected.push('/pkg/frontend-' + language + '.js', '/pkg/frontend-' + language + '_bg.wasm')
    assert.deepEqual(assets.sort(), expected.sort())
    console.log(language, seconds.toFixed(2), 's, loaded only its own voice and front end')
  }
} finally {
  await browser.close()
  server.close()
}
