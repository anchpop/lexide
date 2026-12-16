import {loadVoice} from './v32-int8/index.js'
import {loadEspeak} from './espeak-ng/index.mjs'

const el = id => document.getElementById(id)
const field = el('text')
const speak = el('speak')
const language = el('language')
let current, context, source, activeButton
let generation = 0

function report(error) {
  el('error').textContent = error.message || String(error)
}

async function read(url) {
  const response = await fetch(url)
  if (!response.ok) throw new Error(`Could not load ${url} (HTTP ${response.status})`)
  return response
}

// Unlock synchronously during every tap, including on an iPhone in silent mode.
function unlock() {
  if (navigator.audioSession) navigator.audioSession.type = 'playback'
  context ??= new AudioContext()
  const ready = context.resume()
  const silence = context.createBufferSource()
  silence.buffer = context.createBuffer(1, 1, context.sampleRate)
  silence.connect(context.destination)
  silence.start()
  return ready
}

function finish() {
  if (activeButton) activeButton.textContent = 'Play'
  activeButton = undefined
  if (source) {
    source.onended = null
    source.stop()
    source.disconnect()
    source = undefined
  }
}

async function listen(button, makeBuffer) {
  const id = ++generation
  try {
    const ready = unlock()
    const stopping = button === activeButton
    finish()
    el('error').textContent = ''
    if (stopping) { await ready; return }
    activeButton = button
    button.textContent = 'Loading…'
    if (context.state !== 'running') el('error').textContent = 'Audio ' + context.state
    await ready
    if (id !== generation) return
    if (context.state !== 'running') throw new Error('Audio ' + context.state)
    el('error').textContent = ''
    const buffer = await makeBuffer()
    if (id !== generation) return
    source = context.createBufferSource()
    source.buffer = buffer
    source.connect(context.destination)
    source.onended = () => {
      if (id === generation) {
        source.disconnect()
        source = undefined
        finish()
      }
    }
    source.start()
    button.textContent = 'Stop'
  } catch (error) {
    if (id === generation) { finish(); report(error) }
  }
}

async function synthesize(voice, text) {
  try { return await voice.speak(text, {speaker: 'achernar'}) }
  catch (error) {
    if (!/exceeds the voice (token|frame) limit|exceeds BERT's 512-token context/.test(error.message)) throw error
  }
  const middle = text.length / 2
  let cuts = [...text.matchAll(/(?<=[.!?。！？।])\s*(?=\S)/gu)].map(match => match.index)
  if (!cuts.length) cuts = [...text.matchAll(/\s+(?=\S)/gu)].map(match => match.index)
  if (!cuts.length && /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Thai}]/u.test(text)) {
    const words = new Intl.Segmenter(field.lang, {granularity: 'word'}).segment(text)
    cuts = [...words].map(word => word.index).filter(index => index > 0)
  }
  if (!cuts.length) throw new Error('This word exceeds the voice token limit.')
  const cut = cuts.reduce((a, b) => Math.abs(a - middle) <= Math.abs(b - middle) ? a : b)
  const a = await synthesize(voice, text.slice(0, cut))
  const b = await synthesize(voice, text.slice(cut).trimStart())
  const samples = new Float32Array(a.samples.length + b.samples.length)
  samples.set(a.samples)
  samples.set(b.samples, a.samples.length)
  return {samples, sampleRate: a.sampleRate}
}

el('demo').onsubmit = event => {
  event.preventDefault()
  const text = field.value.trim()
  listen(speak, async () => {
    // English has an instant sample while its first local reading is being prepared.
    if (current.language === 'eng' && text === current.text && !current.sample) {
      return context.decodeAudioData(await (await read('./clips/default.mp3?v=32-int8')).arrayBuffer())
    }
    const {samples, sampleRate} = text === current.text && current.sample
      ? current.sample : await synthesize(await prepare(current), text)
    const buffer = context.createBuffer(1, samples.length, sampleRate)
    buffer.copyToChannel(samples, 0)
    return buffer
  })
}

function prepare(choice) {
  const signal = choice.controller.signal
  choice.ready ??= (choice.voiceName
    ? loadEspeak(choice.voiceName, {signal, selectedDictionaryOnly: true})
    : Promise.resolve('text'))
    .then(source => loadVoice(choice.language, source, {signal}))
    .then(voice => {
      if (choice !== current) {
        voice.release()
        throw new Error('Language changed')
      }
      choice.voice = voice
      return voice
    }).catch(error => {
      choice.ready = undefined
      throw error
    })
  return choice.ready
}

async function chart() {
  const models = await (await read('./speeds.json?v=32-int8')).json()
  const max = Math.max(...models.map(model => model.speed))
  for (const {name, id, speed} of models) {
    const label = document.createElement(id === 'pizza' ? 'strong' : 'span')
    label.textContent = name
    const button = document.createElement('button')
    button.textContent = 'Play'
    button.setAttribute('aria-label', name + ' audio sample')
    button.onclick = () => listen(button, async () => {
      const response = await read('./clips/' + id + '.mp3' + (id === 'pizza' ? '?v=32-int8' : ''))
      return context.decodeAudioData(await response.arrayBuffer())
    })
    const track = document.createElement('div')
    track.className = 'track'
    const bar = document.createElement('span')
    bar.className = id === 'pizza' ? 'bar pizza' : 'bar'
    bar.style.width = (speed / max * 100) + '%'
    const value = document.createElement('span')
    value.className = 'value'
    value.textContent = speed.toFixed(1) + '×'
    track.append(bar, value)
    el('chart').append(label, button, track)
  }
}

async function languages() {
  const choices = await (await read('./languages.json')).json()
  for (const {name, language: code, available} of choices) {
    if (available && code === 'eng') language.add(new Option(name, code))
  }
  language.onchange = () => {
    ++generation
    finish()
    current?.controller.abort()
    const {language: code, voice: voiceName, locale, text} = choices.find(item => item.language === language.value)
    // Swap in the new language's example, but keep anything the visitor typed.
    if (!field.value.trim() || field.value === current?.text) field.value = text
    current = {language: code, voiceName, text, controller: new AbortController()}
    field.lang = locale || voiceName
    el('error').textContent = ''
    const choice = current
    prepare(choice).then(async voice => {
      if (code === 'eng') choice.sample = await synthesize(voice, text)
    }).catch(error => { if (choice === current) report(error) })
  }
  language.onchange()
  speak.textContent = 'Play'
  speak.disabled = false
}

chart().catch(report)
languages().catch(report)
