import {loadVoice} from './v32/index.js'
import {englishURL} from './v32/catalog.js'
import {loadEspeak} from './espeak-ng/index.mjs'

const el = id => document.getElementById(id)
const field = el('text')
const speaker = el('speaker')
const speak = el('speak')
const status = el('status')
el('model').href = englishURL
let voice, context, reading

function message(text, error = false) {
  status.classList.toggle('error', error)
  status.textContent = text
}

function progress({phase, asset, loaded, total}) {
  if (asset === 'voice' && phase === 'download') {
    const amount = total ? Math.round(loaded / total * 100) + '%' : (loaded / 1e6).toFixed(1) + ' MB'
    message('Downloading the English model… ' + amount)
  } else if (phase === 'sessions' || phase === 'warmup') {
    message('Preparing the voices…')
  }
}

async function prepare() {
  speak.disabled = true
  message('Loading the English model…')
  try {
    const espeak = await loadEspeak('en-us', {selectedDictionaryOnly: true})
    voice = await loadVoice('eng', espeak, {onProgress: progress})
    for (const name of voice.speakers) {
      speaker.add(new Option(name[0].toUpperCase() + name.slice(1), name))
    }
    speaker.disabled = false
    speak.textContent = 'Play'
    message('Ready to play.')
  } catch (error) {
    message(error.message || String(error), true)
    speak.textContent = 'Retry'
  } finally {
    speak.disabled = false
  }
}

function stop() {
  if (!reading) return
  for (const node of reading.nodes) {
    node.onended = null
    node.stop()
    node.disconnect()
  }
  reading = undefined
  speak.textContent = 'Play'
  message('')
}

// Bound frame attention on long passages. Short inputs (notably numbers)
// can also expand past a model limit after phonemization.
async function* synthesize(text, run) {
  if (reading !== run) return
  if (text.length <= 200) {
    try {
      yield await voice.speak(text, {speaker: speaker.value})
      return
    } catch (error) {
      if (!/exceeds (the voice (token|frame) limit|BERT's 512-token context)/.test(error.message)) throw error
    }
  }
  const middle = text.length / 2
  const cuts = [...text.matchAll(/\s+/gu)].map(match => match.index)
  if (!cuts.length) throw new Error('This word is too long to read.')
  const cut = cuts.reduce((a, b) => Math.abs(a - middle) <= Math.abs(b - middle) ? a : b)
  yield* synthesize(text.slice(0, cut), run)
  yield* synthesize(text.slice(cut).trimStart(), run)
}

async function* sentences(text, run) {
  const parts = Intl.Segmenter ? new Intl.Segmenter('en', {granularity: 'sentence'}).segment(text) : [{segment: text}]
  for (const {segment} of parts) {
    if (reading !== run) return
    if (segment.trim()) yield* synthesize(segment.trim(), run)
  }
}

async function play(text) {
  const run = reading = {nodes: new Set(), done: false}
  speak.textContent = 'Stop'
  message('Generating speech…')
  try {
    // Resume from the tap, before synthesis, including on iOS in silent mode.
    if (navigator.audioSession) navigator.audioSession.type = 'playback'
    context ??= new AudioContext()
    const ready = context.resume()
    const silence = context.createBufferSource()
    silence.buffer = context.createBuffer(1, 1, context.sampleRate)
    silence.connect(context.destination)
    silence.start()
    await ready
    let next = 0
    for await (const {samples, sampleRate} of sentences(text, run)) {
      if (reading !== run) return
      const node = context.createBufferSource()
      node.buffer = context.createBuffer(1, samples.length, sampleRate)
      node.buffer.copyToChannel(samples, 0)
      node.connect(context.destination)
      run.nodes.add(node)
      node.onended = () => {
        run.nodes.delete(node)
        node.disconnect()
        if (run === reading && run.done && !run.nodes.size) stop()
      }
      next = Math.max(next, context.currentTime)
      node.start(next)
      next += node.buffer.duration
      message('Playing…')
    }
    run.done = true
    if (reading === run && !run.nodes.size) stop()
  } catch (error) {
    if (reading !== run) return
    stop()
    message(error.message || String(error), true)
  }
}

speaker.onchange = field.oninput = stop
el('demo').onsubmit = event => {
  event.preventDefault()
  if (!voice) return prepare()
  if (reading) return stop()
  const text = field.value.trim()
  if (!text) return message('Enter some text first.', true)
  play(text)
}
prepare()
