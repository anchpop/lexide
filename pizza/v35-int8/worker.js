import init, { Voice as Engine, PizzaVoice } from './runtime.js';
import { wasmHash, legacyVoiceBase } from './assets.mjs';
import { readAsset } from './cache.js';
import { english, englishURL, voices } from './catalog.js';
const progress = (progress) => self.postMessage({ progress });
let phonemize;
async function loadFrontend(language) {
    const module = await import(`./frontend-${language}.js`);
    await module.default();
    phonemize = text => module.phonemize(language, text);
}
async function load(language) {
    const hash = voices.get(language);
    if (!hash)
        throw new Error('No voice for ' + language);
    const pizza = hash === english;
    const root = await navigator.storage?.getDirectory?.().catch(() => undefined);
    const dir = await root?.getDirectoryHandle('lexide-speech', { create: true });
    const frontend = language.endsWith('/text') ? language.split('/')[0] : undefined;
    const [bundle, wasm] = await Promise.all([
        readAsset(dir, 'voice', hash, pizza ? englishURL : new URL(hash + '.voca', legacyVoiceBase), progress),
        readAsset(dir, 'wasm', wasmHash, new URL('./runtime_bg.wasm', import.meta.url), progress),
        frontend && loadFrontend(frontend),
    ]);
    await init({ module_or_path: wasm });
    progress({ phase: 'sessions' });
    const Voice = pizza ? PizzaVoice : Engine;
    const engine = new Voice(new Uint8Array(bundle));
    if (engine.textFrontend !== frontend)
        throw new Error('Voice front end does not match the catalog');
    progress({ phase: 'warmup' });
    engine.warmup();
    if (dir) {
        const keep = new Set([...voices.values()].map(hash => 'voice-' + hash));
        keep.add('wasm-' + wasmHash);
        for await (const name of dir.keys()) {
            if (!keep.has(name)) {
                await navigator.locks.request('lexide-speech-' + name, async () => {
                    await dir.removeEntry(name).catch((e) => { if (e.name !== 'NotFoundError')
                        throw e; });
                });
            }
        }
    }
    return engine;
}
// Each call sounds new unless the caller fixes Pizza's seed, or the older models' take.
const random = () => crypto.getRandomValues(new Uint32Array(1))[0];
function settings({ seed = engine instanceof PizzaVoice ? random() : 0, ...options } = {}) {
    if (!Number.isSafeInteger(seed))
        throw new RangeError('Invalid seed');
    if (engine instanceof PizzaVoice)
        return JSON.stringify({ ...options, seed: seed >>> 0 });
    const { take = random(), ...rest } = options;
    if (!Number.isSafeInteger(take))
        throw new RangeError('Invalid take');
    return JSON.stringify({ ...rest, take: take >>> 0, seed: seed >>> 0 });
}
let engine;
let queue = Promise.resolve();
self.onmessage = ({ data }) => {
    queue = queue.then(async () => {
        try {
            if ('language' in data) {
                engine = await load(data.language);
                self.postMessage({ id: data.id, value: { speakers: engine.speakers, espeak: engine.espeak } });
            }
            else if ('split' in data) {
                self.postMessage({ id: data.id, value: engine.chunks(data.split) });
            }
            else {
                const samples = 'grams' in data ? engine.speak(JSON.stringify(data.grams), settings(data.options))
                    : phonemize ? engine.speak(phonemize(data.text), settings(data.options))
                        : engine.speakText(data.text, data.ipa, settings(data.options));
                self.postMessage({ id: data.id, value: { samples, sampleRate: engine.sampleRate } }, { transfer: [samples.buffer] });
            }
        }
        catch (e) {
            self.postMessage({ id: data.id, error: e instanceof Error ? e.message : String(e) });
        }
    });
};
