// Builds the Rust engine (tts/runtime) into dist/ with wasm-pack; run tsc after. Needs cargo and wasm-pack.
import {execFileSync} from 'node:child_process'
import {readFile, readdir, rm, writeFile} from 'node:fs/promises'
import {createHash} from 'node:crypto'

execFileSync('wasm-pack', ['build', '../runtime', '--release', '--target', 'web', '--no-pack', '--no-typescript',
  '--out-dir', '../web/dist', '--out-name', 'runtime', '--', '--features', 'web'], {stdio: 'inherit'})
for (const language of ['hin', 'zho-hans', 'jpn', 'kor', 'tha']) {
  execFileSync('wasm-pack', ['build', '../frontends', '--release', '--target', 'web', '--no-pack', '--no-typescript',
    '--out-dir', '../web/dist', '--out-name', 'frontend-' + language, '--', '--no-default-features',
    '--features', 'web,' + language], {stdio: 'inherit'})
}
await rm('dist/.gitignore')
const hash = createHash('sha256').update(await readFile('dist/runtime_bg.wasm')).digest('hex')
// GitHub Pages retains its older language bundles alongside the previous package.
const legacy = process.env.LEXIDE_LEGACY_VOICES || './voices/'
await writeFile('dist/assets.mjs', `export const wasmHash = '${hash}'
export const legacyVoiceBase = new URL(${JSON.stringify(legacy)}, import.meta.url)
`)

const licenses = '../frontends/licenses/'
const notices = [await readFile('../frontends/NOTICE', 'utf8')]
for (const file of (await readdir(licenses)).sort()) {
  notices.push(file + '\n\n' + await readFile(licenses + file, 'utf8'))
}
await writeFile('dist/frontend-notices.txt', notices.join('\n\n'))
