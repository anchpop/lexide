// segment.mjs LANG FILE : every line's words and the marks between them, separated by \x1f (languages written without spaces).
import {readFileSync, writeFileSync} from 'node:fs'
const [lang, f] = process.argv.slice(2), s = new Intl.Segmenter(lang, {granularity: 'word'})
writeFileSync(f, readFileSync(f, 'utf8').split('\n').map(l => l ? Array.from(s.segment(l), x => x.segment).join('\x1f') : l).join('\n'))
