//! Simplified-script Standard Mandarin grapheme-to-phoneme: g2pM, ported.
//!
//! espeak's `cmn` voice is not the label source for Mandarin. Polyphone
//! disambiguation is contextual (行 xíng/háng, 了 le/liǎo) and tone must
//! come from the reading, not the character. lexide labels Mandarin with
//! [g2pM](https://github.com/kakaobrain/g2pM) (Apache-2.0): a CEDICT digest gives
//! each character its readings, and a one-layer BiLSTM (64-d character
//! embeddings, 32-d hidden per direction, two dense layers) picks the reading
//! for the 791 polyphonic characters from sentence context. The weights,
//! vocabulary, and dictionary are embedded (`data/`, ~1.7 MB); the forward
//! pass is a few hundred lines of plain arithmetic.
//!
//! Pinyin then becomes IPA through the `pinyin_to_ipa` package's tables
//! (Duanmu 2007 / Lin 2007 conventions), precomputed for every syllable g2pM
//! can emit and embedded as `data/syllables.tsv`, so pypinyin's syllable
//! splitting does not need porting. The tokenization and tone placement are
//! lexide's `mandarin_labels`, with shared diphthong spellings and surface
//! third-tone/不/一 sandhi: the tone number attaches to the phone that
//! carries the pitch contour (or, for the neutral tone, the first vowel-like
//! phone); pitch letters themselves are not tokens.
//!
use std::collections::HashMap;
use std::sync::OnceLock;

const EMBED: usize = 64;
const HIDDEN: usize = 32;
const PAD: usize = 0;
const UNK: usize = 1;
const BOS: usize = 2;
const EOS: usize = 3;

static CHARS: &str = include_str!("data/chars.txt");
static CLASSES: &str = include_str!("data/classes.txt");
static CEDICT: &str = include_str!("data/cedict.tsv");
static SYLLABLES: &str = include_str!("data/syllables.tsv");
static WEIGHTS: &[u8] = include_bytes!("data/weights.bin");

struct Model {
    char_index: HashMap<char, usize>,
    classes: Vec<&'static str>,
    /// Character → readings (pinyin with tone digit), first is the default.
    cedict: HashMap<char, Vec<&'static str>>,
    /// Toneless pinyin → IPA variants; each variant is phones with a `0`
    /// placeholder on the tone-bearing phone.
    syllables: HashMap<&'static str, Vec<Vec<&'static str>>>,
    embedding: Vec<f32>,
    fw: Lstm,
    bw: Lstm,
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    fc2_w: Vec<f32>,
    fc2_b: Vec<f32>,
}

struct Lstm {
    w_ih: Vec<f32>, // [4H, E]
    w_hh: Vec<f32>, // [4H, H]
    b_ih: Vec<f32>,
    b_hh: Vec<f32>,
}

fn model() -> &'static Model {
    static MODEL: OnceLock<Model> = OnceLock::new();
    MODEL.get_or_init(Model::load)
}

impl Model {
    fn load() -> Model {
        // Rows 0..4 are the special tokens (<PAD>, <UNK>, BOS, EOS), which
        // are multi-character strings; every other row is one character.
        let rows: Vec<&str> = CHARS.lines().collect();
        assert_eq!(rows[PAD], "<PAD>");
        assert_eq!(rows[UNK], "<UNK>");
        let char_index = rows
            .iter()
            .enumerate()
            .filter_map(|(i, l)| {
                let mut it = l.chars();
                let c = it.next()?;
                it.next().is_none().then_some((c, i))
            })
            .collect();
        let n_chars = rows.len();
        let classes: Vec<&str> = CLASSES.lines().collect();
        let cedict = CEDICT
            .lines()
            .map(|l| {
                let (c, prons) = l.split_once('\t').expect("cedict.tsv line");
                let c = c.chars().next().expect("cedict char");
                (c, prons.split(',').collect())
            })
            .collect();
        let syllables = SYLLABLES
            .lines()
            .map(|l| {
                let (syl, variants) = l.split_once('\t').expect("syllables.tsv line");
                (
                    syl,
                    variants
                        .split(" ; ")
                        .map(|v| v.split('|').collect())
                        .collect(),
                )
            })
            .collect();

        let mut off = 0usize;
        let mut take = |n: usize| -> Vec<f32> {
            let bytes = &WEIGHTS[off..off + 4 * n];
            off += 4 * n;
            bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect()
        };
        let n_classes = classes.len();
        let embedding = take(n_chars * EMBED);
        let fw = Lstm {
            w_ih: take(4 * HIDDEN * EMBED),
            w_hh: take(4 * HIDDEN * HIDDEN),
            b_ih: take(4 * HIDDEN),
            b_hh: take(4 * HIDDEN),
        };
        let bw = Lstm {
            w_ih: take(4 * HIDDEN * EMBED),
            w_hh: take(4 * HIDDEN * HIDDEN),
            b_ih: take(4 * HIDDEN),
            b_hh: take(4 * HIDDEN),
        };
        let fc1_w = take(HIDDEN * 2 * HIDDEN);
        let fc1_b = take(HIDDEN);
        let fc2_w = take(n_classes * HIDDEN);
        let fc2_b = take(n_classes);
        assert_eq!(off, WEIGHTS.len(), "weights.bin size mismatch");
        Model {
            char_index,
            classes,
            cedict,
            syllables,
            embedding,
            fw,
            bw,
            fc1_w,
            fc1_b,
            fc2_w,
            fc2_b,
        }
    }

    fn embed(&self, id: usize) -> &[f32] {
        &self.embedding[id * EMBED..(id + 1) * EMBED]
    }

    /// Hidden states of one direction over `ids` (in the order given).
    fn run_lstm(&self, lstm: &Lstm, ids: &[usize]) -> Vec<[f64; HIDDEN]> {
        let mut h = [0f64; HIDDEN];
        let mut c = [0f64; HIDDEN];
        let mut out = Vec::with_capacity(ids.len());
        for &id in ids {
            let x = self.embed(id);
            // PyTorch gate order: i, f, g, o — each a block of HIDDEN rows.
            let mut gates = [0f64; 4 * HIDDEN];
            for (r, g) in gates.iter_mut().enumerate() {
                let mut acc = lstm.b_ih[r] as f64 + lstm.b_hh[r] as f64;
                let wi = &lstm.w_ih[r * EMBED..(r + 1) * EMBED];
                for (a, b) in wi.iter().zip(x) {
                    acc += *a as f64 * *b as f64;
                }
                let wh = &lstm.w_hh[r * HIDDEN..(r + 1) * HIDDEN];
                for (a, b) in wh.iter().zip(&h) {
                    acc += *a as f64 * b;
                }
                *g = acc;
            }
            let sigmoid = |v: f64| 1.0 / (1.0 + (-v).exp());
            for k in 0..HIDDEN {
                let i = sigmoid(gates[k]);
                let f = sigmoid(gates[HIDDEN + k]);
                let g = gates[2 * HIDDEN + k].tanh();
                let o = sigmoid(gates[3 * HIDDEN + k]);
                c[k] = f * c[k] + i * g;
                h[k] = o * c[k].tanh();
            }
            out.push(h);
        }
        out
    }

    /// Class index of the reading for each position in `poly` (indices into
    /// `ids`, which already carry BOS/EOS).
    fn predict(&self, ids: &[usize], poly: &[usize]) -> Vec<usize> {
        let fw = self.run_lstm(&self.fw, ids);
        let rev: Vec<usize> = ids.iter().rev().copied().collect();
        let mut bw = self.run_lstm(&self.bw, &rev);
        bw.reverse();
        poly.iter()
            .map(|&t| {
                let mut hidden = [0f64; 2 * HIDDEN];
                hidden[..HIDDEN].copy_from_slice(&fw[t]);
                hidden[HIDDEN..].copy_from_slice(&bw[t]);
                let mut l1 = [0f64; HIDDEN];
                for (j, v) in l1.iter_mut().enumerate() {
                    let mut acc = self.fc1_b[j] as f64;
                    for (a, b) in self.fc1_w[j * 2 * HIDDEN..(j + 1) * 2 * HIDDEN]
                        .iter()
                        .zip(&hidden)
                    {
                        acc += *a as f64 * b;
                    }
                    *v = acc.max(0.0);
                }
                let mut best = (f64::NEG_INFINITY, 0usize);
                for k in 0..self.classes.len() {
                    let mut acc = self.fc2_b[k] as f64;
                    for (a, b) in self.fc2_w[k * HIDDEN..(k + 1) * HIDDEN].iter().zip(&l1) {
                        acc += *a as f64 * b;
                    }
                    if acc > best.0 {
                        best = (acc, k);
                    }
                }
                best.1
            })
            .collect()
    }
}

fn tone_digit(reading: &str) -> Option<u8> {
    reading.chars().last()?.to_digit(10).map(|t| t as u8)
}

/// Words to segment by, with the reading of each character (pinyin with a tone
/// digit) where the words are known to be read otherwise than g2pM thinks.
pub type Dictionary = HashMap<String, Vec<String>>;

/// `words.txt`: a word, then its readings if it has any, tab-separated.
pub fn dictionary(txt: &str) -> Dictionary {
    txt.lines()
        .map(|line| {
            let mut fields = line.split('\t').map(str::to_owned);
            (fields.next().unwrap(), fields.collect())
        })
        .collect()
}

pub fn words(text: &str) -> Vec<(String, String)> {
    static WORDS: OnceLock<Dictionary> = OnceLock::new();
    analyze(
        text,
        WORDS.get_or_init(|| dictionary(include_str!("data/words.txt"))),
    )
}

/// The words of a text and their phones.
pub fn analyze(text: &str, dict: &Dictionary) -> Vec<(String, String)> {
    let chars: Vec<char> = text.chars().collect();
    let mut spans = Vec::new();
    let mut owners = Vec::new();
    let mut known = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let word = |end: usize| chars[i..end].iter().collect::<String>();
        let end = (i + 1..=(i + 12).min(chars.len()))
            .rev()
            .find(|&end| dict.contains_key(&word(end)))
            .unwrap_or(i + 1);
        owners.resize(end, Some(spans.len()));
        if let Some(readings) = dict.get(&word(end)) {
            known.extend(readings.iter().map(|r| Some(r.as_str())));
        }
        known.resize(end, None);
        spans.push(i..end);
        i = end;
    }
    let phones = phonemize(text, &owners, &known);
    spans
        .into_iter()
        .map(|span| (chars[span.clone()].iter().collect(), phones[span].join(" ")))
        .collect()
}

/// The pinyin g2pM knows for a character, the default first.
pub fn readings(c: char) -> &'static [&'static str] {
    model().cedict.get(&c).map_or(&[], Vec::as_slice)
}

/// One marked phone string per input character. Unknown characters have
/// empty strings so the caller can keep the surrounding words. `known` readings
/// take the place of g2pM's.
fn phonemize(text: &str, words: &[Option<usize>], known: &[Option<&str>]) -> Vec<String> {
    let m = model();
    // g2pM sees the whole string (punctuation included) as context; keep
    // that, so predictions match the reference implementation.
    let chars: Vec<char> = text.chars().collect();
    let mut ids: Vec<usize> = Vec::with_capacity(chars.len() + 2);
    ids.push(BOS);
    let mut poly: Vec<usize> = Vec::new();
    let mut readings: Vec<Option<&str>> = Vec::with_capacity(chars.len());
    for (i, &c) in chars.iter().enumerate() {
        ids.push(m.char_index.get(&c).copied().unwrap_or(UNK));
        match m.cedict.get(&c) {
            Some(prons) if prons.len() > 1 => {
                poly.push(i + 1);
                readings.push(None);
            }
            Some(prons) => readings.push(Some(prons[0])),
            None => {
                // Anything letter-like without a reading — a rare Han
                // character, kana, Hangul, fullwidth or accented Latin — is
                // spoken but would be missing from the labels.
                readings.push(None);
            }
        }
    }
    ids.push(EOS);
    let _ = PAD;
    if !poly.is_empty() {
        let preds = m.predict(&ids, &poly);
        for (&t, cls) in poly.iter().zip(preds) {
            readings[t - 1] = Some(m.classes[cls]);
        }
    }
    for (reading, known) in readings.iter_mut().zip(known) {
        *reading = known.or(*reading);
    }

    let citation_tones: Vec<_> = readings
        .iter()
        .map(|reading| reading.as_deref().and_then(tone_digit))
        .collect();
    // A neutral syllable still has its character's tone for the 一 and 不
    // rules: 一个 is yí ge, because 个 is gè.
    let lexical_tones: Vec<_> = citation_tones
        .iter()
        .zip(&chars)
        .map(|(&tone, c)| match tone {
            Some(5) => m
                .cedict
                .get(c)
                .and_then(|prons| prons.iter().filter_map(|p| tone_digit(p)).find(|&t| t != 5))
                .or(tone),
            _ => tone,
        })
        .collect();
    let surface_tones = sandhi(&chars, &citation_tones, &lexical_tones, words);
    let mut out = Vec::new();
    for (i, reading) in readings.into_iter().enumerate() {
        let Some(reading) = reading else {
            out.push(String::new());
            continue;
        };
        let mut pinyin = reading.replace("u:", "v");
        // g2pM tags erhua 儿 two ways: a full "er2" syllable in 这儿, but the
        // bare suffix "r5" in 哪儿. Same sound; normalize to the syllable.
        if pinyin == "r5" {
            pinyin = "er5".to_string();
        }
        let (syl, tone) = match pinyin.char_indices().last() {
            Some((idx, t @ '1'..='5'))
                if !pinyin[..idx].is_empty()
                    && pinyin[..idx].chars().all(|c| c.is_ascii_lowercase()) =>
            {
                (&pinyin[..idx], t as u8 - b'0')
            }
            // Multi-syllable "readings" (unit characters like ㎏) and
            // toneless entries: g2pM has no usable reading.
            _ => {
                out.push(String::new());
                continue;
            }
        };
        let tone = surface_tones[i].unwrap_or(tone);
        let Some(variants) = m.syllables.get(syl) else {
            out.push(String::new());
            continue;
        };
        let variant = &variants[0];
        let mut phonemes = Vec::with_capacity(variant.len());
        let mut tones = Vec::with_capacity(variant.len());
        let mut assigned = false;
        for phone in variant {
            let bears = phone.contains('0');
            phonemes.push(phone.replace('0', ""));
            // Tone 5 has no contour, so nothing bears it here; see below.
            tones.push((bears && !assigned && tone != 5).then_some(tone));
            assigned |= bears && tone != 5;
        }
        if !assigned {
            // Neutral tone: attach to the first vowel-like phone (ɚ included
            // for toneless erhua).
            let bearer = phonemes.iter().position(|p| {
                p.chars()
                    .next()
                    .is_some_and(|c| "iyɨɯuɪʊeɤoəɚɛaɑɔɻɹzʐ".contains(c))
            });
            match bearer {
                Some(b) => tones[b] = Some(tone),
                None => {
                    out.push(String::new());
                    continue;
                }
            }
        }
        out.push(
            phonemes
                .into_iter()
                .zip(tones)
                .map(|(p, t)| match t {
                    Some(t) => format!("{p}{t}"),
                    None => p,
                })
                .collect::<Vec<_>>()
                .join(" "),
        );
    }
    out
}

/// Words whose third tone rises before a neutral syllable that is lexically a
/// third tone: 小姐 xiáojie. Most keep the low third (姐姐 jiějie, 耳朵,
/// 椅子), so this is a word list, not a rule.
const RISES_BEFORE_NEUTRAL: [[char; 2]; 1] = [['小', '姐']];

/// Realized tones, indexed by source character. `lexical` is the tone the 一
/// and 不 rules (and [`RISES_BEFORE_NEUTRAL`]) consult: the citation tone,
/// except that a neutral syllable keeps its character's tone (个 gè). `words` gives the word each character
/// belongs to where known; characters in no word count as
/// one unknown word, so without readings everything is one word.
///
/// Pauses block sandhi: clause punctuation, whitespace (subtitles mark clause
/// breaks with spaces), ellipses, dashes and the enumeration comma. Other
/// punctuation is transparent.
///
/// Third-tone sandhi is cyclic: inside a word it looks at the next syllable's
/// citation tone, and across a word boundary at the next word's surface tone,
/// so 小老鼠 is xiǎo láoshǔ, not xiáo láo shǔ.
fn sandhi(
    chars: &[char],
    citation: &[Option<u8>],
    lexical: &[Option<u8>],
    words: &[Option<usize>],
) -> Vec<Option<u8>> {
    assert_eq!(chars.len(), citation.len());
    let mut surface = citation.to_vec();
    let digit = |c: char| c.is_ascii_digit() || "〇零一二三四五六七八九".contains(c);
    let numeral = |c: char| digit(c) || "十百千万亿".contains(c);
    let same_word = |a: usize, b: usize| words[a] == words[b];
    // X不X and X一X with the same character on both sides: A-not-A questions
    // (要不要) and verb reduplication (看一看), where 不 and 一 are neutral. The
    // same 不 or 一 before X makes it a repeated word instead: 一个一个 is
    // yí ge yí ge, 不错不错 bú cuò bú cuò. So does an X that ends a longer
    // word: 现在 + 不在 is bú zài.
    let reduplicated = |i: usize| {
        i.checked_sub(1).is_some_and(|p| {
            chars.get(i + 1) == Some(&chars[p])
                && chars[p] != chars[i]
                && citation[p].is_some()
                && p.checked_sub(1).is_none_or(|pp| {
                    chars[pp] != chars[i] && (words[p].is_none() || words[pp] != words[p])
                })
        })
    };
    let mut next: Option<usize> = None;
    for i in (0..chars.len()).rev() {
        if chars[i].is_whitespace() || "。！？，；：.!?,;:…⋯—―～~、".contains(chars[i])
        {
            next = None;
            continue;
        }
        let Some(tone) = citation[i] else { continue };
        let next_lexical = next.and_then(|n| lexical[n]);
        // The 不 and 一 rules are about bù and yī. A supplied reading can be
        // another word written the same way: neutral in 对不起, fǒu for 不.
        surface[i] = Some(match chars[i] {
            '不' if tone == 4 => {
                if reduplicated(i) {
                    5
                } else if next_lexical == Some(4) {
                    2
                } else {
                    4
                }
            }
            '一' if tone == 1 => {
                // Ordinal, counting and compound-final uses keep tone 1: 第一,
                // 十一, 一二, weekdays (星期一 周一 礼拜一), months and dates
                // (一月 一号 一日), and 一 closing a lexical compound (统一 唯一
                // 万一 专一 同一 单一 划一 归一 之一 初一 合一). Except after 第,
                // both characters must be in one word: 不一样 is bù yíyàng,
                // 唯一一个 wéiyī yí ge.
                let counting = i.checked_sub(1).is_some_and(|p| {
                    chars[p] == '第'
                        || (same_word(p, i)
                            && (numeral(chars[p])
                                || "期周拜统唯万专同单划归之初合".contains(chars[p])))
                }) || chars
                    .get(i + 1)
                    .copied()
                    .is_some_and(|n| "月号日".contains(n) || digit(n));
                if reduplicated(i) {
                    5
                } else if counting {
                    1
                } else {
                    match next_lexical {
                        Some(1..=3) => 4,
                        Some(4) => 2,
                        _ => 1,
                    }
                }
            }
            _ if tone == 3 => {
                let next_tone = next.and_then(|n| {
                    if !same_word(i, n) {
                        surface[n]
                    } else if RISES_BEFORE_NEUTRAL.contains(&[chars[i], chars[n]]) {
                        lexical[n]
                    } else {
                        citation[n]
                    }
                });
                if next_tone == Some(3) { 2 } else { 3 }
            }
            _ => tone,
        });
        next = Some(i);
    }
    surface
}
