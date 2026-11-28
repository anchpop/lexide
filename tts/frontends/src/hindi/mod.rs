//! Hindi grapheme-to-phoneme: lexide's `schwa-stress-hin` chain, ported.
//!
//! espeak's `hi` voice is not used for Hindi. Its labels emit aspiration as a
//! standalone `ʰ`, which the pronunciation model's vocabulary does not have,
//! and it does not do schwa deletion — Hindi's central orthography-to-sound
//! problem. This chain instead:
//!
//! 1. transliterates Devanagari into Google's `hi_ur` unit scheme, with every
//!    inherent schwa written out (`transliterate.py` from
//!    aryamanarora/schwa-deletion, MIT);
//! 2. decides which schwas survive with that repo's logistic-regression
//!    classifier (phonological features of the five units either side;
//!    94–95% held-out accuracy per its authors);
//! 3. maps units to broad IPA, folding aspiration into its consonant and
//!    nasalization onto its vowel;
//! 4. assigns lexical stress with Roy's (2017) surface syllable-weight rules,
//!    keeping the syllable spans.
//!
//! Every public entry point uses the same pronunciation rules.

mod model_data;

type Error = String;

use model_data::{COEF, FEATURES, INTERCEPT, PHONS};
use std::collections::HashMap;
use std::sync::OnceLock;

// ---------------------------------------------------------------------------
// Transliteration tables (transliterate.py)
// ---------------------------------------------------------------------------

type Unit = &'static str;

const VIRAMA: char = '\u{094D}';
const NUKTA: char = '\u{093C}';
const UNK: &str = "🆒";
// Orthographic marker, resolved before classification; `ng` is the consonant ङ.
const ANUSVARA: Unit = "anusvara";

fn consonant(c: char) -> Option<Unit> {
    Some(match c {
        'क' => "k",
        'ख' => "kh",
        'ग' => "g",
        'घ' => "gh",
        'ङ' => "ng",
        'च' => "c",
        'छ' => "ch",
        'ज' => "j",
        'झ' => "jh",
        'ञ' => "?",
        'ट' => "tt",
        'ठ' => "tth",
        'ड' => "dd",
        'ढ' => "ddh",
        'ण' => "n",
        'त' => "t",
        'थ' => "th",
        'द' => "d",
        'ध' => "dh",
        'न' => "n",
        'प' => "p",
        'फ' => "ph",
        'ब' => "b",
        'भ' => "bh",
        'म' => "m",
        'य' => "y",
        'र' => "r",
        'ल' => "l",
        'व' => "v",
        'श' => "sh",
        'ष' => "sh",
        'स' => "s",
        'ह' => "h",
        // Precomposed nukta letters (U+0958..U+095E).
        '\u{0958}' => "q",
        '\u{0959}' => "x",
        '\u{095A}' => "Gh",
        '\u{095B}' => "z",
        '\u{095C}' => "rr",
        '\u{095D}' => "rrh",
        '\u{095E}' => "f",
        _ => return None,
    })
}

fn vowel_sign(c: char) -> Option<Unit> {
    Some(match c {
        'अ' => "a",
        'आ' => "aa",
        'इ' => "i",
        'ई' => "ii",
        'उ' => "u",
        'ऊ' => "uu",
        'ए' => "e",
        'ऐ' | 'ऍ' => "E",
        'ओ' => "o",
        'औ' | 'ऑ' => "O",
        'ँ' => "~",
        'ं' => ANUSVARA,
        _ => return None,
    })
}

fn matra(c: char) -> Option<Unit> {
    Some(match c {
        'ा' => "aa",
        'ि' => "i",
        'ी' => "ii",
        'ु' => "u",
        'ू' => "uu",
        'े' => "e",
        'ै' | 'ॅ' => "E",
        'ो' => "o",
        'ौ' | 'ॉ' => "O",
        _ => return None,
    })
}

fn nukta(unit: Unit) -> Unit {
    match unit {
        "k" => "q",
        "kh" => "x",
        "g" => "Gh",
        "ph" => "f",
        "j" => "z",
        "jh" => "Zh",
        "dd" => "rr",
        "ddh" => "rrh",
        other => other,
    }
}

/// How anusvara assimilates to the following unit. `None` is the Python
/// `KeyError` (anusvara before a vowel or another mark), which failed the
/// whole utterance there and does here too.
fn nasal_assimilation(next: Unit) -> Option<Unit> {
    Some(match next {
        // Anusvara is homorganic before every velar stop (संकट [səŋkəʈ]).
        "k" | "kh" | "g" | "gh" | "ng" | "Gh" => "ng",
        // Preserve the old doubled-anusvara behavior without conflating it with ङ.
        ANUSVARA => "ng",
        "c" | "ch" | "j" | "n" | "tt" | "tth" | "dd" | "ddh" | "t" | "th" | "d" | "dh" | "sh"
        | "s" => "n",
        "p" | "ph" | "b" | "bh" | "m" => "m",
        // `jh` appears twice in the Python table; the later `~` wins.
        "jh" | "y" | "r" | "l" | "v" | "h" | "q" | "x" | "f" | "z" | "rr" | "rrh" => "~",
        _ => return None,
    })
}

/// Devanagari word → Google-scheme units with every inherent schwa present.
fn transliterate(word: &str) -> Result<Vec<Unit>, Error> {
    let mut text = word.replace('ऋ', "रि").replace('ृ', "्रि");
    // ज्ञ is pronounced [ɡj] in Hindi (ज्ञान = gyaan).
    text = text.replace("ज्ञ", "ग्य");
    let mut res: Vec<Unit> = Vec::new();
    for c in text.chars() {
        if c == VIRAMA {
            res.pop();
        } else if c == NUKTA {
            // The nukta modifies the consonant before it; if that consonant
            // still carries its schwa, lift the schwa off and put it back.
            if res.last() == Some(&"a") {
                res.pop();
                if let Some(l) = res.pop() {
                    res.push(nukta(l));
                }
                res.push("a");
            } else if let Some(l) = res.pop() {
                res.push(nukta(l));
            }
        } else if let Some(u) = consonant(c) {
            res.push(u);
            res.push("a");
        } else if let Some(u) = vowel_sign(c) {
            res.push(u);
        } else if let Some(u) = matra(c) {
            res.pop();
            res.push(u);
        }
        // Anything else in the block (danda, digits, avagraha…) is ignored.
    }
    for i in 0..res.len() {
        if res[i] == ANUSVARA {
            res[i] = match res.get(i + 1) {
                None => "~",
                Some(next) => nasal_assimilation(next)
                    .ok_or_else(|| format!("anusvara before {next:?} in {word:?}"))?,
            };
        }
    }
    Ok(res)
}

// ---------------------------------------------------------------------------
// Loanword फ (lexide `_HINDI_NATIVE_PH_PREFIXES`)
// ---------------------------------------------------------------------------

/// Words whose nukta-less फ is a native aspirated stop /pʰ/. Everything else
/// defaults to /f/: a 2026-08-24 listening audit found the Perso-Arabic and
/// English loans that make up most फ tokens (काफी, फिल्म, सिर्फ, फोन) are
/// categorically `[f]`, while careful orthography's nukta is mostly dropped.
const NATIVE_PH_PREFIXES: &[&str] = &[
    "फिर",
    "फल",
    "फूल",
    "फैल",
    "फेंक",
    "फंस",
    "फँस",
    "फूट",
    "फट",
    "फोड़",
    "फाड़",
    "फाडऩ",
    "फिसल",
    "फुसफुस",
    "फुँफ",
    "फफ",
    "फांसी",
    "फाटक",
    "फीका",
    "फीकी",
    "फीत",
    "फेर",
    "फुफेर",
    "दुफेर",
    "फगवाड़",
    "फुलझड़",
    "फूँक",
    "फुस",
    "फूस",
    "फुहार",
    "फव्वार",
    "फलांग",
    "फलद",
];
const NATIVE_PH_SUBSTRINGS: &[&str] = &[
    "सफल",
    "विफल",
    "क्षेत्रफल",
    "स्फीति",
    "स्फोट",
    "हेरफेर",
    "हेराफेर",
    "फटाफट",
    "दोफहर",
];

fn ph_is_native(word: &str) -> bool {
    NATIVE_PH_PREFIXES.iter().any(|p| word.starts_with(p))
        || NATIVE_PH_SUBSTRINGS.iter().any(|s| word.contains(s))
}

// ---------------------------------------------------------------------------
// Schwa classifier
// ---------------------------------------------------------------------------

/// Unit → indices (into `PHONS`) of the features it carries.
fn feature_index() -> &'static HashMap<&'static str, Vec<usize>> {
    static INDEX: OnceLock<HashMap<&'static str, Vec<usize>>> = OnceLock::new();
    INDEX.get_or_init(|| {
        let phon_pos: HashMap<&str, usize> =
            PHONS.iter().enumerate().map(|(i, p)| (*p, i)).collect();
        FEATURES
            .iter()
            .map(|(unit, feats)| {
                (
                    *unit,
                    feats
                        .iter()
                        .filter_map(|f| phon_pos.get(f).copied())
                        .collect(),
                )
            })
            .collect()
    })
}

/// sklearn `LogisticRegression.predict`: retained iff the decision function
/// is positive. Features are, for each of the ten context positions, one
/// indicator per phonological feature of the unit there (all zero past the
/// word's ends).
fn schwa_retained(units: &[Unit], index: usize) -> bool {
    let index_of = feature_index();
    let unk = &index_of[UNK];
    let mut score = INTERCEPT;
    // Slots 0..5 are units i-5..i-1 (in that order), 5..10 are i+1..i+5;
    // out-of-range slots contribute nothing but keep their column.
    let before = (0..5).map(|k| {
        let p = index as isize - 5 + k as isize;
        (p >= 0).then_some(p as usize)
    });
    let after = (index + 1..index + 6).map(|p| (p < units.len()).then_some(p));
    for (slot, pos) in before.chain(after).enumerate() {
        let Some(pos) = pos else { continue };
        let feats = index_of.get(units[pos]).unwrap_or(unk);
        for &f in feats {
            score += COEF[slot * PHONS.len() + f];
        }
    }
    score > 0.0
}

// ---------------------------------------------------------------------------
// Units → IPA
// ---------------------------------------------------------------------------

fn unit_ipa(unit: Unit) -> Option<&'static str> {
    Some(match unit {
        "a" => "ə",
        "aa" => "aː",
        "i" => "ɪ",
        "ii" => "iː",
        "u" => "ʊ",
        "uu" => "uː",
        "e" => "eː",
        "E" => "ɛː",
        "o" => "oː",
        "O" => "ɔː",
        "k" => "k",
        "kh" => "kʰ",
        "g" => "ɡ",
        "gh" => "ɡʱ",
        "ng" => "ŋ",
        "c" => "tʃ",
        "ch" => "tʃʰ",
        "j" => "dʒ",
        "jh" => "dʒʱ",
        "tt" => "ʈ",
        "tth" => "ʈʰ",
        "dd" => "ɖ",
        "ddh" => "ɖʱ",
        "t" => "t̪",
        "th" => "t̪ʰ",
        "d" => "d̪",
        "dh" => "d̪ʱ",
        "n" => "n",
        "p" => "p",
        "ph" => "pʰ",
        "b" => "b",
        "bh" => "bʱ",
        "m" => "m",
        "y" => "j",
        "r" => "ɾ",
        "l" => "l",
        "v" => "ʋ",
        "sh" => "ʃ",
        "s" => "s",
        "h" => "ɦ",
        "z" => "z",
        "f" => "f",
        "rr" => "ɽ",
        "rrh" => "ɽʱ",
        "q" => "q",
        "x" => "x",
        "Gh" => "ɣ",
        "Zh" => "ʒ",
        "?" => "ɲ",
        _ => return None,
    })
}

const NASAL_TILDE: char = '\u{0303}';

pub(super) fn is_vowel_token(tok: &str) -> bool {
    tok.chars().next().is_some_and(|c| "əɪiʊueɛaoɔ".contains(c))
}

fn is_vowel_unit(u: Unit) -> bool {
    matches!(
        u,
        "a" | "aa" | "i" | "ii" | "u" | "uu" | "e" | "E" | "o" | "O"
    )
}

// ---------------------------------------------------------------------------
// Corrections for current labels
// ---------------------------------------------------------------------------

/// Undo schwa deletions that leave a consonant run no Hindi syllable
/// structure can carry. A run of three or more consonants between nuclei must
/// split into a coda of at most one consonant plus a legal onset: a single
/// consonant, consonant + `r`/`y`/`l`/`v`, `s` + stop, or `s` + stop +
/// liquid/glide. Runs that come purely from orthographic conjuncts (no
/// deleted schwa inside them) are never touched.
fn restore_illegal_deletions(units: &[Unit], retained: &mut [bool]) {
    fn is_stop(u: Unit) -> bool {
        matches!(
            u,
            "k" | "kh"
                | "g"
                | "gh"
                | "c"
                | "ch"
                | "j"
                | "jh"
                | "tt"
                | "tth"
                | "dd"
                | "ddh"
                | "t"
                | "th"
                | "d"
                | "dh"
                | "p"
                | "ph"
                | "b"
                | "bh"
                | "q"
        )
    }
    fn legal_onset(o: &[Unit]) -> bool {
        match o {
            [] | [_] => true,
            [_, "r" | "y" | "l" | "v"] => true,
            ["s", s] if is_stop(s) => true,
            ["s", s, "r" | "y" | "l" | "v"] if is_stop(s) => true,
            _ => false,
        }
    }
    fn legal_run(run: &[Unit]) -> bool {
        run.len() < 3 || (0..=1).any(|coda| legal_onset(&run[coda..]))
    }
    /// A consonant run of the post-deletion stream with the deleted schwa
    /// sites inside it as `(schwa index, offset within the run)`.
    type Run = (Vec<Unit>, Vec<(usize, usize)>);
    fn runs(units: &[Unit], retained: &[bool]) -> Vec<Run> {
        let mut out = Vec::new();
        let mut run: Vec<Unit> = Vec::new();
        let mut sites: Vec<(usize, usize)> = Vec::new();
        let mut schwa_i = 0usize;
        for &u in units {
            if u == "a" {
                let kept = retained[schwa_i];
                if !kept {
                    sites.push((schwa_i, run.len()));
                }
                schwa_i += 1;
                if !kept {
                    continue;
                }
            }
            if is_vowel_unit(u) || u == "~" {
                out.push((std::mem::take(&mut run), std::mem::take(&mut sites)));
            } else {
                run.push(u);
            }
        }
        out.push((run, sites));
        out
    }
    loop {
        let offender = runs(units, retained)
            .into_iter()
            .find(|(run, sites)| !legal_run(run) && !sites.is_empty());
        let Some((run, sites)) = offender else { return };
        // Restore the site that splits the run into two legal halves, or the
        // first site if none does.
        let (site, _) = sites
            .iter()
            .copied()
            .find(|&(_, off)| legal_run(&run[..off]) && legal_run(&run[off..]))
            .unwrap_or(sites[0]);
        retained[site] = true;
    }
}

/// `/ə/` next to `/ɦ/` surfaces as `[ɛ]` in Standard Hindi when the `ɦ`
/// closes the syllable or sits between two schwas: शहर `[ʃɛɦɛr]`, कहना
/// `[kɛɦnaː]`, बहन `[bɛɦɛn]`, जगह `[dʒəɡɛɦ]`. It stays `[ə]` before an `ɦ` that
/// is followed by a full vowel: पहाड़ `[pəɦaːɽ]`, कहानी `[kəɦaːniː]`. Written as
/// `ɛː`, the chain's only open-mid front vowel.
fn raise_schwa_beside_h(tokens: &mut [String]) {
    let is_h = |t: &str| t == "ɦ";
    let is_schwa = |t: &str| t == "ə" || t == "ə̃";
    let n = tokens.len();
    for i in 0..n {
        if !is_schwa(&tokens[i]) {
            continue;
        }
        let before_closing_h = i + 1 < n
            && is_h(&tokens[i + 1])
            && (i + 2 >= n || !is_vowel_token(&tokens[i + 2]) || is_schwa(&tokens[i + 2]));
        let after_h_between_schwas =
            i >= 2 && is_h(&tokens[i - 1]) && tokens[i - 2].starts_with("ɛː");
        if before_closing_h || after_h_between_schwas {
            let nasal = tokens[i].contains(NASAL_TILDE);
            tokens[i] = if nasal {
                "ɛː̃".to_string()
            } else {
                "ɛː".to_string()
            };
        }
    }
}

/// Word-final short /ɪ/ and /ʊ/ have no short/long contrast in Hindi and
/// surface tense, as `[i]`/`[u]` (पति `[pət̪i]`, वस्तु `[ʋəst̪u]`). Both reference
/// lists transcribe them long; the chain wrote the orthographic short vowel.
fn neutralize_final_high_vowels(tokens: &mut [String]) {
    if let Some(last) = tokens.last_mut() {
        match last.as_str() {
            "ɪ" => *last = "iː".to_string(),
            "ʊ" => *last = "uː".to_string(),
            "ɪ̃" => *last = "iː̃".to_string(),
            "ʊ̃" => *last = "uː̃".to_string(),
            _ => {}
        }
    }
}

/// The two pronouns whose spelling and sound have parted ways entirely.
fn special_word(word: &str) -> Option<Vec<&'static str>> {
    match word {
        "यह" => Some(vec!["j", "eː"]),
        "वह" => Some(vec!["ʋ", "oː"]),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Stress (Roy 2017 surface rules, lexide `_hindi_surface_stress`)
// ---------------------------------------------------------------------------

const VOWELS: &[&str] = &["ə", "ɪ", "iː", "ʊ", "uː", "eː", "ɛː", "oː", "ɔː", "aː"];

fn oral(tok: &str) -> String {
    tok.replace(NASAL_TILDE, "")
}

fn assign_stress(phones: &[String]) -> Vec<bool> {
    let nuclei: Vec<usize> = phones
        .iter()
        .enumerate()
        .filter(|(_, p)| VOWELS.contains(&oral(p).as_str()))
        .map(|(i, _)| i)
        .collect();
    let mut stress = vec![false; phones.len()];
    if nuclei.is_empty() {
        return stress;
    }
    let mut starts = vec![0usize];
    for w in nuclei.windows(2) {
        let (left, right) = (w[0], w[1]);
        let cluster = &phones[left + 1..right];
        let onset_len = if cluster.len() <= 1 {
            cluster.len()
        } else if cluster.len() == 2 && matches!(cluster[1].as_str(), "j" | "ɾ" | "l" | "ʋ") {
            2
        } else {
            cluster.len() - 1
        };
        starts.push(right - onset_len);
    }
    let mut ends = starts[1..].to_vec();
    ends.push(phones.len());
    for (index, (&end, &nucleus)) in ends.iter().zip(&nuclei).enumerate() {
        let coda = end.saturating_sub(nucleus + 1);
        let long = oral(&phones[nucleus]).contains('ː');
        let weight = (if long { 2 } else { 1 }) + coda;
        let last = index == nuclei.len() - 1;
        let stressed = weight >= 3
            || (weight == 2 && !last)
            || (weight == 1 && nuclei.len() == 2 && index == 0);
        if stressed {
            stress[nucleus] = true;
        }
    }
    stress
}

// ---------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------

pub fn word(word: &str) -> Result<Vec<(String, bool)>, Error> {
    if let Some(tokens) = special_word(word) {
        let phonemes: Vec<String> = tokens.iter().map(|t| t.to_string()).collect();
        let stress = assign_stress(&phonemes);
        return Ok(phonemes.into_iter().zip(stress).collect());
    }
    let mut units = transliterate(word)?;
    if units.contains(&"ph") && !ph_is_native(word) {
        for u in &mut units {
            if *u == "ph" {
                *u = "f";
            }
        }
    }
    let mut retained: Vec<bool> = units
        .iter()
        .enumerate()
        .filter(|(_, u)| **u == "a")
        .map(|(i, _)| schwa_retained(&units, i))
        .collect();
    restore_illegal_deletions(&units, &mut retained);
    let mut phonemes: Vec<String> = Vec::with_capacity(units.len());
    let mut schwa_i = 0;
    for &u in &units {
        if u == "a" {
            let keep = retained[schwa_i];
            schwa_i += 1;
            if !keep {
                continue;
            }
        }
        if u == "~" {
            // Nasalization attaches to a preceding vowel; a stray mark after
            // a consonant (or a doubled one) carries no contrast and is
            // dropped.
            if let Some(last) = phonemes.last_mut()
                && is_vowel_token(last)
                && !last.contains(NASAL_TILDE)
            {
                last.push(NASAL_TILDE);
            }
        } else if let Some(ipa) = unit_ipa(u) {
            phonemes.push(ipa.to_string());
        }
    }
    raise_schwa_beside_h(&mut phonemes);
    neutralize_final_high_vowels(&mut phonemes);
    let stress = assign_stress(&phonemes);
    Ok(phonemes.into_iter().zip(stress).collect())
}
