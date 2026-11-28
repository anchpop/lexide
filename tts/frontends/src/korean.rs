//! Isolated irregular forms from g2pk2, followed by connected-speech rules
//! on Hangul onset, vowel and coda indices. Unknown words use the same rules.
use crate::{Gram, gram};
use std::{collections::HashMap, sync::OnceLock};
/// Onset consonant (choseong index) → phone; ㄹ is decided by context.
const ONSETS: [&str; 19] = [
    "k", "k͈", "n", "t", "t͈", "ɾ", "m", "p", "p͈", "s", "s͈", "", "tɕ", "tɕ͈", "tɕʰ", "kʰ", "tʰ", "pʰ",
    "h",
];
/// Vowel (jungseong index) → phones.
const VOWELS: [&[&str]; 21] = [
    &["a"],      // ㅏ
    &["e"],      // ㅐ
    &["j", "a"], // ㅑ
    &["j", "e"], // ㅒ
    &["ʌ"],      // ㅓ
    &["e"],      // ㅔ
    &["j", "ʌ"], // ㅕ
    &["j", "e"], // ㅖ
    &["o"],      // ㅗ
    &["w", "a"], // ㅘ
    &["w", "e"], // ㅙ
    &["w", "e"], // ㅚ
    &["j", "o"], // ㅛ
    &["u"],      // ㅜ
    &["w", "ʌ"], // ㅝ
    &["w", "e"], // ㅞ
    &["w", "i"], // ㅟ
    &["j", "u"], // ㅠ
    &["ɯ"],      // ㅡ
    &["ɯ", "i"], // ㅢ
    &["i"],      // ㅣ
];

// The retained and released consonants of each jongseong before a vowel.
const LIAISON: [(usize, usize); 28] = [
    (0, 11),
    (0, 0),
    (0, 1),
    (1, 9),
    (0, 2),
    (4, 12),
    (4, 18),
    (0, 3),
    (0, 5),
    (8, 0),
    (8, 6),
    (8, 7),
    (8, 9),
    (8, 16),
    (8, 17),
    (8, 18),
    (0, 6),
    (0, 7),
    (17, 9),
    (0, 9),
    (0, 10),
    (21, 11),
    (0, 12),
    (0, 14),
    (0, 15),
    (0, 16),
    (0, 17),
    (0, 18),
];

fn neutral(c: usize) -> usize {
    match c {
        1 | 2 | 3 | 9 | 24 => 1,
        4..=6 => 4,
        7 | 19 | 20 | 22 | 23 | 25 | 27 => 7,
        8 | 11..=13 | 15 => 8,
        10 | 16 => 16,
        14 | 17 | 18 | 26 => 17,
        _ => c,
    }
}
#[derive(Clone)]
struct Syllable {
    onset: usize,
    vowel: usize,
    coda: usize,
    word: usize,
}

fn connect(a: &mut Syllable, b: &mut Syllable) {
    if a.coda == 0 {
        return;
    }
    if b.onset == 11 && a.coda != 21 {
        let (coda, onset) = LIAISON[a.coda];
        b.onset = match (onset, b.vowel) {
            (18, _) => 11,
            (3, 20) => 12,
            (16, 20) => 14,
            _ => onset,
        };
        a.coda = coda;
        return;
    }
    if matches!(a.coda, 6 | 15 | 27) && matches!(b.onset, 0 | 3 | 12) {
        b.onset = match b.onset {
            0 => 15,
            3 => 16,
            _ => 14,
        };
        a.coda = LIAISON[a.coda].0;
        return;
    }
    a.coda = neutral(a.coda);
    if matches!(a.coda, 1 | 7 | 17) {
        match b.onset {
            2 | 6 | 5 => {
                if b.onset == 5 {
                    b.onset = 2;
                }
                a.coda = match a.coda {
                    1 => 21,
                    7 => 4,
                    _ => 16,
                };
            }
            18 => {
                b.onset = match a.coda {
                    1 => 15,
                    7 => 16,
                    _ => 17,
                };
                a.coda = 0;
            }
            0 | 3 | 7 | 9 | 12 => b.onset += 1,
            _ => (),
        }
    } else if a.coda == 8 && b.onset == 2 {
        b.onset = 5;
    } else if a.coda == 4 && b.onset == 5 {
        if a.word == b.word {
            a.coda = 8
        } else {
            b.onset = 2
        }
    } else if matches!(a.coda, 16 | 21) && b.onset == 5 {
        b.onset = 2;
    }
}

pub fn words(text: &str) -> Vec<Gram> {
    static DICT: OnceLock<HashMap<&str, &str>> = OnceLock::new();
    let dict = DICT.get_or_init(|| {
        include_str!("kor.tsv")
            .lines()
            .filter_map(|l| l.split_once('\t'))
            .collect()
    });
    let written: Vec<_> = text
        .split(|c| !('가'..='힣').contains(&c))
        .filter(|w| !w.is_empty())
        .collect();
    let mut syllables = Vec::new();
    for (word, &surface) in written.iter().enumerate() {
        for ch in dict
            .get(surface)
            .copied()
            .unwrap_or(surface)
            .chars()
            .filter(|c| ('가'..='힣').contains(c))
        {
            let code = ch as usize - '가' as usize;
            syllables.push(Syllable {
                onset: code / 588,
                vowel: (code % 588) / 28,
                coda: code % 28,
                word,
            });
        }
    }
    for i in 1..syllables.len() {
        let (before, after) = syllables.split_at_mut(i);
        connect(&mut before[i - 1], &mut after[0]);
    }
    let mut output = vec![Vec::<String>::new(); written.len()];
    let mut lateral = false;
    for s in syllables {
        let onset = if s.onset == 5 && lateral {
            "l"
        } else {
            ONSETS[s.onset]
        };
        let coda = match neutral(s.coda) {
            1 => "k",
            4 => "n",
            7 => "t",
            8 => "l",
            16 => "m",
            17 => "p",
            21 => "ŋ",
            _ => "",
        };
        let out = &mut output[s.word];
        for phone in std::iter::once(onset)
            .chain(VOWELS[s.vowel].iter().copied())
            .chain([coda])
            .filter(|p| !p.is_empty())
        {
            if matches!(phone, "l" | "n" | "m") && out.last().is_some_and(|p| p == phone) {
                out.last_mut().unwrap().push('ː');
            } else {
                out.push(phone.to_owned());
            }
        }
        lateral = coda == "l";
    }
    written
        .iter()
        .zip(output)
        .map(|(w, p)| gram(w, p.join(" "), "X"))
        .collect()
}
