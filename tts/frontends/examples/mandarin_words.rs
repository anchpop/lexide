//! Builds src/mandarin/data/words.txt from Yap's sentences (JSONL with text and grams on
//! stdin): every written word, with Yap's reading where g2pM gets the word wrong more often
//! than that one reading would.
use pizza_frontend::{
    PUNCTUATION,
    mandarin::{Dictionary, analyze, readings},
};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    hash::{DefaultHasher, Hash, Hasher},
    io::{self, BufRead},
};

type Words = Vec<(String, String)>;

fn yap(row: &serde_json::Value) -> Option<Words> {
    let mut out = Vec::new();
    for gram in row["grams"].as_array()? {
        let phones = gram["phonemes"].as_str()?;
        let words = gram["words"].as_array()?;
        if phones.is_empty() {
            continue;
        }
        let phones: Vec<_> = phones.split(" # ").collect();
        if phones.len() != words.len() {
            return None;
        }
        for (word, phones) in words.iter().zip(phones) {
            out.push((word.as_str()?.into(), phones.into()));
        }
    }
    Some(out)
}

fn ours(text: &str, dict: &Dictionary) -> Words {
    text.split(|c| PUNCTUATION.contains(c))
        .flat_map(|chunk| analyze(chunk, dict))
        .filter(|(_, phones)| !phones.is_empty())
        .collect()
}

fn same_words(a: &Words, b: &Words) -> bool {
    a.iter().map(|w| &w.0).eq(b.iter().map(|w| &w.0))
}

/// How often the words are right, over the sentences cut the same way.
fn score(rows: &[(String, Words)], dict: &Dictionary) -> f64 {
    let (mut right, mut all) = (0, 0);
    for (text, words) in rows {
        let said = ours(text, dict);
        if same_words(words, &said) {
            all += words.len();
            right += words.iter().zip(&said).filter(|(a, b)| a == b).count();
        }
    }
    right as f64 / all as f64
}

fn split_tone(pinyin: &str) -> (&str, char) {
    let tone = pinyin.chars().last().unwrap();
    (&pinyin[..pinyin.len() - 1], tone)
}

/// Pinyin that makes the word say `phones`. The target has been through third-tone sandhi, so a
/// character's own third tone is tried before the second tone that is heard.
fn spell(word: &str, phones: &str) -> Option<Vec<String>> {
    let say = |pinyin: &[String]| {
        let dict = Dictionary::from([(word.to_owned(), pinyin.to_vec())]);
        analyze(word, &dict).remove(0).1
    };
    let toneless = |s: &str| s.replace(|c: char| c.is_ascii_digit(), "");
    let chars: Vec<char> = word.chars().collect();
    let mut rest = phones;
    let mut raised = Vec::new();
    let mut heard = Vec::new();
    for &c in &chars {
        let mut found = None;
        for reading in readings(c) {
            let (syllable, _) = split_tone(reading);
            let one = Dictionary::from([(c.to_string(), vec![format!("{syllable}1")])]);
            let plain = toneless(&analyze(&c.to_string(), &one).remove(0).1);
            let n = plain.split(' ').count();
            let head: Vec<_> = rest.splitn(n + 1, ' ').collect();
            if head.len() >= n && toneless(&head[..n].join(" ")) == plain {
                let tone = head[..n]
                    .iter()
                    .find_map(|p| p.chars().last().filter(char::is_ascii_digit))?;
                found = Some((syllable, tone, head.get(n).copied().unwrap_or("")));
                break;
            }
        }
        let (syllable, tone, left) = found?;
        rest = left;
        heard.push(format!("{syllable}{tone}"));
        let own = format!("{syllable}3");
        let sandhi = match c {
            '一' => Some("yi1".to_owned()),
            '不' => Some("bu4".to_owned()),
            _ => (tone == '2' && readings(c).contains(&own.as_str())).then_some(own),
        };
        raised.push(sandhi.unwrap_or(format!("{syllable}{tone}")));
    }
    [raised, heard].into_iter().find(|p| say(p) == phones)
}

fn main() {
    let (mut train, mut held) = (Vec::new(), Vec::new());
    let mut dict = Dictionary::new();
    for line in io::stdin().lock().lines() {
        let row: serde_json::Value = serde_json::from_str(&line.unwrap()).unwrap();
        let text = row["text"].as_str().unwrap().to_owned();
        for word in row["grams"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|g| g["words"].as_array().unwrap())
        {
            let word = word.as_str().unwrap();
            if (2..=12).contains(&word.chars().count())
                && word.chars().all(|c| ('\u{3400}'..='\u{9fff}').contains(&c))
            {
                dict.entry(word.into()).or_default();
            }
        }
        let Some(words) = yap(&row) else { continue };
        let mut hash = DefaultHasher::new();
        text.hash(&mut hash);
        if hash.finish().is_multiple_of(20) {
            held.push((text, words));
        } else {
            train.push((text, words));
        }
    }
    let before = score(&held, &dict);
    // Word -> Yap's reading -> count, and how often g2pM is right.
    let mut counts = HashMap::<&str, (BTreeMap<&str, usize>, usize)>::new();
    for (text, words) in &train {
        let said = ours(text, &dict);
        if !same_words(words, &said) {
            continue;
        }
        for ((word, phones), (_, ours)) in words.iter().zip(&said) {
            let (readings, right) = counts.entry(word).or_default();
            *readings.entry(phones).or_default() += 1;
            *right += usize::from(phones == ours);
        }
    }
    let mut unspelled = 0;
    for (word, (readings, right)) in counts {
        let (phones, count) = readings.into_iter().max_by_key(|(_, n)| *n).unwrap();
        if count >= right + 2 {
            match spell(word, phones) {
                Some(pinyin) => {
                    dict.insert(word.into(), pinyin);
                }
                None => unspelled += 1,
            }
        }
    }
    let learned = dict.values().filter(|r| !r.is_empty()).count();
    eprintln!(
        "{learned} of {} words read by the table ({unspelled} have no spelling); held-out words right {before:.4} -> {:.4}",
        dict.len(),
        score(&held, &dict)
    );
    for (word, pinyin) in dict.into_iter().collect::<BTreeSet<_>>() {
        println!("{}", [vec![word], pinyin].concat().join("\t"));
    }
}
