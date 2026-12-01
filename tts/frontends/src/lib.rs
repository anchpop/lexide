//! Standalone language front ends. The native pair builder and the lazy browser modules
//! both call `grams`; no text analysis runs on the server.
use lexide_tts::Gram;
use std::{collections::HashSet, sync::OnceLock};
use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

#[cfg(feature = "hin")]
mod hindi;
#[cfg(feature = "jpn")]
mod japanese;
#[cfg(feature = "kor")]
mod korean;
#[cfg(feature = "zho-hans")]
mod mandarin;
#[cfg(any(feature = "jpn", feature = "tha"))]
mod segment;
#[cfg(feature = "tha")]
mod thai;

fn gram(written: &str, phones: String, tag: &str) -> Gram {
    Gram {
        words: vec![written.into()],
        pos: vec![tag.into()],
        count: 0.,
        phonemes: phones,
    }
}

fn inventory(language: &str) -> &'static HashSet<String> {
    macro_rules! phones {
        ($language:literal) => {{
            static PHONES: OnceLock<HashSet<String>> = OnceLock::new();
            PHONES.get_or_init(|| {
                serde_json::from_str::<serde_json::Value>(include_str!(concat!(
                    "../../pizza/inventories/",
                    $language,
                    ".json"
                )))
                .unwrap()["phones"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|p| p.as_str().unwrap().into())
                    .collect()
            })
        }};
    }
    match language {
        #[cfg(feature = "hin")]
        "hin" => phones!("hin"),
        #[cfg(feature = "zho-hans")]
        "zho-hans" => phones!("zho-hans"),
        #[cfg(feature = "jpn")]
        "jpn" => phones!("jpn"),
        #[cfg(feature = "kor")]
        "kor" => phones!("kor"),
        #[cfg(feature = "tha")]
        "tha" => phones!("tha"),
        _ => unreachable!(),
    }
}

fn fit(token: &str, phones: &HashSet<String>) -> Option<String> {
    if token == "%" {
        return Some(token.into());
    }
    let p = token
        .trim_start_matches(['ˈ', 'ˌ'])
        .trim_end_matches(|c: char| c.is_ascii_digit() || c == 'ꜜ');
    if phones.contains(p) {
        return Some(token.into());
    }
    let short = p.trim_end_matches(['ː', 'ʰ', 'ʱ', 'ʲ', '̃']);
    let bare = p
        .nfd()
        .filter(|c| !is_combining_mark(*c))
        .collect::<String>();
    [short, bare.as_str()]
        .into_iter()
        .find(|s| !s.is_empty() && phones.contains(*s))
        .map(|s| token.replacen(p, s, 1))
}

#[cfg(feature = "hin")]
fn hindi_words(text: &str) -> Vec<Gram> {
    let phones = inventory("hin");
    text.split_whitespace()
        .filter_map(|word| {
            let mut out: Vec<String> = Vec::new();
            for (p, stress) in hindi::word(word).ok()? {
                if out.last() == Some(&p)
                    && phones.contains(&format!("{p}ː"))
                    && !hindi::is_vowel_token(&p)
                {
                    out.last_mut()?.push('ː');
                } else {
                    out.push(if stress { format!("ˈ{p}") } else { p });
                }
            }
            Some(gram(word, out.join(" "), "X"))
        })
        .collect()
}

#[cfg(feature = "zho-hans")]
fn mandarin_words(text: &str) -> Vec<Gram> {
    static WORDS: OnceLock<HashSet<&str>> = OnceLock::new();
    let dict = WORDS.get_or_init(|| include_str!("mandarin/data/words.txt").lines().collect());
    let bounds: Vec<_> = text
        .char_indices()
        .map(|(i, _)| i)
        .chain([text.len()])
        .collect();
    let mut spans = Vec::new();
    let mut owners = Vec::new();
    let mut i = 0;
    while i + 1 < bounds.len() {
        let end = (i + 2..=(i + 12).min(bounds.len() - 1))
            .rev()
            .find(|&end| dict.contains(&text[bounds[i]..bounds[end]]))
            .unwrap_or(i + 1);
        owners.resize(end, Some(spans.len()));
        spans.push(i..end);
        i = end;
    }
    let phones = mandarin::phonemize(text, &owners);
    spans
        .into_iter()
        .map(|span| {
            gram(
                &text[bounds[span.start]..bounds[span.end]],
                phones[span].join(" "),
                "X",
            )
        })
        .collect()
}

fn expand(text: &str, digits: &str, letters: &str) -> String {
    let digits: Vec<_> = digits.split_whitespace().collect();
    let letters: Vec<_> = letters.split_whitespace().collect();
    let mut out = String::new();
    for ch in text.chars() {
        let digit = match ch {
            '๐'..='๙' => Some(ch as usize - '๐' as usize),
            '०'..='९' => Some(ch as usize - '०' as usize),
            '０'..='９' => Some(ch as usize - '０' as usize),
            _ => ch.to_digit(10).map(|n| n as usize),
        };
        let name = digit.map(|i| digits[i]).or_else(|| {
            ch.is_ascii_alphabetic()
                .then(|| letters[ch.to_ascii_lowercase() as usize - 'a' as usize])
        });
        if let Some(name) = name {
            out.push(' ');
            out.push_str(name);
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    out
}

pub fn grams(language: &str, text: &str) -> Result<Vec<Gram>, String> {
    let (normalized, analyze): (String, fn(&str) -> Vec<Gram>) = match language {
        #[cfg(feature = "hin")]
        "hin" => (
            expand(
                text,
                "शून्य एक दो तीन चार पाँच छह सात आठ नौ",
                "ए बी सी डी ई एफ जी एच आई जे के एल एम एन ओ पी क्यू आर एस टी यू वी डब्ल्यू एक्स वाई ज़ेड",
            ),
            hindi_words,
        ),
        #[cfg(feature = "zho-hans")]
        "zho-hans" => (
            expand(
                text,
                "零 一 二 三 四 五 六 七 八 九",
                "诶 比 西 迪 伊 艾弗 吉 艾尺 艾 杰 开 艾勒 艾姆 恩 欧 皮 丘 阿尔 艾斯 提 优 维 达不溜 艾克斯 歪 贼德",
            ),
            mandarin_words,
        ),
        #[cfg(feature = "jpn")]
        "jpn" => (
            expand(
                text,
                "ゼロ イチ ニ サン ヨン ゴ ロク ナナ ハチ キュウ",
                "エー ビー シー ディー イー エフ ジー エイチ アイ ジェー ケー エル エム エヌ オー ピー キュー アール エス ティー ユー ブイ ダブリュー エックス ワイ ゼット",
            ),
            japanese::words,
        ),
        #[cfg(feature = "kor")]
        "kor" => (
            expand(
                text,
                "영 일 이 삼 사 오 육 칠 팔 구",
                "에이 비 씨 디 이 에프 지 에이치 아이 제이 케이 엘 엠 엔 오 피 큐 알 에스 티 유 브이 더블유 엑스 와이 제트",
            ),
            korean::words,
        ),
        #[cfg(feature = "tha")]
        "tha" => (
            expand(
                text,
                "ศูนย์ หนึ่ง สอง สาม สี่ ห้า หก เจ็ด แปด เก้า",
                "เอ บี ซี ดี อี เอฟ จี เอช ไอ เจ เค แอล เอ็ม เอ็น โอ พี คิว อาร์ เอส ที ยู วี ดับเบิลยู เอ็กซ์ วาย แซด",
            ),
            thai::words,
        ),
        _ => return Err(format!("Unsupported front end: {language}")),
    };
    let mut out = Vec::new();
    let mut start = 0;
    for (i, ch) in normalized.char_indices() {
        if ".,?!;:—–…()[]。，、？！；：「」『』（）।॥‘’“”«»\"'".contains(ch)
        {
            out.extend(analyze(&normalized[start..i]));
            out.push(gram(&ch.to_string(), String::new(), "PUNCT"));
            start = i + ch.len_utf8();
        }
    }
    out.extend(analyze(&normalized[start..]));
    let inventory = inventory(language);
    out.retain_mut(|g| {
        if g.pos[0] == "PUNCT" {
            return true;
        }
        g.phonemes = g
            .phonemes
            .split_whitespace()
            .filter_map(|p| fit(p, inventory))
            .collect::<Vec<_>>()
            .join(" ");
        !g.phonemes.is_empty()
    });
    Ok(out)
}

/// Speak raw text through the front end specified in the voice bundle.
pub fn speak_text(
    voice: &lexide_tts::Voice,
    text: &str,
    options: &lexide_tts::Options,
) -> Result<lexide_tts::Audio, String> {
    let lang = voice
        .text_frontend()
        .ok_or("this voice requires a different front end")?;
    voice.speak(&grams(lang, text)?, options)
}

#[cfg(feature = "web")]
#[wasm_bindgen::prelude::wasm_bindgen]
pub fn phonemize(language: &str, text: &str) -> Result<String, String> {
    serde_json::to_string(&grams(language, text)?).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[cfg(all(feature = "hin", feature = "zho-hans"))]
    fn devanagari_stress_and_mandarin_sandhi() {
        assert_eq!(grams("hin", "हाल").unwrap()[0].phonemes, "ɦ ˈaː l");
        let clause = grams("zho-hans", "没问题").unwrap();
        assert_eq!(
            clause
                .iter()
                .map(|g| g.phonemes.as_str())
                .collect::<Vec<_>>(),
            ["m eɪ2", "w ə4 n tʰ i2"]
        );
        let hello = grams("zho-hans", "你好").unwrap();
        assert!(hello.iter().any(|g| g.phonemes.contains("i2")));
    }
    #[cfg(feature = "jpn")]
    #[test]
    fn japanese_attached_particles_share_the_accent_phrase() {
        let phrase = grams("jpn", "彼女は").unwrap();
        assert_eq!(phrase.len(), 1);
        assert_eq!(phrase[0].phonemes, "% k aꜜ n o dʑ o w a");
    }

    #[test]
    fn pitch_devoicing_palatalization_and_tone_match_training_notation() {
        let cases: &[(&str, &str, &str)] = &[
            #[cfg(feature = "jpn")]
            ("jpn", "トラクター", "% t o ɾ aꜜ k ɯ̥ᵝ t a a"),
            #[cfg(feature = "kor")]
            ("kor", "같이", "k a tɕʰ i"),
            #[cfg(feature = "tha")]
            ("tha", "เข้าใจ", "kʰ a3 w tɕ ˈa1 j"),
        ];
        for &(lang, text, expected) in cases {
            assert_eq!(grams(lang, text).unwrap()[0].phonemes, expected);
        }
    }

    #[test]
    fn mixed_script_input_keeps_neighbors_and_punctuation() {
        let cases: &[(&str, &str)] = &[
            #[cfg(feature = "hin")]
            ("hin", "हाँ"),
            #[cfg(feature = "zho-hans")]
            ("zho-hans", "你"),
            #[cfg(feature = "jpn")]
            ("jpn", "猫"),
            #[cfg(feature = "kor")]
            ("kor", "오늘"),
            #[cfg(feature = "tha")]
            ("tha", "ภาษา"),
        ];
        for &(lang, word) in cases {
            let g = grams(lang, &format!("{word}! A2 🙂 {word}")).unwrap();
            assert_eq!(g.first().unwrap().words, [word], "{lang}");
            assert!(
                g.last().unwrap().words.last().unwrap().ends_with(word),
                "{lang}"
            );
            assert!(g.iter().any(|v| v.words == ["!"]));
            for text in ["A", "2"] {
                assert!(
                    grams(lang, text)
                        .unwrap()
                        .iter()
                        .any(|v| !v.phonemes.is_empty()),
                    "{lang} {text}"
                );
            }
            let count = |grams: &[Gram]| {
                grams
                    .iter()
                    .map(|v| v.phonemes.split_whitespace().count())
                    .sum::<usize>()
            };
            assert!(
                count(&g) > count(&grams(lang, &format!("{word}! 🙂 {word}")).unwrap()),
                "{lang}"
            );
        }
    }
}
