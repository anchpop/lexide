//! Optional learned, per-spelling linear heads. The browser and training
//! data generator share both the decision and the eSpeak word alignment.
use super::{Input, PizzaVoice, bert, tokenize::Frontend};
use crate::Gram;
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Deserialize)]
struct Head {
    phones: Vec<String>,
    weight: Vec<Vec<f32>>,
    bias: Vec<f32>,
    threshold: f32,
}
#[derive(Deserialize)]
pub(super) struct Heads {
    language: String,
    heads: HashMap<String, Head>,
}
impl Heads {
    pub(super) fn load(
        value: serde_json::Value,
        language: &str,
        frontend: &Frontend,
        width: usize,
    ) -> Result<Self, String> {
        let heads: Self = serde_json::from_value(value).map_err(|e| e.to_string())?;
        if heads.language != language {
            return Err("heteronym language mismatch".into());
        }
        for (word, h) in &heads.heads {
            let n = h.phones.len();
            if word.is_empty()
                || n < 2
                || h.weight.len() != n
                || h.bias.len() != n
                || !(0.0..=1.).contains(&h.threshold)
                || h.weight
                    .iter()
                    .any(|v| v.len() != width || v.iter().any(|x| !x.is_finite()))
                || h.bias.iter().any(|x| !x.is_finite())
            {
                return Err(format!("invalid heteronym head for {word}"));
            }
            for phones in &h.phones {
                let input = frontend.prepare(&[Gram {
                    words: vec![word.clone()],
                    pos: vec!["X".into()],
                    count: 0.,
                    phonemes: phones.clone(),
                }])?;
                if input.words.len() != 1 || input.words[0] != *word || input.seq.len() > 512 {
                    return Err(format!("invalid heteronym pronunciation for {word}"));
                }
            }
        }
        Ok(heads)
    }
    fn correct(&self, grams: &mut [Gram], input: &Input, features: &[f32]) -> bool {
        let mut offset = 0;
        let mut changed = false;
        for gram in grams {
            if gram.phonemes.trim().is_empty() {
                continue;
            }
            let mut groups: Vec<_> = gram.phonemes.split(" # ").collect();
            let start = offset;
            offset += groups.len();
            // Skip expansions, contractions and unmatched stretches. Never
            // infer a spelling from adjacent words or realign by guessing.
            if groups.len() != gram.words.len() {
                continue;
            }
            let mut replace = false;
            for (i, group) in groups.iter_mut().enumerate() {
                let idx = start + i;
                let Some(word) = input.words.get(idx) else {
                    continue;
                };
                let Some(head) = self.heads.get(word) else {
                    continue;
                };
                let width = head.weight[0].len();
                if gram.words[i].to_lowercase() == *word
                    && let Some(phones) = head.predict(&features[idx * width..][..width])
                    && *group != phones
                {
                    *group = phones;
                    replace = true;
                }
            }
            if replace {
                gram.phonemes = groups.join(" # ");
                changed = true;
            }
        }
        changed
    }
}
impl Head {
    fn predict(&self, features: &[f32]) -> Option<&str> {
        let logits: Vec<f32> = self
            .weight
            .iter()
            .zip(&self.bias)
            .map(|(w, b)| w.iter().zip(features).map(|(a, x)| a * x).sum::<f32>() + b)
            .collect();
        let mut best = 0;
        for i in 1..logits.len() {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        let confidence = 1. / logits.iter().map(|x| (x - logits[best]).exp()).sum::<f32>();
        (confidence >= self.threshold).then_some(self.phones[best].as_str())
    }
}
impl PizzaVoice {
    /// Use exported heads without repacking the voice during offline training.
    pub fn set_heteronyms(&mut self, value: serde_json::Value) -> Result<(), String> {
        self.heads = Some(Heads::load(
            value,
            self.weights.manifest["frontend"]["language"]
                .as_str()
                .unwrap(),
            &self.frontend,
            self.weights.bert_width(),
        )?);
        Ok(())
    }
    fn prepare_site(&self, grams: &mut [Gram], compute: bool) -> Result<(Input, Vec<f32>), String> {
        let mut input = self.frontend.prepare(grams)?;
        let features = if compute || self.heads.is_some() {
            bert::features(&self.weights, &input)
        } else {
            vec![]
        };
        if let Some(heads) = &self.heads
            && heads.correct(grams, &input, &features)
        {
            let corrected = self.frontend.prepare(grams)?;
            if input.words != corrected.words
                || input.piece_ids != corrected.piece_ids
                || input.piece_owners != corrected.piece_owners
            {
                return Err("heteronym changed BERT alignment".into());
            }
            input = corrected;
        }
        Ok((input, features))
    }
    /// Same public text path as the browser, including optional learned heads.
    /// Explicit `speak` grams instead retain their caller-provided readings.
    pub fn speak_text(
        &self,
        text: &str,
        ipa: &[String],
        options: &super::PizzaOptions,
    ) -> Result<crate::Audio, String> {
        let espeak = self.espeak.as_ref();
        self.speak_front_end(
            espeak
                .ok_or("this voice does not read espeak's phones")?
                .grams(text, ipa)?,
            options,
        )
    }
    /// Speaks what a text front end made of typed text, with the readings the learned heads choose.
    pub fn speak_front_end(
        &self,
        mut grams: Vec<Gram>,
        options: &super::PizzaOptions,
    ) -> Result<crate::Audio, String> {
        let (input, features) = self.prepare_site(&mut grams, true)?;
        self.synthesize(input, &features, options)
    }
    /// Offline training bridge. Output rows follow phone groups, not punctuation.
    pub fn analyze_frontend(
        &self,
        grams: Vec<Gram>,
        site: bool,
        include_features: bool,
    ) -> Result<serde_json::Value, String> {
        let mut corrected = grams.clone();
        let (input, features) = if site {
            self.prepare_site(&mut corrected, include_features)?
        } else {
            let input = self.frontend.prepare(&grams)?;
            let features = if include_features {
                bert::features(&self.weights, &input)
            } else {
                vec![]
            };
            (input, features)
        };
        let rows = if include_features {
            features
                .chunks_exact(self.weights.bert_width())
                .collect::<Vec<_>>()
        } else {
            vec![]
        };
        Ok(
            serde_json::json!({"language":self.weights.manifest["frontend"]["language"],"grams":grams,"corrected":corrected,"words":input.words,"features":rows}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn context_confidence_and_unmatched_groups() {
        let mut weight = vec![vec![0.; 128]; 2];
        weight[1][0] = 1.;
        let head = Head {
            phones: vec!["a".into(), "b c".into()],
            weight,
            bias: vec![0.; 2],
            threshold: 0.8,
        };
        let heads = Heads {
            language: "eng".into(),
            heads: HashMap::from([("word".into(), head)]),
        };
        let input = Input {
            seq: vec![],
            words: vec![
                "".into(),
                "".into(),
                "word".into(),
                "word".into(),
                "word".into(),
            ],
            piece_ids: vec![],
            piece_owners: vec![],
        };
        let mut features = vec![0.; 128 * 5];
        features[128 * 2] = 8.;
        features[128 * 4] = -8.;
        let mut grams = vec![
            Gram {
                words: vec!["word".into()],
                pos: vec![],
                count: 0.,
                phonemes: "x # y".into(),
            },
            Gram {
                words: vec!["Word".into(), "word".into(), "word".into()],
                pos: vec![],
                count: 0.,
                phonemes: "x # y # z".into(),
            },
        ];
        assert!(heads.correct(&mut grams, &input, &features));
        assert_eq!(grams[0].phonemes, "x # y");
        assert_eq!(grams[1].phonemes, "b c # y # a");
        assert!(!heads.correct(&mut grams, &input, &features));
    }
}
