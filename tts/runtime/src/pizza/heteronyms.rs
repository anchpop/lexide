//! Learned classifiers, one per ambiguous spelling, that choose its reading from what BERT says of its sentence.
use super::{Input, PizzaVoice, Weights, bert, tokenize::Frontend};
use crate::Gram;
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Deserialize)]
struct Entry {
    word: String,
    readings: Vec<Vec<String>>,
    bias: Vec<f32>,
}
struct Head {
    /// What each sense may sound like next to different words, the usual one
    /// first. A sense without readings leaves the front end's.
    readings: Vec<Vec<String>>,
    bias: Vec<f32>,
    /// The first sense's row of the weight table; the others follow.
    row: usize,
}
pub(super) struct Heads(HashMap<String, Head>);

const WEIGHT: &str = "heteronyms";

impl Heads {
    pub(super) fn load(weights: &Weights, frontend: &Frontend) -> Result<Self, String> {
        let entries: Vec<Entry> =
            serde_json::from_value(weights.manifest["heteronyms"]["words"].clone())
                .map_err(|e| e.to_string())?;
        let mut row = 0;
        let mut heads = HashMap::new();
        for Entry {
            word,
            readings,
            bias,
        } in entries
        {
            for phonemes in readings.iter().flatten() {
                let input = frontend.prepare(&[Gram {
                    words: vec![word.clone()],
                    pos: vec!["X".into()],
                    count: 0.,
                    phonemes: phonemes.clone(),
                }])?;
                if input.words != [word.as_str()] {
                    return Err(format!("invalid heteronym pronunciation for {word}"));
                }
            }
            if readings.len() != bias.len() {
                return Err(format!("invalid heteronym head for {word}"));
            }
            let n = bias.len();
            heads.insert(
                word,
                Head {
                    readings,
                    bias,
                    row,
                },
            );
            row += n;
        }
        if weights.tensors.get(WEIGHT).map(|t| &t.shape[..]) != Some(&[row, weights.bert_width()]) {
            return Err("invalid heteronym weights".into());
        }
        Ok(Self(heads))
    }
    fn correct(
        &self,
        weights: &Weights,
        grams: &mut [Gram],
        input: &Input,
        features: &[f32],
    ) -> bool {
        let width = weights.bert_width();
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
                if let Some(word) = input.words.get(idx)
                    && gram.words[i].to_lowercase() == *word
                    && let Some(head) = self.0.get(word)
                    && let Some(reading) = head.reading(
                        |sense| weights.row(WEIGHT, head.row + sense),
                        &features[idx * width..][..width],
                        group,
                    )
                {
                    *group = reading;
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
    /// The sentence's sense, unless the front end already has one of its readings.
    fn reading<'a>(
        &self,
        weight: impl Fn(usize) -> &'a [f32],
        features: &[f32],
        stock: &str,
    ) -> Option<&str> {
        let score = |sense: usize| {
            let row = weight(sense).iter().zip(features);
            row.map(|(w, x)| w * x).sum::<f32>() + self.bias[sense]
        };
        let sense = (0..self.bias.len()).max_by(|&a, &b| score(a).total_cmp(&score(b)))?;
        let readings = &self.readings[sense];
        (!readings.iter().any(|r| r == stock))
            .then(|| readings.first())?
            .map(String::as_str)
    }
}
impl PizzaVoice {
    fn prepare_site(&self, grams: &mut [Gram], compute: bool) -> Result<(Input, Vec<f32>), String> {
        let mut input = self.frontend.prepare(grams)?;
        let features = if compute || self.heads.is_some() {
            bert::features(&self.weights, &input)
        } else {
            vec![]
        };
        if let Some(heads) = &self.heads
            && heads.correct(&self.weights, grams, &input, &features)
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
    fn chooses_a_sense_but_keeps_its_variants() {
        let reading = |s: &str| s.to_string();
        let head = Head {
            readings: vec![
                vec![reading("a"), reading("a z")],
                vec![reading("b")],
                vec![],
            ],
            bias: vec![0., 0., -1.],
            row: 0,
        };
        let weight = [[1., 0.], [-1., 0.], [0., 9.]];
        let choose = |x: [f32; 2], stock| head.reading(|sense| &weight[sense], &x, stock);
        assert_eq!(choose([1., 0.], "b"), Some("a"));
        assert_eq!(choose([1., 0.], "a z"), None);
        assert_eq!(choose([-1., 0.], "a z"), Some("b"));
        assert_eq!(choose([-1., 1.], "c"), None);
    }
}
