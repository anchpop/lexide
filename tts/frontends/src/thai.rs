//! Wiktionary pronunciations for word and syllable entries, segmented from raw Thai text.
use std::sync::OnceLock;

use crate::{Gram, gram, segment};
pub fn words(text: &str) -> Vec<Gram> {
    static DICT: OnceLock<segment::Dictionary> = OnceLock::new();
    let dict = DICT.get_or_init(|| {
        include_str!("tha.tsv")
            .lines()
            .filter_map(|line| {
                let mut fields = line.split('\t');
                let word = fields.next()?;
                let ipa = fields.next()?;
                let count = fields.next()?.parse::<f64>().ok()?;
                Some((word.into(), (14. - count.ln(), ipa)))
            })
            .collect()
    });
    let mut out = Vec::<Gram>::new();
    for (surface, entry) in segment::entries(text, dict) {
        if surface == "ๆ" {
            if let Some(last) = out.last().cloned() {
                out.push(last);
            }
        } else if let Some(ipa) = entry {
            out.push(gram(surface, ipa.to_string(), "X"));
        }
    }
    out
}
