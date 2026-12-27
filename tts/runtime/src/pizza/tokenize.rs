//! Reproduce the training frontend and BERT cache, without tokenizing
//! the original transcript a second time. Each WordPiece keeps the index of
//! its spoken word, not the index of a spelling in the vocabulary.
use super::Input;
use crate::{Gram, Tokenizer};
use serde_json::Value;
use std::collections::HashMap;
use unicode_general_category::{GeneralCategory, get_general_category};
use unicode_normalization::UnicodeNormalization;

pub(super) struct Frontend {
    tokenizer: Tokenizer,
    pieces: WordPiece,
    /// BERT's position table.
    context: usize,
}

impl Frontend {
    pub(super) fn new(manifest: &Value, context: usize) -> Result<Self, String> {
        let spec =
            serde_json::from_value(manifest["frontend"].clone()).map_err(|e| e.to_string())?;
        let columns: Vec<String> =
            serde_json::from_value(manifest["lexical"].clone()).map_err(|e| e.to_string())?;
        if columns != ["stress", "tone", "accent", "pos", "rarity", "boundary"] {
            return Err("unexpected Pizza lexical features".into());
        }
        let vocab = manifest["bertVocab"]
            .as_array()
            .ok_or("missing BERT vocabulary")?;
        let mut ids = HashMap::with_capacity(vocab.len());
        for (i, v) in vocab.iter().enumerate() {
            let word = v.as_str().ok_or("invalid BERT vocabulary")?;
            if ids.insert(word.to_owned(), i).is_some() {
                return Err("duplicate BERT vocabulary entry".into());
            }
        }
        // Default to true as on v32. Only a voice explicitly adapted to
        // missing Yap metadata should zero POS, rarity and boundary hints.
        let hints = match manifest.get("hints") {
            None => true,
            Some(value) => value.as_bool().ok_or("invalid Pizza hints flag")?,
        };
        Ok(Self {
            tokenizer: Tokenizer::new(spec, &columns, hints)?,
            pieces: WordPiece::new(ids, manifest["ownBert"] == true)?,
            context,
        })
    }

    pub(super) fn phones(&self) -> &[String] {
        self.tokenizer.phones()
    }

    pub(super) fn prepare(&self, grams: &[Gram]) -> Result<Input, String> {
        let (tokens, alignment) = self.tokenizer.aligned(grams)?;
        let words = alignment.names;
        if words.is_empty() {
            return Err("no spoken words".into());
        }
        let mut seq = Vec::with_capacity(tokens.ids.len());
        let mut piece_ids = vec![self.pieces.cls];
        let mut piece_owners = vec![-1];
        let mut next = 0;
        for ((id, owner), lex) in tokens
            .ids
            .into_iter()
            .zip(alignment.owner)
            .zip(tokens.lexical.chunks_exact(6))
        {
            seq.push([id, owner, lex[0], lex[1], lex[2], lex[3], lex[4], lex[5]]);
            if owner == next as i64 {
                self.pieces.encode(&words[next], &mut piece_ids);
                next += 1;
            } else if owner < 0
                && let Some(mark) = self.tokenizer.mark(id)
            {
                self.pieces.encode(mark, &mut piece_ids);
            }
            piece_owners.resize(piece_ids.len(), owner);
            if piece_ids.len() >= self.context {
                return Err("utterance exceeds the voice text limit".into());
            }
        }
        piece_ids.push(self.pieces.sep);
        piece_owners.push(-1);
        Ok(Input {
            seq,
            words,
            piece_ids,
            piece_owners,
        })
    }
}

struct WordPiece {
    /// Ours (pizza.bert) keeps accents and reads curly apostrophes as straight; Google's drops accents.
    own: bool,
    ids: HashMap<String, usize>,
    cls: usize,
    sep: usize,
    unk: usize,
}

// The ideograph ranges split off by the uncased BertNormalizer.
fn ideograph(c: char) -> bool {
    matches!(c as u32,0x4e00..=0x9fff | 0x3400..=0x4dbf | 0x20000..=0x2a6df | 0x2a700..=0x2b73f | 0x2b740..=0x2b81f | 0x2b820..=0x2ceaf | 0xf900..=0xfaff | 0x2f800..=0x2fa1f)
}

impl WordPiece {
    fn new(ids: HashMap<String, usize>, own: bool) -> Result<Self, String> {
        let get = |s: &str| {
            ids.get(s)
                .copied()
                .ok_or_else(|| format!("BERT vocabulary lacks {s}"))
        };
        Ok(Self {
            cls: get("[CLS]")?,
            sep: get("[SEP]")?,
            unk: get("[UNK]")?,
            own,
            ids,
        })
    }

    /// Uncased BERT basic tokenizer, applied separately to each pre-split item.
    fn encode(&self, text: &str, ids: &mut Vec<usize>) {
        let before = ids.len();
        let mut run = String::new();
        let text = if self.own {
            text.replace('’', "'")
        } else {
            text.nfd()
                .filter(|&c| get_general_category(c) != GeneralCategory::NonspacingMark)
                .collect()
        };
        for c in text.chars().flat_map(char::to_lowercase) {
            let category = get_general_category(c).abbreviation();
            if !c.is_whitespace() && (c == '\u{fffd}' || category.starts_with('C')) {
                continue;
            }
            if c.is_whitespace()
                || c.is_ascii_punctuation()
                || category.starts_with('P')
                || ideograph(c)
            {
                self.segment(&run, ids);
                run.clear();
                if !c.is_whitespace() {
                    self.segment(c.encode_utf8(&mut [0; 4]), ids);
                }
            } else {
                run.push(c);
            }
        }
        self.segment(&run, ids);
        // Unmatched phone groups get the same [UNK] as the offline cache.
        if ids.len() == before {
            ids.push(self.unk);
        }
    }

    /// Greedy longest-match WordPiece. A failed suffix invalidates the
    /// entire pre-token, including any already-emitted prefix pieces.
    fn segment(&self, text: &str, ids: &mut Vec<usize>) {
        if text.is_empty() {
            return;
        }
        if text.chars().count() > 100 {
            ids.push(self.unk);
            return;
        }
        let start = ids.len();
        let mut rest = text;
        let mut candidate = String::with_capacity(text.len() + 2);
        while !rest.is_empty() {
            candidate.clear();
            if rest.len() != text.len() {
                candidate.push_str("##");
            }
            let offset = candidate.len();
            candidate.push_str(rest);
            loop {
                if let Some(&id) = self.ids.get(&candidate) {
                    ids.push(id);
                    rest = &rest[candidate.len() - offset..];
                    break;
                }
                candidate.pop();
                if candidate.len() == offset {
                    ids.truncate(start);
                    ids.push(self.unk);
                    return;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn frontend() -> Frontend {
        Frontend::new(&spec(), 512).unwrap()
    }
    fn spec() -> Value {
        json!({
            "frontend": {
                "version": 4, "symbolTable": ["<pad>","<bos>","<eos>","<sp>","!","a"],
                "phones":["a"], "punctuation":["!"], "aliases":{}, "clitics":["'"],
                "elisionEndings":[], "attachedTags":[], "pos":{"X":1}, "otherPos":2,
                "stress":{"ˈ":1}, "rarityBuckets":16, "wordBreak":"#", "phrase":"%", "nucleus":"ꜜ"
            },
            "lexical":["stress","tone","accent","pos","rarity","boundary"],
            "bertVocab":["[UNK]","[CLS]","[SEP]","ca","##fe","'","s","!","a","中","文"]
        })
    }
    #[test]
    fn public_encoder_drops_only_training_hints() {
        let mut manifest = spec();
        manifest["hints"] = json!(false);
        let grams = [gram(&["a", "a"], "ˈa # a")];
        let rich = frontend().prepare(&grams).unwrap();
        let plain = Frontend::new(&manifest, 512)
            .unwrap()
            .prepare(&grams)
            .unwrap();
        assert_eq!(rich.piece_ids, plain.piece_ids);
        assert_eq!(rich.seq.len(), plain.seq.len());
        assert_eq!(rich.seq[1][2], 1);
        for (a, b) in rich.seq.iter().zip(plain.seq) {
            assert_eq!(a[..5], b[..5]);
            assert_eq!(b[5..], [0; 3]);
        }
    }
    fn gram(names: &[&str], phones: &str) -> Gram {
        Gram {
            words: names.iter().map(|s| s.to_string()).collect(),
            pos: vec!["X".to_owned(); names.len()],
            count: 3.,
            phonemes: phones.to_owned(),
        }
    }
    #[test]
    fn clitics_and_punctuation_keep_word_indices() {
        let f = frontend();
        let input = f
            .prepare(&[gram(&["Café", "'s", "!", "a"], "ˈa a # a")])
            .unwrap();
        assert_eq!(input.words, ["café's", "a"]);
        assert_eq!(
            input.seq.iter().map(|t| t[1]).collect::<Vec<_>>(),
            [-1, 0, 0, -1, 1, -1]
        );
        assert_eq!(input.seq[1], [5, 0, 1, 0, 0, 1, 3, 0]);
        assert_eq!(input.piece_ids, [1, 3, 4, 5, 6, 7, 8, 2]);
        assert_eq!(input.piece_owners, [-1, 0, 0, 0, 0, -1, 1, -1]);
    }
    #[test]
    fn merged_phones_split_into_known_ones() {
        let mut manifest = spec();
        manifest["frontend"]["symbolTable"] = json!(["<pad>", "<bos>", "<eos>", "<sp>", "e", "ʊ"]);
        manifest["frontend"]["phones"] = json!(["e", "ʊ"]);
        let f = Frontend::new(&manifest, 512).unwrap();
        let read = |phones| Ok::<_, String>(f.prepare(&[gram(&["a"], phones)])?.seq);
        assert_eq!(read("ˈeʊ").unwrap(), read("ˈe ˈʊ").unwrap());
        assert!(read("eə").is_err());
    }
    #[test]
    fn unknown_words_and_failed_suffixes_do_not_shift_alignment() {
        let f = frontend();
        let input = f
            .prepare(&[
                gram(&["unmatched"], "a # a"),
                gram(&["cafez", "中文"], "a # a"),
            ])
            .unwrap();
        assert_eq!(input.words, ["", "", "cafez", "中文"]);
        assert_eq!(input.piece_ids, [1, 0, 0, 0, 9, 10, 2]);
        assert_eq!(input.piece_owners, [-1, 0, 1, 2, 3, 3, -1]);
    }
    #[test]
    fn rejects_empty_or_overlong_context_instead_of_truncating() {
        let f = frontend();
        assert!(f.prepare(&[gram(&["!"], "")]).is_err());
        let grams = vec![gram(&["a"], "a"); 511];
        assert_eq!(f.prepare(&grams[..510]).unwrap().piece_ids.len(), 512);
        assert!(f.prepare(&grams).is_err());
    }
}
