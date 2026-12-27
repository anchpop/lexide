//! NAIST entries selected by surface frequency, followed by OpenJTalk's NJD
//! pronunciation, accent-phrase and vowel devoicing rules. The dictionary
//! builder uses only unannotated text; preprocessing always runs on the phrase.
use crate::segment::Dictionary;
use crate::{Gram, gram};
use jpreprocess_njd::NJD;
pub use jpreprocess_njd::NJDNode;
use std::sync::OnceLock;

fn phone_ipa(phone: &str) -> Option<&'static str> {
    Some(match phone {
        "a" => "a",
        "i" => "i",
        "I" => "i̥",
        "u" => "ɯᵝ",
        "U" => "ɯ̥ᵝ",
        "e" => "e",
        "o" => "o",
        "k" => "k",
        "ky" => "kʲ",
        "g" => "ɡ",
        "gy" => "ɡʲ",
        "s" => "s",
        "sh" => "ɕ",
        "z" => "z",
        "j" => "dʑ",
        "t" => "t",
        "ty" => "tʲ",
        "ch" => "tɕ",
        "ts" => "ts",
        "d" => "d",
        "dy" => "dʲ",
        "n" => "n",
        "ny" => "ɲ",
        "h" => "h",
        "hy" => "ç",
        "f" => "ɸ",
        "b" => "b",
        "by" => "bʲ",
        "p" => "p",
        "py" => "pʲ",
        "m" => "m",
        "my" => "mʲ",
        "y" => "j",
        "r" => "ɾ",
        "ry" => "ɾʲ",
        "w" => "w",
        "N" => "ɴ",
        "v" => "v",
        _ => return None,
    })
}

/// Rows are a corpus count, then the NAIST nodes that one spelling stands for.
/// Phrases whose words read differently on their own have several.
pub fn dictionary(tsv: &'static str) -> Dictionary {
    tsv.lines()
        .map(|line| {
            let (count, nodes) = line.split_once('\t').unwrap();
            let surface: String = nodes
                .split('\t')
                .map(|n| n.split_once(',').unwrap().0)
                .collect();
            (surface, (16.0 - count.parse::<f64>().unwrap().ln(), nodes))
        })
        .collect()
}

pub fn nodes(text: &str, dict: &Dictionary) -> Vec<NJDNode> {
    crate::segment::entries(text, dict)
        .into_iter()
        .filter_map(|(_, nodes)| nodes)
        .flat_map(|nodes| nodes.split('\t').map(NJDNode::new_single))
        .collect()
}

/// Applies the accent and sound rules. Each node that sounds comes with its
/// phones, led by `%` where it opens an accent phrase.
pub fn pronounce(nodes: Vec<NJDNode>) -> Vec<(String, Vec<String>)> {
    let mut njd = NJD { nodes };
    njd.preprocess();
    let mut result: Vec<(String, Vec<String>)> = Vec::new();
    let mut mora_index = 0;
    let mut nucleus = 0;
    let mut geminate = false;
    let mut previous = String::new();
    for node in njd.nodes {
        let pron = node.get_pron();
        if pron.mora_size() == 0 {
            continue;
        }
        let mut phones = Vec::new();
        if result.is_empty() || node.get_chain_flag() != Some(true) {
            phones.push("%".into());
            mora_index = 0;
            nucleus = pron.accent();
        }
        for mora in pron.moras() {
            mora_index += 1;
            let (c, v) = mora.phonemes();
            for native in c
                .map(|c| c.to_string())
                .into_iter()
                .chain(v.map(|v| v.to_string()))
            {
                if native == "cl" {
                    geminate = true;
                    continue;
                }
                let mapped = if native == "-" {
                    previous.as_str()
                } else {
                    phone_ipa(&native).unwrap_or("")
                };
                if mapped.is_empty() {
                    continue;
                }
                let mut phone = mapped.to_owned();
                previous.clone_from(&phone);
                if geminate {
                    phone.push('ː');
                    geminate = false;
                }
                if mora_index == nucleus
                    && ("aeioɯ".contains(previous.chars().next().unwrap()) || previous == "ɴ")
                {
                    phone.push('ꜜ');
                }
                phones.push(phone);
            }
        }
        if phones.iter().any(|p| p != "%") {
            result.push((node.get_string().into(), phones));
        }
    }
    result
}

pub fn words(text: &str) -> Vec<Gram> {
    static DICT: OnceLock<Dictionary> = OnceLock::new();
    let dict = DICT.get_or_init(|| dictionary(include_str!("japanese.tsv")));
    let mut result: Vec<Gram> = Vec::new();
    for (written, phones) in pronounce(nodes(text, dict)) {
        let phrase = phones.join(" ");
        // Auxiliary verbs and particles can be separate dictionary nodes within
        // one accent phrase. A gram boundary here would add an audible word break.
        if !phrase.starts_with('%')
            && let Some(last) = result.last_mut()
        {
            last.words[0].push_str(&written);
            last.phonemes.push(' ');
            last.phonemes.push_str(&phrase);
        } else {
            result.push(gram(&written, phrase, "X"));
        }
    }
    result
}
