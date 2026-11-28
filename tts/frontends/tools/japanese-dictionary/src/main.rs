//! Run with native jpreprocess 0.15 and its naist-jdic feature. Input is raw text,
//! one sentence per line. Keep the commonest NAIST analysis for each surface.
use jpreprocess::{JPreprocess, SystemDictionaryConfig, kind::JPreprocessDictionaryKind};
use std::{
    collections::BTreeMap,
    io::{self, BufRead},
};
fn main() {
    let dict = SystemDictionaryConfig::Bundled(JPreprocessDictionaryKind::NaistJdic)
        .load()
        .unwrap();
    let jp = JPreprocess::with_dictionaries(dict, None);
    let mut variants = BTreeMap::<String, BTreeMap<String, usize>>::new();
    let lines = io::stdin().lock().lines().map(Result::unwrap);
    let characters = (0x3041..0x3100)
        .chain(0x4e00..0xa000)
        .filter_map(char::from_u32)
        .map(|c| c.to_string());
    for line in lines.chain(characters) {
        for node in jp.text_to_njd(&line).unwrap().nodes {
            *variants
                .entry(node.get_string().into())
                .or_default()
                .entry(node.to_string())
                .or_default() += 1;
        }
    }
    for (_, rows) in variants {
        let (node, count) = rows.into_iter().max_by_key(|(_, n)| *n).unwrap();
        let fields: Vec<_> = node.split(',').collect();
        if fields.len() != 13 || matches!(fields[9], "" | "*") || fields[10].ends_with("/0") {
            continue;
        }
        println!("{count}\t{node}");
    }
}
