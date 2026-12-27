//! Builds src/japanese.tsv from Yap's sentences (JSONL with text and grams on stdin).
//!
//! NAIST's own analysis is the starting point. Where Yap reads one word of a sentence
//! differently, that word takes Yap's reading; a sentence that still differs is dropped.
//! The table keeps the commonest analysis of each spelling, then gains short phrases
//! wherever cutting a sentence with the table alone gives the wrong phones.
use jpreprocess::{JPreprocess, SystemDictionaryConfig, kind::JPreprocessDictionaryKind};
use pizza_frontend::japanese::{NJDNode, dictionary, nodes, pronounce};
use similar::{Algorithm, DiffTag, capture_diff_slices};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    hash::{DefaultHasher, Hash, Hasher},
    io::{self, BufRead},
    ops::Range,
};

const ROUNDS: usize = 3;
const LONGEST: usize = 5;

type Words = Vec<(String, Vec<String>)>;
/// Spelling -> analysis -> count.
type Counts = BTreeMap<String, BTreeMap<String, usize>>;

fn bare(phone: &str) -> String {
    phone.replace(['ꜜ', '\u{325}', '\u{30a}'], "")
}

/// Every phone with the word it belongs to.
fn phones(words: &Words) -> (Vec<&str>, Vec<usize>) {
    words
        .iter()
        .enumerate()
        .flat_map(|(i, (_, phones))| {
            phones
                .iter()
                .filter(|p| *p != "%")
                .map(move |p| (p.as_str(), i))
        })
        .unzip()
}

fn say(rows: &[String]) -> Words {
    pronounce(rows.iter().map(|r| NJDNode::new_single(r)).collect())
}

/// Character ranges of consecutive spellings.
fn spans<'a>(surfaces: impl Iterator<Item = &'a str>) -> Vec<Range<usize>> {
    surfaces
        .scan(0, |at, s| {
            let start = *at;
            *at += s.chars().count();
            Some(start..*at)
        })
        .collect()
}

fn surface(node: &str) -> &str {
    node.split_once(',').unwrap().0
}

/// Phones -> the kana that say them.
fn kana() -> HashMap<Vec<String>, String> {
    let single = ('ア'..='ヴ')
        .filter(|c| !"ァィゥェォッャュョヮ".contains(*c))
        .map(String::from);
    let glided = "キギシジチニヒビピミリ"
        .chars()
        .flat_map(|c| "ャュョ".chars().map(move |y| format!("{c}{y}")));
    let foreign = "シェ ジェ チェ ツァ ツェ ツォ ティ ディ トゥ ドゥ デュ ファ フィ フェ フォ ウィ ウェ ウォ ヴァ ヴィ ヴェ ヴォ"
        .split(' ')
        .map(String::from);
    let mut map = HashMap::new();
    for kana in single.chain(glided).chain(foreign) {
        let words = say(&[format!("x,名詞,一般,*,*,*,*,x,{kana},{kana},0/1,*,-1")]);
        let phones = phones(&words).0.into_iter().map(bare).collect();
        map.entry(phones).or_insert(kana);
    }
    map
}

/// The node, read as `target`.
fn reread(node: &str, target: &[&str], kana: &HashMap<Vec<String>, String>) -> Option<String> {
    let (mut read, mut moras, mut accent) = (String::new(), 0, 0);
    let mut i = 0;
    while i < target.len() {
        let mut mora: Vec<String> = target[i..(i + 2).min(target.len())]
            .iter()
            .map(|p| bare(p))
            .collect();
        if let Some(single) = mora[0].strip_suffix('ː') {
            mora[0] = single.into();
            read.push('ッ');
            moras += 1;
        }
        let text = kana.get(&mora).or_else(|| {
            mora.truncate(1);
            kana.get(&mora)
        })?;
        read.push_str(text);
        moras += 1;
        if target[i..i + mora.len()].iter().any(|p| p.contains('ꜜ')) {
            accent = moras;
        }
        i += mora.len();
    }
    let mut fields: Vec<_> = node.split(',').map(str::to_owned).collect();
    fields[8].clone_from(&read);
    fields[9] = read;
    fields[10] = format!("{accent}/{moras}");
    Some(fields.join(","))
}

/// NAIST's nodes, made to say the target. None if a few rereadings cannot do it.
fn truth(
    mut rows: Vec<String>,
    target: &[&str],
    kana: &HashMap<Vec<String>, String>,
) -> Option<Vec<String>> {
    let plain: Vec<_> = target.iter().map(|p| bare(p)).collect();
    let words = say(&rows);
    let (said, owner) = phones(&words);
    let said: Vec<_> = said.into_iter().map(bare).collect();
    if said == plain {
        return Some(rows);
    }
    // Where each word's phones end in the target. Phones the target adds between words go to the
    // word before; a boundary inside a replaced stretch is unknown.
    let mut ends = vec![None; said.len() + 1];
    for op in capture_diff_slices(Algorithm::Myers, &said, &plain) {
        let (_, old, new) = op.as_tag_tuple();
        if op.tag() == DiffTag::Equal {
            for (o, n) in old.clone().zip(new.clone()) {
                ends[o + 1] = Some(n + 1);
            }
        }
        ends[old.end] = Some(new.end);
    }
    let places = spans(rows.iter().map(|r| surface(r)));
    let said_places = spans(words.iter().map(|w| w.0.as_str()));
    let mut start = 0;
    for (word, place) in said_places.iter().enumerate() {
        let old = owner.partition_point(|&w| w < word)..owner.partition_point(|&w| w <= word);
        let end = ends[old.end]?;
        if said[old] != plain[start..end] {
            let row = places.iter().position(|p| p == place)?;
            rows[row] = reread(&rows[row], &target[start..end], kana)?;
        }
        start = end;
    }
    let words = say(&rows);
    (phones(&words).0.into_iter().map(bare).collect::<Vec<_>>() == plain).then_some(rows)
}

/// The node ranges to try for each stretch the table gets wrong, shortest first.
fn wrong(rows: &[String], table: &Words) -> Vec<Vec<Range<usize>>> {
    let words = say(rows);
    let (want, owner) = phones(&words);
    let (got, _) = phones(table);
    let places = spans(rows.iter().map(|r| surface(r)));
    let said_places = spans(words.iter().map(|w| w.0.as_str()));
    if places.last().map(|p| p.end) != said_places.last().map(|p| p.end) {
        return Vec::new();
    }
    capture_diff_slices(Algorithm::Myers, &want, &got)
        .into_iter()
        .filter(|op| op.tag() != DiffTag::Equal)
        .map(|op| {
            let at = op.old_range();
            let first = owner[at.start.min(owner.len() - 1)];
            let last = owner[at.end.max(at.start + 1).min(owner.len()) - 1];
            let (from, to) = (said_places[first].start, said_places[last].end);
            let start = places.partition_point(|p| p.end <= from);
            let end = places.partition_point(|p| p.start < to);
            [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2)]
                .into_iter()
                .filter(|(before, after)| start >= *before && end + after <= rows.len())
                .map(|(before, after)| start - before..end + after)
                .filter(|r| r.len() <= LONGEST)
                .collect()
        })
        .collect()
}

fn key(rows: &[String]) -> String {
    rows.iter().map(|r| surface(r)).collect()
}

fn best(readings: &BTreeMap<String, usize>) -> (&String, usize, usize) {
    let (row, count) = readings.iter().max_by_key(|(_, n)| **n).unwrap();
    (row, *count, readings.values().sum())
}

fn table(entries: &BTreeMap<String, (usize, String)>) -> pizza_frontend::segment::Dictionary {
    let tsv: String = entries
        .values()
        .map(|(count, row)| format!("{count}\t{row}\n"))
        .collect();
    dictionary(tsv.leak())
}

fn main() {
    let dict = SystemDictionaryConfig::Bundled(JPreprocessDictionaryKind::NaistJdic)
        .load()
        .unwrap();
    let jp = JPreprocess::with_dictionaries(dict, None);
    let naist = |text: &str| -> Vec<String> {
        let njd = jp.text_to_njd(text).unwrap();
        njd.nodes.iter().map(|n| n.to_string()).collect()
    };
    let kana = kana();
    let mut counts = Counts::new();
    for c in (0x3041..0x3100)
        .chain(0x4e00..0xa000)
        .filter_map(char::from_u32)
    {
        for row in naist(&c.to_string()) {
            *counts
                .entry(surface(&row).into())
                .or_default()
                .entry(row)
                .or_default() += 1;
        }
    }
    let (mut train, mut held, mut dropped) = (Vec::new(), Vec::new(), 0);
    for line in io::stdin().lock().lines() {
        let row: serde_json::Value = serde_json::from_str(&line.unwrap()).unwrap();
        let text = row["text"].as_str().unwrap().replace('\n', " ");
        let target: Vec<&str> = row["grams"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|g| g["phonemes"].as_str().unwrap().split_whitespace())
            .filter(|p| !matches!(*p, "%" | "#"))
            .collect();
        let mut hash = DefaultHasher::new();
        text.hash(&mut hash);
        if hash.finish().is_multiple_of(40) {
            held.push((
                text.clone(),
                target.iter().map(|p| p.to_string()).collect::<Vec<_>>(),
            ));
            continue;
        }
        match truth(naist(&text), &target, &kana) {
            Some(rows) => train.push((text, rows)),
            None => dropped += 1,
        }
    }
    eprintln!("{} sentences, {dropped} dropped", train.len());
    for (_, rows) in &train {
        for row in rows {
            *counts
                .entry(surface(row).into())
                .or_default()
                .entry(row.clone())
                .or_default() += 1;
        }
    }
    let mut entries = BTreeMap::new();
    for (spelling, readings) in &counts {
        let (row, count, _) = best(readings);
        let fields: Vec<_> = row.split(',').collect();
        if fields.len() == 13 && !matches!(fields[9], "" | "*") && !fields[10].ends_with("/0") {
            entries.insert(spelling.clone(), (count, row.clone()));
        }
    }
    for round in 0..=ROUNDS {
        let dict = table(&entries);
        let (mut exact, mut same) = (0, 0);
        for (text, target) in &held {
            let words = pronounce(nodes(text, &dict));
            let (said, _) = phones(&words);
            exact += usize::from(said == *target);
            same += usize::from(
                said.into_iter()
                    .map(bare)
                    .eq(target.iter().map(|p| bare(p))),
            );
        }
        let n = held.len() as f64;
        eprintln!(
            "round {round}: {} entries, held-out sentences {:.4} right, {:.4} with accent",
            entries.len(),
            same as f64 / n,
            exact as f64 / n
        );
        if round == ROUNDS {
            break;
        }
        let misses: Vec<_> = train
            .iter()
            .flat_map(|(text, rows)| {
                let said = pronounce(nodes(text, &dict));
                wrong(rows, &said).into_iter().map(move |r| (rows, r))
            })
            .collect();
        let keys: BTreeSet<_> = misses
            .iter()
            .flat_map(|(rows, ranges)| ranges.iter().map(|r| key(&rows[r.clone()])))
            .collect();
        let mut found = Counts::new();
        for (_, rows) in &train {
            for start in 0..rows.len() {
                for end in start + 1..=(start + LONGEST).min(rows.len()) {
                    let phrase = key(&rows[start..end]);
                    if keys.contains(&phrase) {
                        *found
                            .entry(phrase)
                            .or_default()
                            .entry(rows[start..end].join("\t"))
                            .or_default() += 1;
                    }
                }
            }
        }
        let mut votes = BTreeMap::<String, usize>::new();
        for (rows, ranges) in &misses {
            let choice = ranges.iter().map(|r| &rows[r.clone()]).find(|rows| {
                let phrase = key(rows);
                let (row, count, total) = best(&found[&phrase]);
                *row == rows.join("\t")
                    && count * 10 >= total * 6
                    && entries.get(&phrase).is_none_or(|(_, known)| known != row)
            });
            if let Some(rows) = choice {
                *votes.entry(key(rows)).or_default() += 1;
            }
        }
        for (phrase, votes) in votes {
            if votes >= 2 {
                let (row, count, _) = best(&found[&phrase]);
                entries.insert(phrase, (count, row.clone()));
            }
        }
    }
    for (count, row) in entries.values() {
        println!("{count}\t{row}");
    }
}
