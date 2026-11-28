//! Lowest-cost segmentation. An unknown character costs more than an uncommon
//! word, and always advances the cursor. Entries return in text order.
use std::collections::HashMap;
pub type Dictionary = HashMap<&'static str, (f64, &'static str)>;
pub fn entries<'a>(text: &'a str, dict: &Dictionary) -> Vec<(&'a str, Option<&'static str>)> {
    let offsets: Vec<_> = text
        .char_indices()
        .map(|(i, _)| i)
        .chain([text.len()])
        .collect();
    let n = offsets.len() - 1;
    let mut cost = vec![0.; n + 1];
    let mut next = vec![n; n];
    for i in (0..n).rev() {
        next[i] = i + 1;
        cost[i] = cost[i + 1] + 23.;
        for end in i + 1..=(i + 24).min(n) {
            if let Some((word_cost, _)) = dict.get(&text[offsets[i]..offsets[end]]) {
                let candidate = cost[end] + word_cost;
                if candidate < cost[i] {
                    cost[i] = candidate;
                    next[i] = end;
                }
            }
        }
    }
    let mut entries = Vec::new();
    let mut i = 0;
    while i < n {
        let end = next[i];
        let surface = &text[offsets[i]..offsets[end]];
        entries.push((surface, dict.get(surface).map(|(_, value)| *value)));
        i = end;
    }
    entries
}
