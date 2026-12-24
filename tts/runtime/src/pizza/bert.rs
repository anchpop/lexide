//! BERT word features: hidden states mean-pooled over each word's pieces.
use super::{Input, Weights, nn::*};

// The v32 training cache stored pooled features in IEEE binary16. Round once,
// including subnormals, before projecting into the two prosody networks.
fn cached(x: f32) -> f32 {
    let exponent = ((x.to_bits() >> 23) & 255) as i32 - 127;
    let unit = f32::from_bits(((exponent.max(-14) - 10 + 127) as u32) << 23);
    (x / unit).round_ties_even() * unit
}

impl Weights {
    /// Encoder layers whose layer-normalized states are concatenated. None: the raw last state (BERT-Tiny).
    fn bert_layers(&self) -> Option<Vec<usize>> {
        serde_json::from_value(self.manifest["bertLayers"].clone()).ok()
    }
    /// Numbers per word.
    pub(super) fn bert_width(&self) -> usize {
        self.get("bert.embeddings.LayerNorm.bias").len() * self.bert_layers().map_or(1, |l| l.len())
    }
}

pub(super) fn features(w: &Weights, input: &Input) -> Vec<f32> {
    let d = w.get("bert.embeddings.LayerNorm.bias").len();
    let layers = w.bert_layers();
    let n = input.piece_ids.len();
    let mut x = Vec::with_capacity(n * d);
    for &id in &input.piece_ids {
        x.extend_from_slice(w.row("bert.embeddings.word_embeddings.weight", id));
    }
    // A factored word table: vocabulary x rank, then rank x width.
    if w.tensors.contains_key("bert.embeddings.expand.weight") {
        x = w.project("bert.embeddings.expand", &x);
    }
    for (i, row) in x.chunks_exact_mut(d).enumerate() {
        add(
            row,
            w.row("bert.embeddings.token_type_embeddings.weight", 0),
        );
        add(row, w.row("bert.embeddings.position_embeddings.weight", i));
    }
    w.norm("bert.embeddings.LayerNorm", &mut x, 1e-12);
    let mut states = Vec::new();
    for i in 0.. {
        let p = format!("bert.encoder.layer.{i}");
        if !w.tensors.contains_key(&format!("{p}.output.dense.weight")) {
            break;
        }
        let mut qkv = vec![0.; n * 3 * d];
        for (idx, key) in ["query", "key", "value"].iter().enumerate() {
            let y = w.project(&format!("{p}.attention.self.{key}"), &x);
            for (row, src) in qkv.chunks_exact_mut(3 * d).zip(y.chunks_exact(d)) {
                row[idx * d..][..d].copy_from_slice(src);
            }
        }
        let a = attention(&qkv, d, d / 64);
        add(
            &mut x,
            &w.project(&format!("{p}.attention.output.dense"), &a),
        );
        w.norm(&format!("{p}.attention.output.LayerNorm"), &mut x, 1e-12);
        let mut y = w.project(&format!("{p}.intermediate.dense"), &x);
        gelu(&mut y);
        add(&mut x, &w.project(&format!("{p}.output.dense"), &y));
        w.norm(&format!("{p}.output.LayerNorm"), &mut x, 1e-12);
        if layers.as_ref().is_some_and(|l| l.contains(&(i + 1))) {
            let mut state = x.clone();
            standardize(&mut state, d, 1e-5);
            states.push(state);
        }
    }
    if layers.is_none() {
        states.push(x);
    }
    let width = d * states.len();
    let mut out = vec![0.; input.words.len() * width];
    let mut counts = vec![0usize; input.words.len()];
    for (piece, &owner) in input.piece_owners.iter().enumerate() {
        if owner >= 0 {
            let row = &mut out[owner as usize * width..][..width];
            for (part, state) in row.chunks_exact_mut(d).zip(&states) {
                add(part, &state[piece * d..][..d]);
            }
            counts[owner as usize] += 1;
        }
    }
    // v33 training uses the unrounded pooled states.
    let half = w.manifest["sharedEncoder"] != true;
    for (row, n) in out.chunks_exact_mut(width).zip(counts) {
        for a in row {
            *a /= n as f32;
            if half {
                *a = cached(*a);
            }
        }
    }
    out
}
