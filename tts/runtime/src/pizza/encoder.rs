//! Shared speech encoder in v33; separate acoustic encoder only in v32.
use super::{Weights, nn::*};

fn embed(w: &Weights, prefix: &str, seq: &[[i64; 8]], d: usize) -> Vec<f32> {
    let mut x = vec![0.; seq.len() * d];
    for (col, key) in [
        (2, "stress"),
        (3, "tone"),
        (4, "accent"),
        (5, "pos"),
        (6, "rarity"),
        (7, "boundary"),
        (0, "tokens"),
    ] {
        let key = format!("{prefix}.{key}.weight");
        for (row, t) in x.chunks_exact_mut(d).zip(seq) {
            add(row, w.row(&key, t[col] as usize));
        }
    }
    x
}

pub(super) fn text(w: &Weights, seq: &[[i64; 8]], words: &[String], features: &[f32]) -> Vec<f32> {
    // Convolve each word separately to avoid bleeding across word edges.
    let mut states = vec![0.; 128 * words.len()];
    for (word, state) in words.iter().zip(states.chunks_exact_mut(128)) {
        if word.is_empty() {
            continue;
        }
        let mut bytes = Vec::new();
        for byte in word.bytes().take(32) {
            bytes.extend_from_slice(w.row("encoder.byte.weight", byte as usize + 1));
        }
        let spelling = w.project("encoder.spelling", &bytes);
        for pos in spelling.chunks_exact(128) {
            for (a, &b) in state.iter_mut().zip(pos) {
                *a = f32::max(*a, b);
            }
        }
    }
    // New public encoders share the same pooled BERT output as the prior.
    // The original v32 encoders have neither projection.
    if w.tensors.contains_key("encoder.tiny.weight") {
        add(&mut states, &w.project("encoder.tiny", features));
    }
    positioned(&mut states, 128);
    // Match the original attention mask: preserve absolute positions, but
    // exclude unknown spellings from attention and leave their states zero.
    let mut known = Vec::new();
    for (word, row) in words.iter().zip(states.chunks_exact(128)) {
        if !word.is_empty() {
            known.extend_from_slice(row);
        }
    }
    if !known.is_empty() {
        w.post_block("encoder.word_block", &mut known, 128);
    }
    let mut known = known.chunks_exact(128);
    for (word, row) in words.iter().zip(states.chunks_exact_mut(128)) {
        if word.is_empty() {
            row.fill(0.);
        } else {
            row.copy_from_slice(known.next().unwrap());
        }
    }
    let fused = w.project("encoder.fuse", &states);
    let mut x = embed(w, "encoder", seq, 256);
    for (row, t) in x.chunks_exact_mut(256).zip(seq) {
        if t[1] >= 0 {
            add(row, &fused[t[1] as usize * 256..][..256]);
        }
    }
    positioned(&mut x, 256);
    for _ in 0..3 {
        w.post_block("encoder.a", &mut x, 256);
        w.post_block("encoder.b", &mut x, 256);
    }
    let mut h = w.project("encoder.acoustic", &x);
    for i in 0..4 {
        let mut y = w.project(&format!("encoder.convs.{i}.0"), &h);
        relu(&mut y);
        add(&mut h, &w.project(&format!("encoder.convs.{i}.1"), &y));
        relu(&mut h);
    }
    h
}

/// v20 renderer encoder: rotary attention and depthwise FFN.
pub(super) fn encode(
    w: &Weights,
    prefix: &str,
    seq: &[[i64; 8]],
    features: &[f32],
    speaker: usize,
) -> Vec<f32> {
    const D: usize = 192;
    let mut x = embed(w, prefix, seq, D);
    let voice = w.row(&format!("{prefix}.voices.weight"), speaker);
    for row in x.chunks_exact_mut(D) {
        add(row, voice);
    }
    // Use the raw word index, not the prosody pooling owner: BOS and
    // punctuation have no word and must not inherit a neighbor's features.
    if w.tensors.contains_key(&format!("{prefix}.tiny.weight")) {
        let words = w.project(&format!("{prefix}.tiny"), features);
        for (row, token) in x.chunks_exact_mut(D).zip(seq) {
            if let Ok(index) = usize::try_from(token[1]) {
                add(row, &words[index * D..][..D]);
            }
        }
    }
    for i in 0..4 {
        let p = format!("{prefix}.encoder.blocks.{i}");
        let mut y = x.clone();
        w.norm(&format!("{p}.norm1"), &mut y, 1e-5);
        let mut qkv = w.project(&format!("{p}.attention.qkv"), &y);
        for j in (0..48).step_by(2) {
            let rate = 10000f32.powf(j as f32 / 48.).recip();
            for (t, row) in qkv.chunks_exact_mut(3 * D).enumerate() {
                let (s, c) = (rate * t as f32).sin_cos();
                for head in row[..2 * D].chunks_exact_mut(48) {
                    let (a, b) = (head[j], head[j + 1]);
                    head[j] = a * c - b * s;
                    head[j + 1] = a * s + b * c;
                }
            }
        }
        add(
            &mut x,
            &w.project(&format!("{p}.attention.out"), &attention(&qkv, D, 4)),
        );
        y.copy_from_slice(&x);
        w.norm(&format!("{p}.norm2"), &mut y, 1e-5);
        let kernel = w.get(&format!("{p}.depthwise.weight"));
        let bias = w.get(&format!("{p}.depthwise.bias"));
        let mut z = bias.repeat(seq.len());
        for (t, row) in z.chunks_exact_mut(D).enumerate() {
            for j in 0..7 {
                let src = (t + j).wrapping_sub(3);
                if src < seq.len() {
                    for k in 0..D {
                        row[k] += y[src * D + k] * kernel[k * 7 + j];
                    }
                }
            }
        }
        let mut z = w.project(&format!("{p}.expand"), &z);
        gelu(&mut z);
        add(&mut x, &w.project(&format!("{p}.project"), &z));
    }
    w.norm(&format!("{prefix}.encoder.norm"), &mut x, 1e-5);
    x
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pizza::Weight;

    #[test]
    #[ignore = "requires original v32 weights"]
    fn optional_word_projections() {
        let bytes = std::fs::read(std::env::var("PIZZA_WEIGHTS").unwrap()).unwrap();
        let mut w = Weights::load(&bytes).unwrap();
        // Word 0 has no spelling, word 1 has two phones, punctuation is unowned.
        let mut seq = [[1; 8]; 4];
        seq[0][1] = -1;
        seq[1][1] = 0;
        let words = [String::new(), "go".into()];
        let run = |w: &Weights, features: &[f32]| {
            (
                text(w, &seq, &words, features),
                encode(w, "render", &seq, features, 0),
            )
        };
        let mut features = [0.; 256];
        let original = run(&w, &features);
        for (key, width) in [("encoder.tiny.weight", 128), ("render.tiny.weight", 192)] {
            let mut data = vec![0.; width * 128];
            data[0] = 1.;
            w.tensors.insert(
                key.into(),
                Weight {
                    shape: vec![width, 128],
                    data,
                    packed: Default::default(),
                },
            );
        }
        assert_eq!(original, run(&w, &features));
        features[0] = 1.;
        let unknown = run(&w, &features);
        assert_eq!(original.0, unknown.0);
        assert_ne!(original.1, unknown.1);
        features[128] = 1.;
        let both = run(&w, &features);
        assert_ne!(unknown.0, both.0);
        assert_ne!(unknown.1, both.1);
    }
}
