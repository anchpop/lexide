//! The prosody and acoustic checkpoints have separate text encoders.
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

pub(super) fn text(w: &Weights, seq: &[[i64; 8]], words: &[String]) -> Vec<f32> {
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

/// Frozen v20 renderer encoder: rotary attention and depthwise FFN.
pub(super) fn encode(
    w: &Weights,
    prefix: &str,
    seq: &[[i64; 8]],
    _words: &[String],
    speaker: usize,
) -> Vec<f32> {
    const D: usize = 192;
    let mut x = embed(w, prefix, seq, D);
    let voice = w.row(&format!("{prefix}.voices.weight"), speaker);
    for row in x.chunks_exact_mut(D) {
        add(row, voice);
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
