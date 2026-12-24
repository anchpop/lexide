//! BERT-Tiny last hidden state, mean-pooled over each word's pieces.
use super::{Input, Weights, nn::*};

// The training cache stored pooled features in IEEE binary16. Round once,
// including subnormals, before projecting into the two prosody networks.
fn cached(x: f32) -> f32 {
    let exponent = ((x.to_bits() >> 23) & 255) as i32 - 127;
    let unit = f32::from_bits(((exponent.max(-14) - 10 + 127) as u32) << 23);
    (x / unit).round_ties_even() * unit
}

pub(super) fn features(w: &Weights, input: &Input) -> Vec<f32> {
    const D: usize = 128;
    let n = input.piece_ids.len();
    let mut x = Vec::with_capacity(n * D);
    for (i, &id) in input.piece_ids.iter().enumerate() {
        x.extend_from_slice(w.row("bert.embeddings.word_embeddings.weight", id));
        add(
            &mut x[i * D..],
            w.row("bert.embeddings.token_type_embeddings.weight", 0),
        );
        add(
            &mut x[i * D..],
            w.row("bert.embeddings.position_embeddings.weight", i),
        );
    }
    w.norm("bert.embeddings.LayerNorm", &mut x, 1e-12);
    for i in 0..2 {
        let p = format!("bert.encoder.layer.{i}");
        let mut qkv = vec![0.; n * 3 * D];
        for (idx, key) in ["query", "key", "value"].iter().enumerate() {
            let y = w.project(&format!("{p}.attention.self.{key}"), &x);
            for (row, src) in qkv.chunks_exact_mut(3 * D).zip(y.chunks_exact(D)) {
                row[idx * D..][..D].copy_from_slice(src);
            }
        }
        let a = attention(&qkv, D, 2);
        add(
            &mut x,
            &w.project(&format!("{p}.attention.output.dense"), &a),
        );
        w.norm(&format!("{p}.attention.output.LayerNorm"), &mut x, 1e-12);
        let mut y = w.project(&format!("{p}.intermediate.dense"), &x);
        gelu(&mut y);
        add(&mut x, &w.project(&format!("{p}.output.dense"), &y));
        w.norm(&format!("{p}.output.LayerNorm"), &mut x, 1e-12);
    }
    let mut out = vec![0.; input.words.len() * D];
    let mut counts = vec![0usize; input.words.len()];
    for (&i, row) in input.piece_owners.iter().zip(x.chunks_exact(D)) {
        if i >= 0 {
            add(&mut out[i as usize * D..][..D], row);
            counts[i as usize] += 1;
        }
    }
    // v33 training uses the unrounded pooled states.
    let half = w.manifest["sharedEncoder"] != true;
    for (row, n) in out.chunks_exact_mut(D).zip(counts) {
        for a in row {
            *a /= n as f32;
            if half {
                *a = cached(*a);
            }
        }
    }
    out
}
