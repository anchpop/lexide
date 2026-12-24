//! Batch-one, time-major float32 inference. Dense and convolution kernels share
//! the runtime's packed GEMM. Constant projection weights are packed only once.
use super::Weights;
use crate::gemm::{B, gemm, pack_a, pack_b};

pub(super) fn add(x: &mut [f32], y: &[f32]) {
    assert_eq!(x.len(), y.len());
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}
pub(super) fn relu(x: &mut [f32]) {
    for a in x {
        *a = a.max(0.);
    }
}
pub(super) fn gelu(x: &mut [f32]) {
    for a in x {
        *a *= 0.5 * (1. + libm::erff(*a * std::f32::consts::FRAC_1_SQRT_2));
    }
}
pub(super) fn positioned(x: &mut [f32], d: usize) {
    for j in (0..d).step_by(2) {
        let rate = (j as f32 * (-10000f32.ln() / d as f32)).exp();
        for (i, row) in x.chunks_exact_mut(d).enumerate() {
            let (s, c) = (i as f32 * rate).sin_cos();
            row[j] += s;
            row[j + 1] += c;
        }
    }
}

pub(super) fn silu(x: &mut [f32]) {
    for a in x {
        *a /= 1. + (-*a).exp();
    }
}
/// Layer normalization without a learned gain or bias.
pub(super) fn standardize(x: &mut [f32], d: usize, eps: f32) {
    for row in x.chunks_exact_mut(d) {
        let mean = row.iter().sum::<f32>() / d as f32;
        let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / d as f32;
        let r = (var + eps).sqrt().recip();
        for a in row {
            *a = (*a - mean) * r;
        }
    }
}

impl Weights {
    pub(super) fn row(&self, name: &str, i: usize) -> &[f32] {
        let d = self.shape(name)[1];
        &self.get(name)[i * d..][..d]
    }
    /// Also handles a centered odd-width Conv1d with stride and dilation 1.
    pub(super) fn project(&self, name: &str, x: &[f32]) -> Vec<f32> {
        let weight = &self.tensors[&format!("{name}.weight")];
        let s = &weight.shape;
        let (n, d, kernel) = (s[0], s[1], s.get(2).copied().unwrap_or(1));
        let m = x.len() / d;
        assert_eq!(m * d, x.len());
        let k = d * kernel;
        let b = weight
            .packed
            .get_or_init(|| pack_b(k, n, |i, j| weight.data[j * k + i]));
        let a = pack_a(m, k, |i, j| {
            let t = (i + j % kernel).wrapping_sub(kernel / 2);
            if t < m { x[t * d + j / kernel] } else { 0. }
        });
        let mut y = vec![0.; m * n];
        gemm(m, n, k, &a, B::Packed(b), &mut y, n);
        if let Some(b) = self.tensors.get(&format!("{name}.bias")) {
            for row in y.chunks_exact_mut(n) {
                add(row, &b.data);
            }
        }
        y
    }
    pub(super) fn norm(&self, name: &str, x: &mut [f32], eps: f32) {
        let w = self.get(&format!("{name}.weight"));
        let b = self.get(&format!("{name}.bias"));
        standardize(x, w.len(), eps);
        for row in x.chunks_exact_mut(w.len()) {
            for ((a, w), b) in row.iter_mut().zip(w).zip(b) {
                *a = *a * w + b;
            }
        }
    }
    pub(super) fn normalized(&self, name: &str, x: &[f32]) -> Vec<f32> {
        let mut y = x.to_vec();
        self.norm(&format!("{name}.0"), &mut y, 1e-5);
        self.project(&format!("{name}.1"), &y)
    }
    pub(super) fn pre_block(&self, name: &str, x: &mut [f32], d: usize) {
        let qkv = self.normalized(&format!("{name}.qkv"), x);
        let a = attention(&qkv, d, 4);
        add(x, &self.project(&format!("{name}.out"), &a));
        let mut y = self.normalized(&format!("{name}.ff"), x);
        gelu(&mut y);
        add(x, &self.project(&format!("{name}.ff.3"), &y));
    }
    pub(super) fn post_block(&self, name: &str, x: &mut [f32], d: usize) {
        let qkv = self.project(&format!("{name}.qkv"), x);
        let a = attention(&qkv, d, 4);
        add(x, &self.project(&format!("{name}.proj"), &a));
        self.norm(&format!("{name}.norm1"), x, 1e-5);
        let mut y = self.project(&format!("{name}.ff.0"), x);
        relu(&mut y);
        add(x, &self.project(&format!("{name}.ff.2"), &y));
        self.norm(&format!("{name}.norm2"), x, 1e-5);
    }
}

/// No padding or causal mask in a single utterance. Tile query rows so the
/// frame corrector needs only O(time) scratch, even at the 3000-frame limit.
pub(super) fn attention(qkv: &[f32], d: usize, heads: usize) -> Vec<f32> {
    let n = qkv.len() / (3 * d);
    let h = d / heads;
    let scale = (h as f32).sqrt().recip();
    let mut out = vec![0.; n * d];
    for head in 0..heads {
        let offset = head * h;
        let k = pack_b(h, n, |a, b| qkv[b * 3 * d + d + offset + a]);
        let v = pack_b(n, h, |a, b| qkv[a * 3 * d + 2 * d + offset + b]);
        for start in (0..n).step_by(96) {
            let m = (n - start).min(96);
            let q = pack_a(m, h, |a, b| qkv[(start + a) * 3 * d + offset + b]);
            let mut scores = vec![0.; m * n];
            gemm(m, n, h, &q, B::Packed(&k), &mut scores, n);
            for row in scores.chunks_exact_mut(n) {
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.;
                for s in row.iter_mut() {
                    *s = ((*s - max) * scale).exp();
                    sum += *s;
                }
                for s in row {
                    *s /= sum;
                }
            }
            let p = pack_a(m, n, |a, b| scores[a * n + b]);
            gemm(
                m,
                h,
                n,
                &p,
                B::Packed(&v),
                &mut out[start * d + offset..],
                d,
            );
        }
    }
    out
}
