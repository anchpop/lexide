//! Fixed-width ConvNeXt pointwise path. Both projections use the same
//! [channel][spatial lane] register-panel layout, including partial end tiles.
use super::{Args, Kernel, one};
use crate::simd::Lanes;
use crate::{Tensor, gemm, math, proto::Node};
struct Projection {
    packed: Vec<f32>,
    bias: Vec<f32>,
}

impl Projection {
    fn new(w: &Tensor, b: &Tensor) -> Self {
        let (m, k) = (w.shape[0], w.shape[1]);
        Self {
            packed: gemm::pack_a(m, k, |r, c| w.f32()[r * k + c]),
            bias: b.f32().to_vec(),
        }
    }

    // micro overwrites its accumulator. Scratch is reused across spatial tiles.
    #[inline(always)]
    fn run<L: Lanes, const MR: usize, const V: usize, const W: usize>(
        &self,
        input: &[[f32; W]],
        out: &mut [[f32; W]],
    ) {
        let panel = MR * input.len();
        for ((weights, rows), bias) in self
            .packed
            .chunks_exact(panel)
            .zip(out.chunks_mut(MR))
            .zip(self.bias.chunks(MR))
        {
            gemm::micro::<L, MR, V, W>(weights, input.as_flattened(), rows);
            for (row, b) in rows.iter_mut().zip(bias) {
                for x in row {
                    *x += b;
                }
            }
        }
    }
}
struct Block {
    gain: Vec<f32>,
    bias: Vec<f32>,
    gamma: Vec<f32>,
    expand: Projection,
    contract: Projection,
    eps: f32,
    relu: bool,
}
pub(super) fn prepare(n: &Node, c: &[Option<&Tensor>]) -> Kernel {
    let t = |i: usize| c[i].unwrap();
    let b = Block {
        gain: t(2).f32().into(),
        bias: t(3).f32().into(),
        expand: Projection::new(t(4), t(5)),
        contract: Projection::new(t(6), t(7)),
        gamma: t(8).f32().into(),
        eps: n.float("epsilon", 1e-6),
        relu: n.int("relu", 0) != 0,
    };
    one(move |a| run(&b, a))
}

/// Chunk totals in f64 keep long utterances from losing precision in the global norm.
pub(super) fn moments(x: &[f32]) -> (f32, f32) {
    let mean_of = |f: &dyn Fn(&[f32]) -> f32| {
        (x.chunks(1024).map(|part| f(part) as f64).sum::<f64>() / x.len() as f64) as f32
    };
    let mean = mean_of(&math::sum);
    let var = mean_of(&|part| {
        let mut sums = [0.; 8];
        for row in part.chunks(8) {
            for (sum, v) in sums.iter_mut().zip(row) {
                *sum += (*v - mean) * (*v - mean);
            }
        }
        sums.iter().sum()
    });
    (mean, var)
}
gemm::tile_kernel!(fn run(block: &Block, args: Args) -> Tensor => Block::tiles);

impl Block {
    #[inline(always)]
    fn tiles<L: Lanes, const MR: usize, const V: usize, const W: usize>(
        &self,
        mut a: Args,
    ) -> Tensor {
        let skip = a.take(1);
        let x = a.get(0);
        assert_eq!(x.shape, skip.shape);
        let plane = x.shape[2] * x.shape[3];
        let mut out = skip.into_vec::<f32>();
        for (batch, source) in x.f32().chunks_exact(32 * plane).enumerate() {
            let (mean, var) = moments(source);
            let inv = (var + self.eps).sqrt().recip();
            let gains: [f32; 32] = std::array::from_fn(|i| self.gain[i] * inv);
            let mut hidden = [[0.; W]; 64];
            let mut tile = [[0.; W]; 32];
            for j in (0..plane).step_by(W) {
                let n = W.min(plane - j);
                for (c, row) in tile.iter_mut().enumerate() {
                    let src = &source[c * plane + j..][..n];
                    for (v, &x) in row.iter_mut().zip(src) {
                        *v = (x - mean) * gains[c] + self.bias[c];
                    }
                }
                self.expand.run::<L, MR, V, W>(&tile, &mut hidden);
                if self.relu {
                    math::relu(hidden.as_flattened_mut());
                } else {
                    math::gelu(hidden.as_flattened_mut());
                }
                self.contract.run::<L, MR, V, W>(&hidden, &mut tile);
                for (c, row) in tile.iter().enumerate() {
                    let off = (batch * 32 + c) * plane + j;
                    for (v, &y) in out[off..][..n].iter_mut().zip(row) {
                        *v += self.gamma[c] * y;
                    }
                }
            }
        }
        Tensor::new(x.shape.clone(), out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Force the portable kernel even on an AVX machine. The same scratch holds
    // both spatial tiles; accumulating the second projection would produce 4.
    #[test]
    fn projection_overwrites_reused_tiles() {
        let projection = Projection {
            packed: (0..16).map(|i| f32::from(i / 4 == i % 4)).collect(),
            bias: vec![0.; 4],
        };
        let mut out = [[f32::NAN; 8]; 4];
        for _ in 0..2 {
            projection.run::<crate::simd::F4, 4, 2, 8>(&[[2.; 8]; 4], &mut out);
            assert_eq!(out, [[2.; 8]; 4]);
        }
    }
}
