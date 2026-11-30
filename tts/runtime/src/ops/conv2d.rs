use super::{Kernel, one};
use crate::{
    Tensor,
    gemm::{B, gemm, pack_a},
    proto::Node,
    simd::Lanes,
};

/// The two NCHW convolution shapes used by a spectral ConvNeXt block.
pub(super) fn prepare(
    node: &Node,
    c: &[Option<&Tensor>],
    weight: &Tensor,
) -> Result<Option<(Kernel, bool)>, String> {
    if !matches!(node.ints("strides"), None | Some([1, 1]))
        || !matches!(node.ints("dilations"), None | Some([1, 1]))
        || node.str("auto_pad", "NOTSET") != "NOTSET"
    {
        return Err("2-D Conv requires unit stride/dilation and explicit padding".into());
    }
    let [cout, cin, kh, kw] = weight.shape[..] else {
        unreachable!()
    };
    let groups = node.int("group", 1) as usize;
    let bias = c.get(2).and_then(|v| *v).map(Tensor::f32);
    if c.get(2).is_some_and(Option::is_none) && node.inputs.get(2).is_some_and(|s| !s.is_empty()) {
        return Err("Conv bias must be constant".into());
    }
    let bias = bias.map_or_else(|| vec![0.; cout], |v| v.to_vec());
    if bias.len() != cout {
        return Err("Conv bias must have one value per output channel".into());
    }
    let w = weight.f32();
    let pads = node.ints("pads").unwrap_or(&[0; 4]);
    if (kh, kw) == (1, 1) && pads == [0; 4] && groups > 0 && cout % groups == 0 {
        let rows = cout / groups;
        let packed: Vec<_> = w
            .chunks_exact(rows * cin)
            .map(|group| pack_a(rows, cin, |o, i| group[o * cin + i]))
            .collect();
        return Ok(Some((
            one(move |a| {
                let x = a.get(0);
                let [batch, channels, h, t] = x.shape[..] else {
                    panic!("expected NCHW")
                };
                assert_eq!(channels, cin * groups);
                let plane = h * t;
                let mut out = vec![0.; batch * cout * plane];
                for (src, dst) in x
                    .f32()
                    .chunks_exact(channels * plane)
                    .zip(out.chunks_exact_mut(cout * plane))
                {
                    for (row, &b) in dst.chunks_exact_mut(plane).zip(&bias) {
                        row.fill(b);
                    }
                    for ((src, dst), weights) in src
                        .chunks_exact(cin * plane)
                        .zip(dst.chunks_exact_mut(rows * plane))
                        .zip(&packed)
                    {
                        gemm(
                            rows,
                            plane,
                            cin,
                            weights,
                            B::Rows(&|i| (&src[i * plane..][..plane], 0)),
                            dst,
                            plane,
                        );
                    }
                }
                Tensor::new(vec![batch, cout, h, t], out)
            }),
            true,
        )));
    }
    if cin != 1
        || cout != groups
        || kh != kw
        || !matches!(kh, 3 | 7)
        || !(pads == [0; 4] || pads == [(kh / 2) as i64; 4])
    {
        return Err(format!(
            "unsupported 2-D Conv weights {:?}, groups {groups}, pads {pads:?}",
            weight.shape
        ));
    }
    let conv = Depthwise {
        padded: node.op != "Conv" || pads != [0; 4],
        reflect: node.op == "ReflectDepthwise7",
        weights: w.to_vec(),
        bias,
    };
    let kernel = if kh == 3 {
        one(move |a| conv.run::<3>(a.get(0)))
    } else {
        one(move |a| conv.run::<7>(a.get(0)))
    };
    Ok(Some((kernel, true)))
}

struct Depthwise {
    padded: bool,
    reflect: bool,
    weights: Vec<f32>,
    bias: Vec<f32>,
}

impl Depthwise {
    fn run<const K: usize>(&self, x: &Tensor) -> Tensor {
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx() {
            #[target_feature(enable = "avx2,fma")]
            fn avx<const K: usize>(conv: &Depthwise, x: &Tensor) -> Tensor {
                conv.channels::<crate::simd::F8, K>(x)
            }
            // SAFETY: this CPU supports AVX2 and FMA.
            return unsafe { avx::<K>(self, x) };
        }
        self.channels::<crate::simd::F4, K>(x)
    }

    #[inline(always)]
    fn channels<L: Lanes, const K: usize>(&self, x: &Tensor) -> Tensor {
        let [batch, channels, h, t] = x.shape[..] else {
            panic!("expected NCHW")
        };
        assert_eq!(channels, self.bias.len());
        let halo = if self.padded { K / 2 } else { 0 };
        let pitch = t + 2 * halo;
        let (oh, ot) = (h + 2 * halo + 1 - K, pitch + 1 - K);
        let mut out = vec![0.; batch * channels * oh * ot];
        if out.is_empty() {
            return Tensor::new(vec![batch, channels, oh, ot], out);
        }
        // One channel of horizontal halos at a time. Vertical padding only selects rows.
        let mut scratch = vec![0.; if self.padded { h * pitch } else { 0 }];
        let mirror = |i: isize, n: usize| {
            if n == 1 {
                return 0;
            }
            let period = 2 * (n - 1);
            let j = i.rem_euclid(period as isize) as usize;
            j.min(period - j)
        };
        let edges: Vec<(usize, usize)> = (0..halo)
            .map(|j| {
                (
                    mirror(j as isize - halo as isize, t),
                    mirror((t + j) as isize, t),
                )
            })
            .collect();
        let rows: Vec<_> = (0..h + 2 * halo)
            .map(|r| {
                let i = r as isize - halo as isize;
                if (0..h as isize).contains(&i) {
                    Some(i as usize)
                } else if self.reflect {
                    Some(mirror(i, h))
                } else {
                    None
                }
            })
            .collect();
        for (c, dst) in out.chunks_exact_mut(oh * ot).enumerate() {
            let src = &x.f32()[c * h * t..][..h * t];
            let plane = if self.padded {
                for (input, row) in src.chunks_exact(t).zip(scratch.chunks_exact_mut(pitch)) {
                    row[halo..halo + t].copy_from_slice(input);
                    if self.reflect {
                        for (j, &(left, right)) in edges.iter().enumerate() {
                            row[j] = input[left];
                            row[halo + t + j] = input[right];
                        }
                    }
                }
                &scratch[..]
            } else {
                src
            };
            let weights = &self.weights[(c % channels) * K * K..][..K * K];
            channel::<L, K>(
                dst,
                plane,
                &rows,
                pitch,
                ot,
                weights,
                self.bias[c % channels],
            );
        }
        Tensor::new(vec![batch, channels, oh, ot], out)
    }
}

/// Compute adjacent time positions in parallel.
#[inline(always)]
fn channel<L: Lanes, const K: usize>(
    dst: &mut [f32],
    plane: &[f32],
    rows: &[Option<usize>],
    pitch: usize,
    ot: usize,
    weights: &[f32],
    bias: f32,
) {
    for (r, y) in dst.chunks_exact_mut(ot).enumerate() {
        y.fill(bias);
        for (&row, w) in rows[r..r + K].iter().zip(weights.chunks_exact(K)) {
            let Some(row) = row else { continue };
            let src = &plane[row * pitch..][..pitch];
            let taps: [L; K] = std::array::from_fn(|i| L::broadcast(&w[i]));
            let mut chunks = y.chunks_exact_mut(L::N);
            for (i, chunk) in chunks.by_ref().enumerate() {
                let x = &src[i * L::N..][..L::N + K - 1];
                let mut acc = L::load(chunk);
                for (k, tap) in taps.iter().enumerate() {
                    acc = tap.mul_add(L::load(&x[k..]), acc);
                }
                acc.store(chunk);
            }
            let tail = chunks.into_remainder();
            for (v, x) in tail
                .iter_mut()
                .zip(src[ot - ot % L::N..].array_windows::<K>())
            {
                for k in 0..K {
                    *v += w[k] * x[k];
                }
            }
        }
    }
}
