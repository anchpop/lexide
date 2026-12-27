//! C += A·B with A packed in MR-row panels and B in NR-column panels, the layout the microkernel streams. The
//! microkernel is written once on `Lanes`; each target picks the widest vectors it has and the tile that fills
//! its registers.

use crate::simd::Lanes;

/// Blocks of B are KC×NC (in L2) while each A panel's KC slice sits in L1.
const KC: usize = 256;
const NC: usize = 256;

/// The tile in rows of A by columns of B. On x86-64 it depends on whether the CPU has AVX2 and FMA, so packing
/// asks at run time.
#[derive(Clone, Copy)]
pub struct Tile {
    pub mr: usize,
    pub nr: usize,
}

// Keep the selected register tile identical for weight packing and blocked GEMM.
macro_rules! tile_kernel {
    ($vis:vis fn $name:ident($($arg:ident: $ty:ty),*) -> $ret:ty => $($kernel:ident)::+) => {
        $vis fn $name($($arg: $ty),*) -> $ret {
            #[cfg(target_arch = "x86_64")]
            if $crate::simd::avx() {
                #[target_feature(enable = "avx2,fma")]
                fn wide($($arg: $ty),*) -> $ret {
                    $($kernel)::+::<$crate::simd::F8, 6, 2, 16>($($arg),*)
                }
                // SAFETY: the CPU has AVX2 and FMA.
                return unsafe { wide($($arg),*) };
            }
            #[cfg(target_arch = "aarch64")]
            return $($kernel)::+::<$crate::simd::F4, 4, 4, 16>($($arg),*);
            #[cfg(not(target_arch = "aarch64"))]
            $($kernel)::+::<$crate::simd::F4, 4, 2, 8>($($arg),*)
        }
    }
}
fn shape<L: Lanes, const MR: usize, const V: usize, const NR: usize>() -> Tile {
    debug_assert_eq!(NR, V * L::N);
    Tile { mr: MR, nr: NR }
}
// Measured on convolution shapes. AVX2 (16 ymm): 6×16, 12 accumulators. NEON (32 registers): 4×16, the fastest on
// Apple M and Neoverse cores (LLVM stops keeping more than 16 accumulators in registers). SSE2 and simd128: 4×8.
tile_kernel!(pub fn tile() -> Tile => shape);

/// A as `[ceil(m/MR)][k][MR]`, zero-padded.
pub fn pack_a(m: usize, k: usize, at: impl Fn(usize, usize) -> f32) -> Vec<f32> {
    let mr = tile().mr;
    let mut out = Vec::with_capacity(m.div_ceil(mr) * k * mr);
    for p in (0..m).step_by(mr) {
        for c in 0..k {
            out.extend((p..p + mr).map(|r| if r < m { at(r, c) } else { 0.0 }));
        }
    }
    out
}

/// A whole k×n B as `[ceil(n/NR)][k][NR]`, zero-padded (for constant weights).
pub fn pack_b(k: usize, n: usize, at: impl Fn(usize, usize) -> f32) -> Vec<f32> {
    let nr = tile().nr;
    let mut out = Vec::with_capacity(n.div_ceil(nr) * k * nr);
    for q in (0..n).step_by(nr) {
        for r in 0..k {
            out.extend((q..q + nr).map(|c| if c < n { at(r, c) } else { 0.0 }));
        }
    }
    out
}

// `c[r * ldc + j] += sum_k A[r][k] * B[k][j]` for an m×n block of C, A and B packed for `tile()`.
tile_kernel!(pub fn gemm(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32], ldc: usize) -> () => blocked);

/// The blocked loop for a tile of MR rows by V vectors of L (NR = V * L::N columns).
#[inline(always)]
fn blocked<L: Lanes, const MR: usize, const V: usize, const NR: usize>(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    ldc: usize,
) {
    // Whole panels per block, so a block of prepacked B starts on a panel boundary.
    let nc = NC / NR * NR;
    for j0 in (0..n).step_by(nc) {
        let cols = nc.min(n - j0);
        for k0 in (0..k).step_by(KC) {
            let kc = KC.min(k - k0);
            // Where panel q's rows k0..k0+kc start, and the distance between panels.
            let (block, start, stride) = (&b[j0 * k..], k0 * NR, k * NR);
            for p in 0..m.div_ceil(MR) {
                let a = &a[(p * k + k0) * MR..][..kc * MR];
                let rows = MR.min(m - p * MR);
                for q in 0..cols.div_ceil(NR) {
                    let mut acc = [[0f32; NR]; MR];
                    micro::<L, MR, V, NR>(a, &block[q * stride + start..][..kc * NR], &mut acc);
                    let j = j0 + q * NR;
                    for (r, acc) in acc.iter().enumerate().take(rows) {
                        let row = &mut c[(p * MR + r) * ldc + j..];
                        for (x, &y) in row.iter_mut().zip(&acc[..NR.min(n - j)]) {
                            *x += y;
                        }
                    }
                }
            }
        }
    }
}

/// Overwrite up to MR output rows; A is always packed with MR rows, including padding.
#[inline(always)]
fn micro<L: Lanes, const MR: usize, const V: usize, const NR: usize>(
    a: &[f32],
    b: &[f32],
    acc: &mut [[f32; NR]],
) {
    let mut c = [[L::zero(); V]; MR];
    for (a, b) in a.chunks_exact(MR).zip(b.chunks_exact(NR)) {
        let bv: [L; V] = std::array::from_fn(|i| L::load(&b[i * L::N..]));
        for (a, c) in a.iter().zip(&mut c) {
            let x = L::broadcast(a);
            for (c, &b) in c.iter_mut().zip(&bv) {
                *c = x.mul_add(b, *c);
            }
        }
    }
    for (acc, c) in acc.iter_mut().zip(c) {
        for (i, c) in c.into_iter().enumerate() {
            c.store(&mut acc[i * L::N..]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::F4;

    #[test]
    fn matches_naive() {
        for (m, n, k) in [
            (1, 1, 1),
            (5, 17, 3),
            (9, 300, 70),
            (4, 8, 5000),
            (13, 600, 300),
        ] {
            let a: Vec<f32> = (0..m * k).map(|i| (i % 7) as f32 - 3.0).collect();
            let b: Vec<f32> = (0..k * n).map(|i| (i % 5) as f32 * 0.5).collect();
            let packed = pack_a(m, k, |r, c| a[r * k + c]);
            let whole = pack_b(k, n, |r, c| b[r * n + c]);
            let mut c = vec![1.0; m * n];
            gemm(m, n, k, &packed, &whole, &mut c, n);
            for r in 0..m {
                for j in 0..n {
                    let want: f32 = 1.0 + (0..k).map(|i| a[r * k + i] * b[i * n + j]).sum::<f32>();
                    assert!(
                        (c[r * n + j] - want).abs() <= 1e-3 * want.abs().max(1.0),
                        "{m}x{n}x{k} at {r},{j}"
                    );
                }
            }
        }
    }

    /// The baseline tile on x86-64, which AVX2 machines (like CI's) otherwise never run, and the NEON tile shape.
    #[test]
    fn baseline_tile_matches_naive() {
        let (m, n, k) = (7usize, 300, 300);
        let a: Vec<f32> = (0..m * k).map(|i| (i % 7) as f32 - 3.0).collect();
        let b: Vec<f32> = (0..k * n).map(|i| (i % 5) as f32 * 0.5).collect();
        let packed: Vec<f32> = (0..m.div_ceil(4))
            .flat_map(|p| (0..k).flat_map(move |c| (p * 4..p * 4 + 4).map(move |r| (r, c))))
            .map(|(r, c)| if r < m { a[r * k + c] } else { 0.0 })
            .collect();
        let panels = |nr: usize| -> Vec<f32> {
            (0..n.div_ceil(nr))
                .flat_map(|q| (0..k).flat_map(move |r| (q * nr..q * nr + nr).map(move |j| (r, j))))
                .map(|(r, j)| if j < n { b[r * n + j] } else { 0.0 })
                .collect()
        };
        let mut c = vec![0.0; m * n];
        blocked::<F4, 4, 2, 8>(m, n, k, &packed, &panels(8), &mut c, n);
        // And 12-wide panels, which don't divide the 256-column block.
        let packed: Vec<f32> = (0..m.div_ceil(8))
            .flat_map(|p| (0..k).flat_map(move |c| (p * 8..p * 8 + 8).map(move |r| (r, c))))
            .map(|(r, c)| if r < m { a[r * k + c] } else { 0.0 })
            .collect();
        let mut wide_c = vec![0.0; m * n];
        blocked::<F4, 8, 3, 12>(m, n, k, &packed, &panels(12), &mut wide_c, n);
        assert!(
            c.iter()
                .zip(&wide_c)
                .all(|(x, y)| (x - y).abs() <= 1e-3 * x.abs().max(1.0))
        );
        for r in 0..m {
            for j in 0..n {
                let want: f32 = (0..k).map(|i| a[r * k + i] * b[i * n + j]).sum();
                assert!(
                    (c[r * n + j] - want).abs() <= 1e-3 * want.abs().max(1.0),
                    "{r},{j}"
                );
            }
        }
    }
}
