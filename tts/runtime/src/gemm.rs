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

// Keep the selected register tile identical for weight packing, blocked GEMM and
// callers that feed one already-packed panel (the fused Wavehax projections).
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
pub(crate) use tile_kernel;

fn shape<L: Lanes, const MR: usize, const V: usize, const NR: usize>() -> Tile {
    debug_assert_eq!(NR, V * L::N);
    Tile { mr: MR, nr: NR }
}
// Measured with `tiles` below. AVX2 (16 ymm): 6×16, 12 accumulators. NEON (32 registers): 4×16, the fastest on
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

/// Row r of B as a shifted slice: `B[r][j] = src[j + offset]`, zero where that falls outside `src`. Convolutions
/// (stride 1, any dilation and padding) and plain row-major matrices all read this way.
pub type Row<'a> = &'a dyn Fn(usize) -> (&'a [f32], isize);

/// Rows `k0..k0+k`, columns `j0..j0+n` of B in panel layout, writing every element (zeros included).
#[inline(always)]
fn pack_rows<const NR: usize>(
    k0: usize,
    k: usize,
    j0: usize,
    n: usize,
    out: &mut Vec<f32>,
    row: Row,
) {
    out.resize(n.div_ceil(NR) * k * NR, 0.0);
    for r in 0..k {
        let (src, offset) = row(k0 + r);
        for q in 0..n.div_ceil(NR) {
            let dst = &mut out[(q * k + r) * NR..][..NR];
            let (start, cols) = (offset + (j0 + q * NR) as isize, NR.min(n - q * NR));
            if start >= 0 && start as usize + NR <= src.len() && cols == NR {
                dst.copy_from_slice(&src[start as usize..][..NR]);
            } else {
                for (c, d) in dst.iter_mut().enumerate() {
                    let i = start + c as isize;
                    *d = if c < cols && (0..src.len() as isize).contains(&i) {
                        src[i as usize]
                    } else {
                        0.0
                    };
                }
            }
        }
    }
}

pub enum B<'a> {
    /// The whole matrix from `pack_b` (constant weights).
    Packed(&'a [f32]),
    /// Packed block by block as needed (activations).
    Rows(Row<'a>),
}

// `c[r * ldc + j] += sum_k A[r][k] * B[k][j]` for an m×n block of C, A and B packed for `tile()`.
tile_kernel!(pub fn gemm(m: usize, n: usize, k: usize, a: &[f32], b: B, c: &mut [f32], ldc: usize) -> () => blocked);

/// The blocked loop for a tile of MR rows by V vectors of L (NR = V * L::N columns).
#[inline(always)]
fn blocked<L: Lanes, const MR: usize, const V: usize, const NR: usize>(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: B,
    c: &mut [f32],
    ldc: usize,
) {
    let mut buf = vec![];
    // Whole panels per block, so a block of prepacked B starts on a panel boundary.
    let nc = NC / NR * NR;
    for j0 in (0..n).step_by(nc) {
        let cols = nc.min(n - j0);
        for k0 in (0..k).step_by(KC) {
            let kc = KC.min(k - k0);
            // Where panel q's rows k0..k0+kc start, and the distance between panels.
            let (block, start, stride) = match b {
                B::Packed(all) => (&all[j0 * k..], k0 * NR, k * NR),
                B::Rows(row) => {
                    pack_rows::<NR>(k0, kc, j0, cols, &mut buf, row);
                    (&buf[..], 0, kc * NR)
                }
            };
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
pub(crate) fn micro<L: Lanes, const MR: usize, const V: usize, const NR: usize>(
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
    #[cfg(target_arch = "x86_64")]
    use crate::simd::avx;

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
            let row = |r: usize| (&b[r * n..][..n], 0);
            let whole = pack_b(k, n, |r, c| b[r * n + c]);
            for source in [B::Rows(&row), B::Packed(&whole)] {
                let mut c = vec![1.0; m * n];
                gemm(m, n, k, &packed, source, &mut c, n);
                for r in 0..m {
                    for j in 0..n {
                        let want: f32 =
                            1.0 + (0..k).map(|i| a[r * k + i] * b[i * n + j]).sum::<f32>();
                        assert!(
                            (c[r * n + j] - want).abs() <= 1e-3 * want.abs().max(1.0),
                            "{m}x{n}x{k} at {r},{j}"
                        );
                    }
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
        let row = |r: usize| (&b[r * n..][..n], 0);
        let mut c = vec![0.0; m * n];
        blocked::<F4, 4, 2, 8>(m, n, k, &packed, B::Rows(&row), &mut c, n);
        // And 12-wide panels, which don't divide the 256-column block, on prepacked B.
        let packed: Vec<f32> = (0..m.div_ceil(8))
            .flat_map(|p| (0..k).flat_map(move |c| (p * 8..p * 8 + 8).map(move |r| (r, c))))
            .map(|(r, c)| if r < m { a[r * k + c] } else { 0.0 })
            .collect();
        let wide: Vec<f32> = (0..n.div_ceil(12))
            .flat_map(|q| (0..k).flat_map(move |r| (q * 12..q * 12 + 12).map(move |j| (r, j))))
            .map(|(r, j)| if j < n { b[r * n + j] } else { 0.0 })
            .collect();
        let mut wide_c = vec![0.0; m * n];
        blocked::<F4, 8, 3, 12>(m, n, k, &packed, B::Packed(&wide), &mut wide_c, n);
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

    #[inline(always)]
    fn tile_speed<L: Lanes, const MR: usize, const V: usize, const NR: usize>() -> String {
        let mut out = String::new();
        for (m, n, k) in [
            (448usize, 521usize, 1344usize),
            (36, 8337, 396),
            (72, 2084, 504),
        ] {
            let a: Vec<f32> = (0..m.div_ceil(MR) * k * MR)
                .map(|i| (i % 7) as f32 * 1e-3)
                .collect();
            let b: Vec<f32> = (0..k * n).map(|i| (i % 5) as f32 * 1e-3).collect();
            let row = |r: usize| (&b[r * n..][..n], 0);
            let mut c = vec![0f32; m * n];
            let t = std::time::Instant::now();
            for _ in 0..5 {
                blocked::<L, MR, V, NR>(m, n, k, &a, B::Rows(&row), &mut c, n);
            }
            out += &format!(
                " {:5.1}",
                10.0 * (m * n * k) as f64 / t.elapsed().as_secs_f64() / 1e9
            );
        }
        out
    }

    /// GFLOP/s of candidate tiles on this machine (big, 36-channel and 72-channel conv shapes).
    #[test]
    #[ignore]
    fn tiles() {
        eprintln!("4x8   {}", tile_speed::<F4, 4, 2, 8>());
        eprintln!("8x8   {}", tile_speed::<F4, 8, 2, 8>());
        eprintln!("4x16  {}", tile_speed::<F4, 4, 4, 16>());
        eprintln!("6x16  {}", tile_speed::<F4, 6, 4, 16>());
        eprintln!("8x12  {}", tile_speed::<F4, 8, 3, 12>());
        eprintln!("12x8  {}", tile_speed::<F4, 12, 2, 8>());
        eprintln!("4x24  {}", tile_speed::<F4, 4, 6, 24>());
        #[cfg(target_arch = "x86_64")]
        if avx() {
            // SAFETY: the CPU has AVX2 and FMA.
            unsafe { avx_tiles() }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn avx_tiles() {
        use crate::simd::F8;
        eprintln!("avx 4x16  {}", tile_speed::<F8, 4, 2, 16>());
        eprintln!("avx 6x16  {}", tile_speed::<F8, 6, 2, 16>());
        eprintln!("avx 4x24  {}", tile_speed::<F8, 4, 3, 24>());
        eprintln!("avx 8x8   {}", tile_speed::<F8, 8, 1, 8>());
    }

    #[test]
    #[ignore]
    fn speed() {
        for (m, n, k) in [
            (448, 521, 1542),
            (36, 8337, 396),
            (64, 8337, 66),
            (521, 576, 192),
        ] {
            let a = pack_a(m, k, |r, c| (r + c) as f32 * 1e-3);
            let b: Vec<f32> = (0..k * n).map(|i| i as f32 * 1e-6).collect();
            let row = |r: usize| (&b[r * n..][..n], 0);
            let mut c = vec![0f32; m * n];
            let t = std::time::Instant::now();
            for _ in 0..5 {
                gemm(m, n, k, &a, B::Rows(&row), &mut c, n);
            }
            let s = t.elapsed().as_secs_f64() / 5.0;
            eprintln!(
                "{m}x{n}x{k}: {:.2} ms, {:.1} GFLOP/s",
                s * 1e3,
                2.0 * (m * n * k) as f64 / s / 1e9
            );
        }
    }
}
