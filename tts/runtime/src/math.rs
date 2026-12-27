//! GELU a vector at a time. LLVM won't vectorize the scalar form on wasm, so it's written on `Lanes`: `F8` on
//! x86-64 CPUs with AVX2, `F4` everywhere else.

use crate::simd::{F4, Lanes};

#[inline(always)]
fn s<V: Lanes>(x: f32) -> V {
    V::splat(x)
}

/// Applies `f` to every element, a vector at a time (the tail padded with zeros).
#[inline(always)]
fn each<V: Lanes>(x: &mut [f32], f: impl Fn(V) -> V) {
    let mut chunks = x.chunks_exact_mut(V::N);
    for c in &mut chunks {
        f(V::load(c)).store(c);
    }
    let tail = chunks.into_remainder();
    if !tail.is_empty() {
        let mut pad = [0f32; 8];
        pad[..tail.len()].copy_from_slice(tail);
        f(V::load(&pad)).store(&mut pad);
        tail.copy_from_slice(&pad[..tail.len()]);
    }
}

/// `each` with the widest vectors this CPU has; `$f` names a function generic over the vector.
macro_rules! wide {
    ($x:expr, $f:expr) => {{
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx() {
            #[target_feature(enable = "avx2,fma")]
            fn avx(x: &mut [f32]) {
                // A closure here inherits the target features, so the kernel inlines into AVX code.
                each::<crate::simd::F8>(x, |v| $f(v))
            }
            // SAFETY: the CPU has AVX2 and FMA.
            return unsafe { avx($x) };
        }
        each::<F4>($x, |v| $f(v))
    }};
}

pub fn gelu(x: &mut [f32]) {
    wide!(x, gelu_lanes)
}

#[inline(always)]
fn gelu_lanes<V: Lanes>(x: V) -> V {
    x.mul(s(0.5))
        .mul(s::<V>(1.).add(erf4(x.mul(s(std::f32::consts::FRAC_1_SQRT_2)))))
}

/// Rational approximation on [-4, 4] (beyond, erf rounds to ±1), as in Eigen and XNNPACK.
#[inline(always)]
fn erf4<V: Lanes>(v: V) -> V {
    let v = v.clamp(-4.0, 4.0);
    let x2 = v.mul(v);
    let mut p: V = s::<V>(-2.726_142_3e-10);
    for c in [
        2.770_681_4e-8,
        -2.101_024e-6,
        -5.692_506_4e-5,
        -7.349_906_3e-4,
        -2.954_600_1e-3,
        -1.609_603_3e-2,
    ] {
        p = p.mul(x2).add(s::<V>(c));
    }
    let mut q: V = s::<V>(-1.456_607_2e-5);
    for c in [
        -2.133_740_6e-4,
        -1.682_827e-3,
        -7.373_329_2e-3,
        -1.426_474e-2,
    ] {
        q = q.mul(x2).add(s::<V>(c));
    }
    v.mul(p).div(q)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both widths; AVX2 machines otherwise never run four lanes.
    #[test]
    fn gelu_matches_libm() {
        let xs: Vec<f32> = (-60003..60000).map(|i| i as f32 * 1e-4).collect();
        let (mut four, mut widest) = (xs.clone(), xs.clone());
        each::<F4>(&mut four, gelu_lanes);
        gelu(&mut widest);
        for ((&x, a), b) in xs.iter().zip(four).zip(widest) {
            let want = 0.5 * x * (1. + libm::erff(x * std::f32::consts::FRAC_1_SQRT_2));
            assert!((a - want).abs() < 2e-6 && (b - want).abs() < 2e-6, "{x}");
        }
    }
}
