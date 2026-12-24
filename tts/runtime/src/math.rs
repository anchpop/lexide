//! Transcendentals over slices, a vector at a time, for the activations on long renderer tensors. LLVM won't
//! vectorize the scalar forms on wasm (and SSE2 lacks a vector round), so they're written on `Lanes`: `F8` on
//! x86-64 CPUs with AVX2, `F4` everywhere else. Each stays within a few ulp of libm over the ranges the graphs
//! produce; trig hands huge arguments to libm.

use std::f32::consts::{FRAC_2_PI, LOG2_E};

use crate::simd::{F4, Lanes};

#[inline(always)]
fn s<V: Lanes>(x: f32) -> V {
    V::splat(x)
}

#[inline(always)]
fn int<V: Lanes>(i: i32) -> V {
    V::int(i)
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

/// Adding 1.5 * 2^23 rounds to the nearest integer (ties to even) and leaves it in the low mantissa bits.
const ROUND: f32 = 12_582_912.0;

/// exp(x), saturating to inf above the f32 range and flushing to the smallest normal below it.
#[inline(always)]
fn exp4<V: Lanes>(x: V) -> V {
    let x = x.clamp(-87.3, 89.0);
    let t = x.mul(s(LOG2_E)).add(s(ROUND));
    let n = t.sub(s(ROUND));
    // Cody-Waite split of ln 2, then a degree-6 polynomial on |r| <= ln2/2.
    let r = x
        .sub(n.mul(s::<V>(0.693_145_75)))
        .sub(n.mul(s::<V>(1.428_606_8e-6)));
    let mut p: V = s::<V>(0.001_394_4);
    for c in [0.008_333_45, 0.041_666_42, 0.166_666_67, 0.5, 1.0, 1.0] {
        p = p.mul(r).add(s::<V>(c));
    }
    // 2^k in two factors, so k = 128 still scales a p below 1 to a finite result (and anything larger to inf).
    let k = t.isub(int(ROUND.to_bits() as i32));
    let half = k.sar(1);
    let scale = |k: V| k.iadd(int(127)).shl(23);
    p.mul(scale(half)).mul(scale(k.isub(half)))
}

/// sin(x + shift * pi/2) for |x| up to `TRIG_LIMIT`.
#[inline(always)]
fn sin4<V: Lanes>(x: V, shift: i32) -> V {
    let t = x.mul(s(FRAC_2_PI)).add(s(ROUND));
    let j = t.sub(s(ROUND));
    let r = x
        .sub(j.mul(s::<V>(1.570_312_5)))
        .sub(j.mul(s::<V>(4.837_513e-4)))
        .sub(j.mul(s::<V>(7.549_789_4e-8)));
    let q = t.iadd(int(shift));
    let r2 = r.mul(r);
    let sp: V = s::<V>(-1.666_665_5e-1)
        .add(r2.mul(s::<V>(8.332_161e-3).add(r2.mul(s::<V>(-1.951_529_6e-4)))));
    let sin = r.add(r.mul(r2).mul(sp));
    let cp: V = s::<V>(4.166_664_6e-2)
        .add(r2.mul(s::<V>(-1.388_731_6e-3).add(r2.mul(s::<V>(2.443_315_7e-5)))));
    let cos = s::<V>(1.0).sub(s::<V>(0.5).mul(r2)).add(r2.mul(r2).mul(cp));
    // Odd quadrants take the cosine (mask all ones when q is even), quadrants 2 and 3 flip the sign.
    let even = q.and(int(1)).isub(int(1));
    let v = cos.xor(sin.xor(cos).and(even));
    v.xor(q.and(int(2)).shl(30))
}

pub fn gelu(x: &mut [f32]) {
    wide!(x, gelu_lanes)
}

#[inline(always)]
fn gelu_lanes<V: Lanes>(x: V) -> V {
    x.mul(s(0.5))
        .mul(s::<V>(1.).add(erf4(x.mul(s(std::f32::consts::FRAC_1_SQRT_2)))))
}

#[inline(always)]
fn relu_lanes<V: Lanes>(x: V) -> V {
    x.clamp(0., f32::INFINITY)
}

pub fn relu(x: &mut [f32]) {
    wide!(x, relu_lanes)
}

pub fn exp(x: &mut [f32]) {
    wide!(x, exp4)
}

#[inline(always)]
fn sigmoid4<V: Lanes>(v: V) -> V {
    s::<V>(1.0).div(s::<V>(1.0).add(exp4(s::<V>(0.0).sub(v))))
}

pub fn sigmoid(x: &mut [f32]) {
    wide!(x, sigmoid4)
}

/// tanh(|x|) = (1 - e) / (1 + e) with e = exp(-2|x|), sign restored; a series near zero, where that loses
/// relative accuracy.
pub fn tanh(x: &mut [f32]) {
    wide!(x, tanh4)
}

#[inline(always)]
fn tanh4<V: Lanes>(v: V) -> V {
    {
        let sign = v.and(int(i32::MIN));
        let a = v.xor(sign);
        let e = exp4(s::<V>(-2.0).mul(a));
        let t = s::<V>(1.0).sub(e).div(s::<V>(1.0).add(e)).xor(sign);
        let x2 = v.mul(v);
        let small = v.mul(
            s::<V>(1.0).add(
                x2.mul(
                    s::<V>(-0.333_333_34)
                        .add(x2.mul(s::<V>(0.133_333_33).add(x2.mul(s::<V>(-0.053_968_25))))),
                ),
            ),
        );
        // |x| < 0.0625: all ones from the sign bit of x^2 - 0.0625^2.
        let near = x2.sub(s::<V>(0.003_906_25)).sar(31);
        t.xor(t.xor(small).and(near))
    }
}

/// Rational approximation on [-4, 4] (beyond, erf rounds to ±1), as in Eigen and XNNPACK.
pub fn erf(x: &mut [f32]) {
    wide!(x, erf4)
}

#[inline(always)]
fn erf4<V: Lanes>(v: V) -> V {
    {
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
}

#[inline(always)]
fn sin0<V: Lanes>(v: V) -> V {
    sin4(v, 0)
}

#[inline(always)]
fn cos0<V: Lanes>(v: V) -> V {
    sin4(v, 1)
}

/// Beyond this the three-part pi/2 reduction loses accuracy; libm handles those (rare) inputs.
const TRIG_LIMIT: f32 = 8192.0;

pub fn sin(x: &mut [f32]) {
    trig(x, |x| wide!(x, sin0), libm::sinf)
}

pub fn cos(x: &mut [f32]) {
    trig(x, |x| wide!(x, cos0), libm::cosf)
}

fn trig(x: &mut [f32], fast: fn(&mut [f32]), exact: fn(f32) -> f32) {
    let beyond = |v: f32| v.is_nan() || v.abs() > TRIG_LIMIT;
    // A fold rather than any(): branch-free, so it vectorizes.
    let big = x.iter().fold(false, |b, &v| b | beyond(v));
    let original = if big { x.to_vec() } else { vec![] };
    fast(x);
    for (v, &o) in x.iter_mut().zip(&original) {
        if beyond(o) {
            *v = exact(o);
        }
    }
}

/// Sum with eight independent lanes so it vectorizes.
pub fn sum(x: &[f32]) -> f32 {
    let mut lanes = [0.0; 8];
    let chunks = x.chunks_exact(8);
    let tail: f32 = chunks.remainder().iter().sum();
    for c in chunks {
        for i in 0..8 {
            lanes[i] += c[i];
        }
    }
    lanes.iter().sum::<f32>() + tail
}

#[cfg(test)]
mod tests {
    fn ulps(a: f32, b: f32) -> f32 {
        (a - b).abs() / (b.abs().max(f32::MIN_POSITIVE) * f32::EPSILON)
    }

    fn apply(f: fn(&mut [f32]), xs: &[f32]) -> Vec<f32> {
        let mut v = xs.to_vec();
        f(&mut v);
        v
    }

    /// The four-lane kernels, which AVX2 machines otherwise never run, against the wide ones.
    #[test]
    fn four_lanes_match_wide() {
        use super::{F4, each};
        let xs: Vec<f32> = (-30000..30000).map(|i| i as f32 * 0.0029).collect();
        let narrow = |f: fn(F4) -> F4| {
            let mut v = xs.clone();
            each::<F4>(&mut v, f);
            v
        };
        type Kernels = (fn(F4) -> F4, fn(&mut [f32]));
        let pairs: [Kernels; 5] = [
            (super::exp4, super::exp),
            (super::sin0, |x| {
                super::trig(x, |x| super::each::<F4>(x, super::sin0), libm::sinf)
            }),
            (super::tanh4, super::tanh),
            (super::sigmoid4, super::sigmoid),
            (super::erf4, super::erf),
        ];
        for (four, wide) in pairs {
            for (a, b) in narrow(four).iter().zip(apply(wide, &xs)) {
                assert!(
                    (a - b).abs() <= 4.0 * f32::EPSILON * b.abs().max(1e-30) || a == &b,
                    "{a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn exp_matches_libm() {
        // Down to -87, where results are still normal floats.
        let xs: Vec<f32> = (-19300..19700).map(|i| i as f32 * 0.0045).collect();
        let worst = apply(super::exp, &xs)
            .iter()
            .zip(&xs)
            .map(|(&y, &x)| ulps(y, libm::expf(x)))
            .fold(0f32, f32::max);
        assert!(worst < 3.0, "{worst} ulp");
        let edge = apply(super::exp, &[-200.0, 100.0, f32::NAN]);
        assert!(edge[0] < 1.3e-38 && edge[1] == f32::INFINITY && edge[2].is_nan());
    }

    #[test]
    fn erf_matches_libm() {
        let xs: Vec<f32> = (-60000..60000).map(|i| i as f32 * 1e-4).collect();
        for (y, x) in apply(super::erf, &xs).iter().zip(&xs) {
            assert!(ulps(*y, libm::erff(*x)) < 4.0 || *x == 0.0, "erf {x}");
        }
    }

    #[test]
    fn trig_matches_libm() {
        let xs: Vec<f32> = (-100000..100000)
            .map(|i| i as f32 * 0.0813)
            .chain([1e5, -3e6, f32::NAN])
            .collect();
        let (s, c) = (apply(super::sin, &xs), apply(super::cos, &xs));
        for (i, &x) in xs.iter().enumerate().take(xs.len() - 1) {
            let tol = 2e-7 * x.abs().max(1.0).log2().max(1.0);
            assert!(
                (s[i] - libm::sinf(x)).abs() < tol && (c[i] - libm::cosf(x)).abs() < tol,
                "{x}"
            );
        }
        assert!(s.last().unwrap().is_nan());
    }

    #[test]
    fn tanh_sigmoid() {
        let xs: Vec<f32> = (-4000..4000)
            .map(|i| i as f32 * 0.005)
            .chain([1e-30, -50.0, 50.0])
            .collect();
        let (t, g) = (apply(super::tanh, &xs), apply(super::sigmoid, &xs));
        for (i, &x) in xs.iter().enumerate() {
            assert!(
                (t[i] - libm::tanhf(x)).abs() < 2e-7
                    && (ulps(t[i], libm::tanhf(x)) < 4.0 || x.abs() > 9.0),
                "tanh {x}"
            );
            assert!(
                (g[i] - 1.0 / (1.0 + libm::expf(-x))).abs() < 2e-7,
                "sigmoid {x}"
            );
        }
    }
}

#[cfg(test)]
mod bench {
    use crate::simd::Lanes;
    #[test]
    #[ignore]
    fn speed() {
        let mut x: Vec<f32> = (0..1 << 20)
            .map(|i| (i as f32 * 0.37).sin() * 3.0)
            .collect();
        fn square(x: &mut [f32]) {
            super::each::<super::F4>(x, |v| v.mul(v))
        }
        fn sin_only(x: &mut [f32]) {
            super::each::<super::F4>(x, |v| super::sin4(v, 0))
        }
        for (name, f) in [
            ("sin", super::sin as fn(&mut [f32])),
            ("exp", super::exp),
            ("tanh", super::tanh),
            ("square", square),
            ("sin4", sin_only),
        ] {
            let t = std::time::Instant::now();
            for _ in 0..20 {
                f(&mut x);
            }
            eprintln!(
                "{name}: {:.2} ns/elem",
                t.elapsed().as_secs_f64() / 20.0 / x.len() as f64 * 1e9
            );
        }
    }
}
