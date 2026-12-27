//! Vectors of f32 lanes: `F4` is simd128 on wasm, NEON on aarch64, SSE2 on x86-64, and a plain array (left to
//! LLVM) elsewhere; on x86-64, `F8` is eight AVX lanes for CPUs with AVX2 and FMA (`avx()`). The GEMM microkernel
//! and the activation are written once on `Lanes`.

/// A vector of `N` f32 lanes.
pub trait Lanes: Copy {
    const N: usize;
    fn splat(x: f32) -> Self;
    #[inline(always)]
    fn zero() -> Self {
        Self::splat(0.0)
    }
    /// `*x` in every lane, as one broadcast load.
    fn broadcast(x: &f32) -> Self;
    /// The first `N` floats of `s`.
    fn load(s: &[f32]) -> Self;
    fn store(self, s: &mut [f32]);
    fn add(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    fn div(self, o: Self) -> Self;
    /// `self * b + c`, fused where the hardware has it.
    fn mul_add(self, b: Self, c: Self) -> Self;
    /// Keeps NaN.
    fn clamp(self, lo: f32, hi: f32) -> Self;
}

/// Whether this x86-64 CPU has AVX2 and FMA, for `F8` (std caches the answer).
#[cfg(target_arch = "x86_64")]
pub fn avx() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

#[cfg(target_arch = "wasm32")]
mod imp {
    use super::Lanes;
    use std::arch::wasm32::*;

    #[derive(Clone, Copy)]
    pub struct F4(v128);

    // SAFETY (loads and stores): the references cover four floats; simd128 has no alignment requirement.
    impl Lanes for F4 {
        const N: usize = 4;
        #[inline(always)]
        fn splat(x: f32) -> F4 {
            F4(f32x4_splat(x))
        }
        /// `*x` in every lane, as one load-splat (engines emit a broadcast load).
        #[inline(always)]
        fn broadcast(x: &f32) -> F4 {
            F4(unsafe { v128_load32_splat((x as *const f32).cast()) })
        }
        #[inline(always)]
        fn load(s: &[f32]) -> F4 {
            let s: &[f32; 4] = s[..4].try_into().unwrap();
            F4(unsafe { v128_load(s.as_ptr().cast()) })
        }
        #[inline(always)]
        fn store(self, s: &mut [f32]) {
            let s: &mut [f32; 4] = (&mut s[..4]).try_into().unwrap();
            unsafe { v128_store(s.as_mut_ptr().cast(), self.0) }
        }
        #[inline(always)]
        fn add(self, o: F4) -> F4 {
            F4(f32x4_add(self.0, o.0))
        }
        #[inline(always)]
        fn mul(self, o: F4) -> F4 {
            F4(f32x4_mul(self.0, o.0))
        }
        #[inline(always)]
        fn div(self, o: F4) -> F4 {
            F4(f32x4_div(self.0, o.0))
        }
        /// `self * b + c`; unfused (core simd128 has no FMA).
        #[inline(always)]
        fn mul_add(self, b: F4, c: F4) -> F4 {
            F4(f32x4_add(c.0, f32x4_mul(self.0, b.0)))
        }
        /// Clamp that keeps NaN (pmin/pmax return the first operand when unordered).
        #[inline(always)]
        fn clamp(self, lo: f32, hi: f32) -> F4 {
            F4(f32x4_pmin(
                f32x4_pmax(self.0, f32x4_splat(lo)),
                f32x4_splat(hi),
            ))
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod imp {
    use super::Lanes;
    use std::arch::aarch64::*;

    #[derive(Clone, Copy)]
    pub struct F4(float32x4_t);

    // SAFETY: NEON is baseline on aarch64; loads and stores cover four floats.
    impl Lanes for F4 {
        const N: usize = 4;
        #[inline(always)]
        fn splat(x: f32) -> F4 {
            F4(unsafe { vdupq_n_f32(x) })
        }
        #[inline(always)]
        fn broadcast(x: &f32) -> F4 {
            F4(unsafe { vld1q_dup_f32(x) })
        }
        #[inline(always)]
        fn load(s: &[f32]) -> F4 {
            let s: &[f32; 4] = s[..4].try_into().unwrap();
            F4(unsafe { vld1q_f32(s.as_ptr()) })
        }
        #[inline(always)]
        fn store(self, s: &mut [f32]) {
            let s: &mut [f32; 4] = (&mut s[..4]).try_into().unwrap();
            unsafe { vst1q_f32(s.as_mut_ptr(), self.0) }
        }
        #[inline(always)]
        fn add(self, o: F4) -> F4 {
            F4(unsafe { vaddq_f32(self.0, o.0) })
        }
        #[inline(always)]
        fn mul(self, o: F4) -> F4 {
            F4(unsafe { vmulq_f32(self.0, o.0) })
        }
        #[inline(always)]
        fn div(self, o: F4) -> F4 {
            F4(unsafe { vdivq_f32(self.0, o.0) })
        }
        /// `self * b + c`, fused.
        #[inline(always)]
        fn mul_add(self, b: F4, c: F4) -> F4 {
            F4(unsafe { vfmaq_f32(c.0, self.0, b.0) })
        }
        /// fmax/fmin propagate NaN.
        #[inline(always)]
        fn clamp(self, lo: f32, hi: f32) -> F4 {
            F4(unsafe { vminq_f32(vmaxq_f32(self.0, vdupq_n_f32(lo)), vdupq_n_f32(hi)) })
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod imp {
    use super::Lanes;
    use std::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub struct F4(__m128);

    // SAFETY: SSE2 is baseline on x86-64; unaligned loads and stores cover four floats.
    impl Lanes for F4 {
        const N: usize = 4;
        #[inline(always)]
        fn splat(x: f32) -> F4 {
            F4(unsafe { _mm_set1_ps(x) })
        }
        #[inline(always)]
        fn broadcast(x: &f32) -> F4 {
            F4(unsafe { _mm_load1_ps(x) })
        }
        #[inline(always)]
        fn load(s: &[f32]) -> F4 {
            let s: &[f32; 4] = s[..4].try_into().unwrap();
            F4(unsafe { _mm_loadu_ps(s.as_ptr()) })
        }
        #[inline(always)]
        fn store(self, s: &mut [f32]) {
            let s: &mut [f32; 4] = (&mut s[..4]).try_into().unwrap();
            unsafe { _mm_storeu_ps(s.as_mut_ptr(), self.0) }
        }
        #[inline(always)]
        fn add(self, o: F4) -> F4 {
            F4(unsafe { _mm_add_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn mul(self, o: F4) -> F4 {
            F4(unsafe { _mm_mul_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn div(self, o: F4) -> F4 {
            F4(unsafe { _mm_div_ps(self.0, o.0) })
        }
        /// `self * b + c`; unfused (FMA isn't baseline; the AVX2 GEMM path has its own fused `F8`).
        #[inline(always)]
        fn mul_add(self, b: F4, c: F4) -> F4 {
            self.mul(b).add(c)
        }
        /// maxps/minps return the second operand when unordered, so NaN in `self` survives.
        #[inline(always)]
        fn clamp(self, lo: f32, hi: f32) -> F4 {
            F4(unsafe { _mm_min_ps(_mm_set1_ps(hi), _mm_max_ps(_mm_set1_ps(lo), self.0)) })
        }
    }

    /// Eight AVX lanes, only for code inside `#[target_feature(enable = "avx2,fma")]` functions.
    #[derive(Clone, Copy)]
    pub struct F8(__m256);

    // SAFETY: callers run only after detecting AVX2 and FMA; loads and stores cover eight floats.
    impl Lanes for F8 {
        const N: usize = 8;
        #[inline(always)]
        fn splat(x: f32) -> F8 {
            F8(unsafe { _mm256_set1_ps(x) })
        }
        #[inline(always)]
        fn broadcast(x: &f32) -> F8 {
            F8(unsafe { _mm256_broadcast_ss(x) })
        }
        #[inline(always)]
        fn load(s: &[f32]) -> F8 {
            F8(unsafe { _mm256_loadu_ps(s[..8].as_ptr()) })
        }
        #[inline(always)]
        fn store(self, s: &mut [f32]) {
            unsafe { _mm256_storeu_ps(s[..8].as_mut_ptr(), self.0) }
        }
        #[inline(always)]
        fn add(self, o: F8) -> F8 {
            F8(unsafe { _mm256_add_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn mul(self, o: F8) -> F8 {
            F8(unsafe { _mm256_mul_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn div(self, o: F8) -> F8 {
            F8(unsafe { _mm256_div_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn mul_add(self, b: F8, c: F8) -> F8 {
            F8(unsafe { _mm256_fmadd_ps(self.0, b.0, c.0) })
        }
        /// As for `F4`: the second operand survives when unordered.
        #[inline(always)]
        fn clamp(self, lo: f32, hi: f32) -> F8 {
            F8(unsafe {
                _mm256_min_ps(
                    _mm256_set1_ps(hi),
                    _mm256_max_ps(_mm256_set1_ps(lo), self.0),
                )
            })
        }
    }
}

#[cfg(not(any(
    target_arch = "wasm32",
    target_arch = "aarch64",
    target_arch = "x86_64"
)))]
mod imp {
    use super::Lanes;
    #[derive(Clone, Copy)]
    pub struct F4([f32; 4]);

    #[inline(always)]
    fn f2(a: F4, b: F4, g: impl Fn(f32, f32) -> f32) -> F4 {
        F4(std::array::from_fn(|i| g(a.0[i], b.0[i])))
    }

    impl Lanes for F4 {
        const N: usize = 4;
        #[inline(always)]
        fn splat(x: f32) -> F4 {
            F4([x; 4])
        }
        #[inline(always)]
        fn broadcast(x: &f32) -> F4 {
            F4([*x; 4])
        }
        #[inline(always)]
        fn load(s: &[f32]) -> F4 {
            let s: &[f32; 4] = s[..4].try_into().unwrap();
            F4(*s)
        }
        #[inline(always)]
        fn store(self, s: &mut [f32]) {
            let s: &mut [f32; 4] = (&mut s[..4]).try_into().unwrap();
            *s = self.0
        }
        #[inline(always)]
        fn add(self, o: F4) -> F4 {
            f2(self, o, |a, b| a + b)
        }
        #[inline(always)]
        fn mul(self, o: F4) -> F4 {
            f2(self, o, |a, b| a * b)
        }
        #[inline(always)]
        fn div(self, o: F4) -> F4 {
            f2(self, o, |a, b| a / b)
        }
        /// `self * b + c`, unfused (a libm fmaf call would be far slower).
        #[inline(always)]
        fn mul_add(self, b: F4, c: F4) -> F4 {
            self.mul(b).add(c)
        }
        #[inline(always)]
        fn clamp(self, lo: f32, hi: f32) -> F4 {
            F4(self.0.map(|x| {
                let x = if lo > x { lo } else { x };
                if x > hi { hi } else { x }
            }))
        }
    }
}

pub use imp::F4;
#[cfg(target_arch = "x86_64")]
pub use imp::F8;
