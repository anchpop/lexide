//! Vectors of f32 lanes: `F4` is simd128 on wasm, NEON on aarch64, SSE2 on x86-64, and a plain array (left to
//! LLVM) elsewhere; on x86-64, `F8` is eight AVX lanes for CPUs with AVX2 and FMA (`avx()`). The GEMM microkernel
//! and the transcendentals are written once on `Lanes`.

/// A vector of `N` f32 lanes. The integer ops work on the bit patterns.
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
    fn sub(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    fn div(self, o: Self) -> Self;
    /// `self * b + c`, fused where the hardware has it.
    fn mul_add(self, b: Self, c: Self) -> Self;
    /// Keeps NaN.
    fn clamp(self, lo: f32, hi: f32) -> Self;
    fn iadd(self, o: Self) -> Self;
    fn isub(self, o: Self) -> Self;
    fn and(self, o: Self) -> Self;
    fn xor(self, o: Self) -> Self;
    fn shl(self, n: u32) -> Self;
    /// Arithmetic right shift.
    fn sar(self, n: u32) -> Self;
    fn int(i: i32) -> Self;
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
        fn sub(self, o: F4) -> F4 {
            F4(f32x4_sub(self.0, o.0))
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
        /// Integer ops on the bit patterns.
        #[inline(always)]
        fn iadd(self, o: F4) -> F4 {
            F4(i32x4_add(self.0, o.0))
        }
        #[inline(always)]
        fn isub(self, o: F4) -> F4 {
            F4(i32x4_sub(self.0, o.0))
        }
        #[inline(always)]
        fn and(self, o: F4) -> F4 {
            F4(v128_and(self.0, o.0))
        }
        #[inline(always)]
        fn xor(self, o: F4) -> F4 {
            F4(v128_xor(self.0, o.0))
        }
        #[inline(always)]
        fn shl(self, n: u32) -> F4 {
            F4(i32x4_shl(self.0, n))
        }
        #[inline(always)]
        fn sar(self, n: u32) -> F4 {
            F4(i32x4_shr(self.0, n))
        }
        #[inline(always)]
        fn int(i: i32) -> F4 {
            F4(i32x4_splat(i))
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod imp {
    use super::Lanes;
    use std::arch::aarch64::*;

    #[derive(Clone, Copy)]
    pub struct F4(float32x4_t);

    #[inline(always)]
    fn bits(v: F4) -> int32x4_t {
        unsafe { vreinterpretq_s32_f32(v.0) }
    }
    #[inline(always)]
    fn from(i: int32x4_t) -> F4 {
        F4(unsafe { vreinterpretq_f32_s32(i) })
    }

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
        fn sub(self, o: F4) -> F4 {
            F4(unsafe { vsubq_f32(self.0, o.0) })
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
        #[inline(always)]
        fn iadd(self, o: F4) -> F4 {
            from(unsafe { vaddq_s32(bits(self), bits(o)) })
        }
        #[inline(always)]
        fn isub(self, o: F4) -> F4 {
            from(unsafe { vsubq_s32(bits(self), bits(o)) })
        }
        #[inline(always)]
        fn and(self, o: F4) -> F4 {
            from(unsafe { vandq_s32(bits(self), bits(o)) })
        }
        #[inline(always)]
        fn xor(self, o: F4) -> F4 {
            from(unsafe { veorq_s32(bits(self), bits(o)) })
        }
        #[inline(always)]
        fn shl(self, n: u32) -> F4 {
            from(unsafe { vshlq_s32(bits(self), vdupq_n_s32(n as i32)) })
        }
        /// Arithmetic right shift (vshl by a negative count).
        #[inline(always)]
        fn sar(self, n: u32) -> F4 {
            from(unsafe { vshlq_s32(bits(self), vdupq_n_s32(-(n as i32))) })
        }
        #[inline(always)]
        fn int(i: i32) -> F4 {
            from(unsafe { vdupq_n_s32(i) })
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod imp {
    use super::Lanes;
    use std::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub struct F4(__m128);

    #[inline(always)]
    fn bits(v: F4) -> __m128i {
        unsafe { _mm_castps_si128(v.0) }
    }
    #[inline(always)]
    fn from(i: __m128i) -> F4 {
        F4(unsafe { _mm_castsi128_ps(i) })
    }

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
        fn sub(self, o: F4) -> F4 {
            F4(unsafe { _mm_sub_ps(self.0, o.0) })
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
        #[inline(always)]
        fn iadd(self, o: F4) -> F4 {
            from(unsafe { _mm_add_epi32(bits(self), bits(o)) })
        }
        #[inline(always)]
        fn isub(self, o: F4) -> F4 {
            from(unsafe { _mm_sub_epi32(bits(self), bits(o)) })
        }
        #[inline(always)]
        fn and(self, o: F4) -> F4 {
            F4(unsafe { _mm_and_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn xor(self, o: F4) -> F4 {
            F4(unsafe { _mm_xor_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn shl(self, n: u32) -> F4 {
            from(unsafe { _mm_sll_epi32(bits(self), _mm_cvtsi32_si128(n as i32)) })
        }
        #[inline(always)]
        fn sar(self, n: u32) -> F4 {
            from(unsafe { _mm_sra_epi32(bits(self), _mm_cvtsi32_si128(n as i32)) })
        }
        #[inline(always)]
        fn int(i: i32) -> F4 {
            from(unsafe { _mm_set1_epi32(i) })
        }
    }

    /// Eight AVX lanes, only for code inside `#[target_feature(enable = "avx2,fma")]` functions.
    #[derive(Clone, Copy)]
    pub struct F8(__m256);

    #[inline(always)]
    fn wide(v: F8) -> __m256i {
        unsafe { _mm256_castps_si256(v.0) }
    }
    #[inline(always)]
    fn narrow(i: __m256i) -> F8 {
        F8(unsafe { _mm256_castsi256_ps(i) })
    }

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
        fn sub(self, o: F8) -> F8 {
            F8(unsafe { _mm256_sub_ps(self.0, o.0) })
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
        #[inline(always)]
        fn iadd(self, o: F8) -> F8 {
            narrow(unsafe { _mm256_add_epi32(wide(self), wide(o)) })
        }
        #[inline(always)]
        fn isub(self, o: F8) -> F8 {
            narrow(unsafe { _mm256_sub_epi32(wide(self), wide(o)) })
        }
        #[inline(always)]
        fn and(self, o: F8) -> F8 {
            F8(unsafe { _mm256_and_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn xor(self, o: F8) -> F8 {
            F8(unsafe { _mm256_xor_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn shl(self, n: u32) -> F8 {
            narrow(unsafe { _mm256_sll_epi32(wide(self), _mm_cvtsi32_si128(n as i32)) })
        }
        #[inline(always)]
        fn sar(self, n: u32) -> F8 {
            narrow(unsafe { _mm256_sra_epi32(wide(self), _mm_cvtsi32_si128(n as i32)) })
        }
        #[inline(always)]
        fn int(i: i32) -> F8 {
            narrow(unsafe { _mm256_set1_epi32(i) })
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
    #[inline(always)]
    fn i2(a: F4, b: F4, g: impl Fn(i32, i32) -> i32) -> F4 {
        f2(a, b, |x, y| {
            f32::from_bits(g(x.to_bits() as i32, y.to_bits() as i32) as u32)
        })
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
        fn sub(self, o: F4) -> F4 {
            f2(self, o, |a, b| a - b)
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
        #[inline(always)]
        fn iadd(self, o: F4) -> F4 {
            i2(self, o, i32::wrapping_add)
        }
        #[inline(always)]
        fn isub(self, o: F4) -> F4 {
            i2(self, o, i32::wrapping_sub)
        }
        #[inline(always)]
        fn and(self, o: F4) -> F4 {
            i2(self, o, |a, b| a & b)
        }
        #[inline(always)]
        fn xor(self, o: F4) -> F4 {
            i2(self, o, |a, b| a ^ b)
        }
        #[inline(always)]
        fn shl(self, n: u32) -> F4 {
            i2(self, self, |a, _| a << n)
        }
        #[inline(always)]
        fn sar(self, n: u32) -> F4 {
            i2(self, self, |a, _| a >> n)
        }
        #[inline(always)]
        fn int(i: i32) -> F4 {
            F4([f32::from_bits(i as u32); 4])
        }
    }
}

pub use imp::F4;
#[cfg(target_arch = "x86_64")]
pub use imp::F8;
