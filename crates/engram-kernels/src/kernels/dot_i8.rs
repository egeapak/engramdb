//! Signed int8 vectors for the stored embeddings (plan D12).
//!
//! A stored vector is scaled by its largest absolute value into
//! `-127..=127`, with that scale kept as one `f32` beside it
//! ([`quantize`]). A search quantizes the query the same way and compares it
//! with every stored vector through [`dot`], an exact integer dot product.
//!
//! Every kernel gives the same integer (they only add exact products), so the
//! result never depends on the CPU. The kernels:
//!
//! * scalar: the reference, and the fallback;
//! * AVX2 (x86-64): sign-extend 16 bytes to `i16` and `vpmaddwd` into `i32`;
//! * NEON (aarch64): `smull` to `i16` products, `sadalp` into `i32`;
//! * NEON dot product (aarch64, ARMv8.2 `dotprod`): `sdot`.
//!
//! The AVX2 form reads every `i8` value, `-128` included, so the safe [`dot`]
//! is exact for any input, not only for what [`quantize`] writes. (The shorter
//! `vpmaddubsw` form overflows its `i16` sums on `-128`, and VNNI's
//! `vpdpbusd` multiplies `u8` by `i8`, so it needs a correction term: neither
//! was worth it at 384 dimensions.)

use std::sync::OnceLock;

/// The largest absolute value [`quantize`] writes.
pub const MAX_ABS: f32 = 127.0;

/// Quantizes `x` into `out` (cleared first) and returns its scale: `x[i]` is
/// about `out[i] as f32 * scale`.
///
/// The scale is `max |x[i]| / 127`, so the largest component maps to `±127`.
/// A vector of zeros (or with no finite component) has scale `0.0` and all
/// zeros. A non-finite component quantizes to `0`. Quantizing what
/// [`dequantize`] returns gives the same values and scale back.
pub fn quantize(x: &[f32], out: &mut Vec<i8>) -> f32 {
    out.clear();
    let max = x
        .iter()
        .filter(|v| v.is_finite())
        .fold(0f32, |m, v| m.max(v.abs()));
    if max == 0.0 {
        out.resize(x.len(), 0);
        return 0.0;
    }
    let scale = max / MAX_ABS;
    // In f64: for a subnormal `max`, `MAX_ABS / max` is +inf in f32, which
    // would send every component to ±127 and a zero to NaN.
    let inv = f64::from(MAX_ABS) / f64::from(max);
    let limit = f64::from(MAX_ABS);
    out.extend(x.iter().map(|&v| {
        if v.is_finite() {
            // `as` saturates, and rounding can reach 127.5 only through a
            // float error at the largest component.
            (f64::from(v) * inv).round().clamp(-limit, limit) as i8
        } else {
            0
        }
    }));
    scale
}

/// The `f32` values a quantized vector stands for.
pub fn dequantize(q: &[i8], scale: f32) -> Vec<f32> {
    q.iter().map(|&v| f32::from(v) * scale).collect()
}

/// Which kernel [`dot`] runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DotIsa {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(target_arch = "aarch64")]
    NeonDot,
}

impl DotIsa {
    /// Every kernel this CPU can run, slowest first.
    pub fn available() -> Vec<Self> {
        #[allow(unused_mut)]
        let mut v = vec![Self::Scalar];
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            v.push(Self::Avx2);
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            v.push(Self::Neon);
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                v.push(Self::NeonDot);
            }
        }
        v
    }

    /// The fastest kernel this CPU can run, detected once per process.
    pub fn detect() -> Self {
        static BEST: OnceLock<DotIsa> = OnceLock::new();
        *BEST.get_or_init(|| *Self::available().last().unwrap_or(&Self::Scalar))
    }
}

/// `Σ a[i] × b[i]`, exact, with the fastest kernel this CPU has.
///
/// # Panics
///
/// When `a` and `b` differ in length, or have 2^17 elements or more (the
/// sum could then leave `i32`).
pub fn dot(a: &[i8], b: &[i8]) -> i32 {
    dot_with(DotIsa::detect(), a, b)
}

/// [`dot`] with a chosen kernel, for tests and benchmarks.
///
/// # Panics
///
/// When `isa` is not one of [`DotIsa::available`], when the lengths differ,
/// or when they have 2^17 elements or more (128 × 128 × 2^17 = 2^31 does not
/// fit `i32`).
pub fn dot_with(isa: DotIsa, a: &[i8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len(), "dot of vectors of two lengths");
    assert!(a.len() < 1 << 17, "dot of 2^17 elements or more");
    match isa {
        DotIsa::Scalar => scalar(a, b),
        #[cfg(target_arch = "x86_64")]
        DotIsa::Avx2 => {
            assert!(is_x86_feature_detected!("avx2"), "AVX2 is not available");
            // SAFETY: AVX2 is available (checked above), and the kernel reads
            // only within the two slices, which have the same length.
            unsafe { x86::avx2(a, b) }
        }
        #[cfg(target_arch = "aarch64")]
        DotIsa::Neon => {
            assert!(
                std::arch::is_aarch64_feature_detected!("neon"),
                "NEON is not available"
            );
            // SAFETY: NEON is available (checked above), and the kernel reads
            // only within the two slices, which have the same length.
            unsafe { arm::neon(a, b) }
        }
        #[cfg(target_arch = "aarch64")]
        DotIsa::NeonDot => {
            assert!(
                std::arch::is_aarch64_feature_detected!("dotprod"),
                "the dot-product extension is not available"
            );
            // SAFETY: as above, with `dotprod` checked.
            unsafe { arm::neon_dot(a, b) }
        }
    }
}

fn scalar(a: &[i8], b: &[i8]) -> i32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| i32::from(x) * i32::from(y))
        .sum()
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    /// # Safety
    ///
    /// AVX2 must be available, and `a.len() == b.len()`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn avx2(a: &[i8], b: &[i8]) -> i32 {
        let n = a.len();
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut i = 0;
        while i + 32 <= n {
            let x0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(pa.add(i).cast()));
            let y0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(pb.add(i).cast()));
            let x1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(pa.add(i + 16).cast()));
            let y1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(pb.add(i + 16).cast()));
            // Each `i32` lane gets two `i16 × i16` products: at most 2 × 2^14.
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(x0, y0));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(x1, y1));
            i += 32;
        }
        if i + 16 <= n {
            let x = _mm256_cvtepi8_epi16(_mm_loadu_si128(pa.add(i).cast()));
            let y = _mm256_cvtepi8_epi16(_mm_loadu_si128(pb.add(i).cast()));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(x, y));
            i += 16;
        }
        let acc = _mm256_add_epi32(acc0, acc1);
        let sum128 = _mm_add_epi32(
            _mm256_castsi256_si128(acc),
            _mm256_extracti128_si256::<1>(acc),
        );
        let sum64 = _mm_add_epi32(sum128, _mm_unpackhi_epi64(sum128, sum128));
        let sum32 = _mm_add_epi32(sum64, _mm_shuffle_epi32::<0b01>(sum64));
        let mut total = _mm_cvtsi128_si32(sum32);
        while i < n {
            total += i32::from(*pa.add(i)) * i32::from(*pb.add(i));
            i += 1;
        }
        total
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use std::arch::aarch64::*;

    /// # Safety
    ///
    /// NEON must be available, and `a.len() == b.len()`.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon(a: &[i8], b: &[i8]) -> i32 {
        let n = a.len();
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let mut i = 0;
        while i + 16 <= n {
            let x = vld1q_s8(pa.add(i));
            let y = vld1q_s8(pb.add(i));
            // `i8 × i8` fits `i16` (at most 2^14), and `sadalp` adds pairs
            // of them into `i32`.
            acc0 = vpadalq_s16(acc0, vmull_s8(vget_low_s8(x), vget_low_s8(y)));
            acc1 = vpadalq_s16(acc1, vmull_high_s8(x, y));
            i += 16;
        }
        let mut total = vaddvq_s32(vaddq_s32(acc0, acc1));
        while i < n {
            total += i32::from(*pa.add(i)) * i32::from(*pb.add(i));
            i += 1;
        }
        total
    }

    /// # Safety
    ///
    /// NEON and `dotprod` must be available, and `a.len() == b.len()`.
    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn neon_dot(a: &[i8], b: &[i8]) -> i32 {
        let n = a.len();
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let mut i = 0;
        while i + 32 <= n {
            acc0 = vdotq_s32(acc0, vld1q_s8(pa.add(i)), vld1q_s8(pb.add(i)));
            acc1 = vdotq_s32(acc1, vld1q_s8(pa.add(i + 16)), vld1q_s8(pb.add(i + 16)));
            i += 32;
        }
        if i + 16 <= n {
            acc0 = vdotq_s32(acc0, vld1q_s8(pa.add(i)), vld1q_s8(pb.add(i)));
            i += 16;
        }
        let mut total = vaddvq_s32(vaddq_s32(acc0, acc1));
        while i < n {
            total += i32::from(*pa.add(i)) * i32::from(*pb.add(i));
            i += 1;
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fixed pseudo-random sequence (no `rand` in this crate).
    fn values(n: usize, seed: u64) -> Vec<i8> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (s >> 56) as u8 as i8
            })
            .collect()
    }

    #[test]
    fn every_kernel_gives_the_scalar_integer() {
        for isa in DotIsa::available() {
            for n in [0, 1, 7, 15, 16, 17, 31, 32, 33, 48, 64, 100, 384, 768, 1000] {
                for seed in 0..4 {
                    let (a, b) = (values(n, seed), values(n, seed + 100));
                    assert_eq!(dot_with(isa, &a, &b), scalar(&a, &b), "{isa:?} n={n}");
                }
            }
        }
    }

    #[test]
    fn extreme_values_are_exact() {
        for isa in DotIsa::available() {
            for (x, y) in [(-128i8, -128i8), (-128, 127), (127, 127), (-127, -127)] {
                let a = vec![x; 1000];
                let b = vec![y; 1000];
                let want = 1000 * i32::from(x) * i32::from(y);
                assert_eq!(dot_with(isa, &a, &b), want, "{isa:?} {x}×{y}");
            }
            // The longest input: 128 × 128 × (2^17 - 1) = 2^31 - 2^14.
            let a = vec![-128i8; (1 << 17) - 1];
            assert_eq!(dot_with(isa, &a, &a), (1 << 30) - (1 << 14) + (1 << 30));
        }
    }

    #[test]
    fn quantize_maps_the_largest_component_to_127() {
        let mut q = Vec::new();
        let x = [0.5f32, -1.0, 0.25, 0.0];
        let scale = quantize(&x, &mut q);
        assert_eq!(scale, 1.0 / 127.0);
        assert_eq!(q, vec![64, -127, 32, 0]);
        // Zeros and non-finite values.
        assert_eq!(quantize(&[0.0, 0.0], &mut q), 0.0);
        assert_eq!(q, vec![0, 0]);
        assert_eq!(
            quantize(&[f32::NAN, 2.0, f32::INFINITY], &mut q),
            2.0 / 127.0
        );
        assert_eq!(q, vec![0, 127, 0]);
        // A subnormal largest component still maps to ±127, and zero to 0.
        let tiny = f32::from_bits(1000);
        let scale = quantize(&[tiny, -tiny / 2.0, 0.0], &mut q);
        assert!(scale > 0.0);
        assert_eq!(q, vec![127, -64, 0]);
    }

    #[test]
    fn quantizing_a_dequantized_vector_changes_nothing() {
        let mut q = Vec::new();
        let mut again = Vec::new();
        for seed in 0..20u64 {
            let x: Vec<f32> = values(384, seed)
                .iter()
                .map(|&v| f32::from(v) / 97.0 + 0.001 * seed as f32)
                .collect();
            let scale = quantize(&x, &mut q);
            let back = dequantize(&q, scale);
            let scale2 = quantize(&back, &mut again);
            assert_eq!(again, q);
            assert!((scale2 - scale).abs() <= scale * 1e-6, "{scale} {scale2}");
        }
    }
}
