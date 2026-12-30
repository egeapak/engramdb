//! Fused element-wise kernels: exp, erf, GELU, softmax, layer norm and
//! dynamic quantization.
//!
//! They are written as plain loops over `f32` slices without branches in the
//! loop body, so the compiler vectorizes them. Each public function is
//! compiled once per x86-64 SIMD tier and picks one at run time
//! ([`multiversion!`]), so the shipped binary needs no `target-cpu` flag:
//!
//! - AVX-512 (F, BW, DQ, VL, with AVX2, FMA and BMI2): a hand-written
//!   `#[target_feature]` copy. `fearless_simd`'s `Avx512` level needs the
//!   whole Ice Lake feature set (VBMI, GFNI, SHA, ...), so Skylake-SP,
//!   Cascade Lake and Cooper Lake (common cloud CPUs) would drop to AVX2.
//! - AVX2 + FMA: a `fearless_simd::kernel!` copy, entered with the `Avx2`
//!   token `Level::new()` detected.
//! - aarch64: the target's baseline copy (NEON) with fused multiply-add,
//!   which every aarch64 CPU has. (It ran without FMA before 0.10 was
//!   released; no released version stored vectors from that copy.)
//! - Everything else: the target's baseline copy, without fused
//!   multiply-add.
//!
//! The bodies stay scalar loops rather than `fearless_simd` vector types:
//! GELU written with `f32x16` measured the same speed (0.90–0.94 against
//! 0.92–0.93 ns per value) and gave bit-identical output
//! (`examples/fearless_gelu.rs`), so the rewrite would buy nothing.
//!
//! Why these exist: profiling the Burn model showed libm's scalar `erff` and
//! `expf`, a `rintf` call per quantized value, and Burn's generic unary-op
//! and attention paths taking most of the time of a document embedding
//! (`docs/contributors/burn-inference.md`, round 1).

/// Generates a public function that runs the same inlined body at the tier
/// [`tier`] picks (see the module docs).
///
/// The AVX2 copy is a `fearless_simd::kernel!` function: an inner
/// `#[target_feature]` function that takes the arguments as parameters.
/// `dispatch!` runs the body in a closure instead, which reads the
/// arguments from the closure's captures; that lost the `noalias` facts of
/// the slice parameters, and the attention tile then ran 11% slower (twice
/// the instructions, 235 stack accesses instead of 36), measured with
/// `examples/kernel_bench.rs`.
macro_rules! multiversion {
    ($(#[$m:meta])* pub fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? $body:block) => {
        $(#[$m])*
        pub fn $name($($arg: $ty),*) $(-> $ret)? {
            // `FMA` is true at the tiers with fused multiply-add; [`fma`]
            // turns into one instruction there and into a multiply and an
            // add at the others. `WIDE` is true at the tier with 32 vector
            // registers of 16 floats (AVX-512), where a register tile may be
            // twice as wide (see `attention::KEYS`).
            #[inline(always)]
            #[allow(unused)]
            fn imp<const FMA: bool, const WIDE: bool>($($arg: $ty),*) $(-> $ret)? $body
            #[allow(unused_unsafe)]
            // SAFETY: `imp` is safe; the tier was read from the CPU.
            unsafe {
                $crate::kernels::math::multiversion!(@tiers imp, ($($arg: $ty),*), ($($ret)?))
            }
        }
    };
    ($(#[$m:meta])* pub unsafe fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? $body:block) => {
        $(#[$m])*
        ///
        /// # Safety
        ///
        /// The pointer arguments must be valid for the reads and writes
        /// the description above names.
        pub unsafe fn $name($($arg: $ty),*) $(-> $ret)? {
            #[inline(always)]
            #[allow(unused)]
            unsafe fn imp<const FMA: bool, const WIDE: bool>($($arg: $ty),*) $(-> $ret)? $body
            // SAFETY: the caller upholds the function's own contract; the
            // per-tier functions are local to this one.
            #[allow(unused_unsafe)]
            unsafe {
                $crate::kernels::math::multiversion!(@tiers imp, ($($arg: $ty),*), ($($ret)?))
            }
        }
    };
    (@tiers $imp:ident, ($($arg:ident: $ty:ty),*), ($($ret:ty)?)) => {{
        #[cfg(target_arch = "x86_64")]
        {
            #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma,bmi2")]
            #[allow(clippy::too_many_arguments, unused_unsafe)]
            unsafe fn avx512($($arg: $ty),*) $(-> $ret)? {
                unsafe { $imp::<true, true>($($arg),*) }
            }
            #[allow(unused_imports)]
            use ::fearless_simd::Avx2;
            ::fearless_simd::kernel!(
                #[allow(clippy::too_many_arguments, unused_unsafe)]
                fn avx2(_t: Avx2, $($arg: $ty),*) $(-> $ret)? {
                    unsafe { $imp::<true, false>($($arg),*) }
                }
            );
            match $crate::kernels::math::tier() {
                // SAFETY: `tier` returns `Avx512` only after detecting
                // every feature the copy enables.
                $crate::kernels::math::Tier::Avx512 => avx512($($arg),*),
                $crate::kernels::math::Tier::Avx2(t) => avx2(t, $($arg),*),
                $crate::kernels::math::Tier::Base => $imp::<false, false>($($arg),*),
            }
        }
        // aarch64: NEON always has `fmla`, so FMA is on.
        #[cfg(target_arch = "aarch64")]
        {
            $imp::<true, false>($($arg),*)
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            $imp::<false, false>($($arg),*)
        }
    }};
}
pub(crate) use multiversion;

/// The tier the float kernels run at (module docs).
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug)]
pub(crate) enum Tier {
    /// AVX-512 F/BW/DQ/VL with AVX2, FMA and BMI2, all detected.
    Avx512,
    /// `fearless_simd`'s AVX2 level (AVX2, FMA, BMI1/2, F16C, LZCNT, MOVBE).
    Avx2(fearless_simd::Avx2),
    /// The target's baseline, without fused multiply-add.
    Base,
}

/// The CPU's best tier, or a lower one forced with
/// `ENGRAMDB_BURN_ISA=scalar` (the baseline, no FMA) or `avx2`, or by
/// `fearless_simd`'s `--cfg disable_dispatch_avx512` /
/// `disable_dispatch_avx2` (each turns off its own tier only). Read once.
#[cfg(target_arch = "x86_64")]
pub(crate) fn tier() -> Tier {
    use std::sync::OnceLock;
    static TIER: OnceLock<Tier> = OnceLock::new();
    *TIER.get_or_init(|| {
        let avx2 = fearless_simd::Level::new().as_avx2();
        #[cfg(disable_dispatch_avx2)]
        let avx2: Option<fearless_simd::Avx2> = {
            let _ = avx2;
            None
        };
        // Every feature the AVX-512 copy enables is checked: a VM can hide
        // one (BMI2, say) while showing the rest.
        let avx512 = !cfg!(disable_dispatch_avx512)
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512dq")
            && is_x86_feature_detected!("avx512vl");
        let avx2_tier = avx2.map_or(Tier::Base, Tier::Avx2);
        match std::env::var("ENGRAMDB_BURN_ISA").ok().as_deref() {
            Some("scalar") => Tier::Base,
            Some("avx2") => avx2_tier,
            _ if avx512 => Tier::Avx512,
            _ => avx2_tier,
        }
    })
}

/// The float tier [`tier`] picked, by name, for logs (`examples/isa.rs`,
/// which CI prints so a run shows which kernels it covered).
pub fn tier_name() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        match tier() {
            Tier::Avx512 => "avx512",
            Tier::Avx2(_) => "avx2",
            Tier::Base => "baseline (no FMA)",
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        "neon (FMA)"
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        "baseline (no FMA)"
    }
}

/// `a * b + c`, fused (one rounding) when `F` is true.
#[inline(always)]
pub(crate) fn fma<const F: bool>(a: f32, b: f32, c: f32) -> f32 {
    if F {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// `e^x` with about 1 ulp of error for `x` in `[-87, 88]` (88 is the cap); 0 below, so a
/// masked score (`-inf` or `f32::MIN`) gives exactly 0.
#[inline(always)]
pub fn exp<const F: bool>(x: f32) -> f32 {
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    const MAGIC: f32 = 12_582_912.0; // 1.5 * 2^23
    let xc = if x < -87.33654 { -87.33654 } else { x };
    let xc = if xc > 88.0 { 88.0 } else { xc };
    // Round to an integer with the magic-number trick, which also leaves the
    // integer in the low mantissa bits: no float-to-int conversion (Rust's
    // `as i32` saturates, which blocked vectorization).
    let nm = fma::<F>(xc, LOG2E, MAGIC);
    let n = nm - MAGIC;
    let r = fma::<F>(-n, LN2_LO, fma::<F>(-n, LN2_HI, xc));
    // Minimax polynomial for e^r on [-ln2/2, ln2/2] (Cephes `expf`).
    let mut p = 1.987_569_1e-4f32;
    p = fma::<F>(p, r, 1.398_199_9e-3);
    p = fma::<F>(p, r, 8.333_452e-3);
    p = fma::<F>(p, r, 4.166_579_6e-2);
    p = fma::<F>(p, r, 1.666_666_5e-1);
    p = fma::<F>(p, r, 0.5);
    let e = fma::<F>(p, r * r, r) + 1.0;
    // 2^n by building the exponent bits.
    let bits = nm.to_bits().wrapping_sub(MAGIC.to_bits()).wrapping_add(127) << 23;
    let v = e * f32::from_bits(bits);
    if x < -87.33654 {
        0.0
    } else {
        v
    }
}

/// `erf(x)`, at most 1.5e-7 absolute error (measured against double
/// precision on 200,001 points in [-5, 5]). Coefficients are least-squares
/// fits: `erf(x)/x` as a polynomial in `x²` below 1, `ln(erfc(x))` as a
/// polynomial in `x` on `[1, 4]`.
#[inline(always)]
pub fn erf<const F: bool>(x: f32) -> f32 {
    let a = x.abs();
    let t = a * a;
    let mut p = 7.933_494e-5f32;
    p = fma::<F>(p, t, -8.034_846_4e-4);
    p = fma::<F>(p, t, 5.191_218_6e-3);
    p = fma::<F>(p, t, -2.685_54e-2);
    p = fma::<F>(p, t, 1.128_362_6e-1);
    p = fma::<F>(p, t, -3.761_263e-1);
    p = fma::<F>(p, t, std::f32::consts::FRAC_2_SQRT_PI);
    let small = a * p;

    let mut q = -4.104_853_7e-8f32;
    q = fma::<F>(q, a, 9.603_848e-7);
    q = fma::<F>(q, a, -8.218_798e-6);
    q = fma::<F>(q, a, 1.227_925_1e-5);
    q = fma::<F>(q, a, 3.765_638_4e-4);
    q = fma::<F>(q, a, -4.206_083e-3);
    q = fma::<F>(q, a, 2.548_406_8e-2);
    q = fma::<F>(q, a, -1.090_252_5e-1);
    q = fma::<F>(q, a, -6.325_818_3e-1);
    q = fma::<F>(q, a, -1.129_922);
    q = fma::<F>(q, a, 2.640_036e-4);
    let large = 1.0 - exp::<F>(q);

    let r = if a < 1.0 {
        small
    } else if a < 4.0 {
        large
    } else {
        1.0
    };
    r.copysign(x)
}

multiversion! {
    /// GELU with the exact erf form, in place:
    /// `x · 0.5 · (1 + erf(x · (1/√2)))`. Multiplying by `1/√2` (not
    /// dividing by `√2`) is what ONNX Runtime's fused `Gelu` kernel does at
    /// the optimization level EngramDB runs it, and is 2× cheaper.
    pub fn gelu(x: &mut [f32]) {
        gelu_in_place::<FMA>(x)
    }
}

#[inline(always)]
fn gelu_in_place<const F: bool>(x: &mut [f32]) {
    for v in x.iter_mut() {
        let e = erf::<F>(*v * std::f32::consts::FRAC_1_SQRT_2);
        *v = (*v * (e + 1.0)) * 0.5;
    }
}

multiversion! {
    /// Fused GEGLU across `[rows, 2 * ff]` -> `[rows, ff]`:
    /// `out[c] = gelu(row[c]) * row[ff + c]` in a single pass.
    pub fn geglu(gated: &[f32], ff: usize, out: &mut [f32]) {
        for (row, dst) in gated.chunks_exact(2 * ff).zip(out.chunks_exact_mut(ff)) {
            let (a, b) = row.split_at(ff);
            for ((o, &x), &gate) in dst.iter_mut().zip(a).zip(b) {
                let e = erf::<FMA>(x * std::f32::consts::FRAC_1_SQRT_2);
                *o = ((x * (e + 1.0)) * 0.5) * gate;
            }
        }
    }
}

multiversion! {
    /// The float epilogue of one row of a quantized multiply:
    /// `dst[c] = (acc[c] + row_term - za·col_sums[c]) as f32 · scale + bias[c]`
    /// (`bias` empty = no bias), then GELU when `gelu` is set or ReLU when `relu` is set.
    #[allow(clippy::too_many_arguments)]
    pub fn dequant_row(acc: &[i32], row_term: i32, za: i32, col_sums: &[i32], scale: f32, bias: &[f32], gelu: bool, relu: bool, dst: &mut [f32]) {
        let n = dst.len();
        let (acc, cs) = (&acc[..n], &col_sums[..n]);
        if bias.is_empty() {
            for c in 0..n {
                dst[c] = (acc[c] + row_term - za * cs[c]) as f32 * scale;
            }
        } else {
            let b = &bias[..n];
            for c in 0..n {
                dst[c] = (acc[c] + row_term - za * cs[c]) as f32 * scale + b[c];
            }
        }
        if gelu {
            gelu_in_place::<FMA>(dst);
        } else if relu {
            for v in dst.iter_mut() {
                if *v < 0.0 {
                    *v = 0.0;
                }
            }
        }
    }
}

multiversion! {
    /// [`dequant_row`] for a weight quantized per column: column `c` has
    /// zero point `zw[c]` and scale `sa · sw[c]` (one f32 product, as the
    /// ONNX graph's `Mul` of the two scales forms it).
    #[allow(clippy::too_many_arguments)]
    pub fn dequant_row_cols(acc: &[i32], flip_term: i32, row_sum: i32, k_za: i32, za: i32, col_sums: &[i32], zw: &[i32], sa: f32, sw: &[f32], bias: &[f32], gelu: bool, relu: bool, dst: &mut [f32]) {
        let n = dst.len();
        let (acc, cs, zw, sw) = (&acc[..n], &col_sums[..n], &zw[..n], &sw[..n]);
        let kza_minus_rs = k_za - row_sum;
        if bias.is_empty() {
            for c in 0..n {
                let v = acc[c] + flip_term + zw[c] * kza_minus_rs - za * cs[c];
                dst[c] = v as f32 * (sa * sw[c]);
            }
        } else {
            let b = &bias[..n];
            for c in 0..n {
                let v = acc[c] + flip_term + zw[c] * kza_minus_rs - za * cs[c];
                dst[c] = v as f32 * (sa * sw[c]) + b[c];
            }
        }
        if gelu {
            gelu_in_place::<FMA>(dst);
        } else if relu {
            for v in dst.iter_mut() {
                if *v < 0.0 {
                    *v = 0.0;
                }
            }
        }
    }
}

multiversion! {
    /// `out[r] += x[r] · w` for each row `r` of `x` (`[rows, k]`, `w`
    /// `[k, n]`, `out` `[rows, n]`), the sum over `k` in order.
    pub fn matmul_acc(x: &[f32], k: usize, w: &[f32], n: usize, out: &mut [f32]) {
        for (xr, or) in x.chunks_exact(k).zip(out.chunks_exact_mut(n)) {
            for (&a, wr) in xr.iter().zip(w.chunks_exact(n)) {
                for (o, &wv) in or.iter_mut().zip(wr) {
                    *o = fma::<FMA>(a, wv, *o);
                }
            }
        }
    }
}

multiversion! {
    /// `out[i] = LayerNorm(a[i] + b[i])` over rows of `gamma.len()` values
    /// (the residual add and mean sum fused into one pass). `out` may alias neither input.
    pub fn add_layer_norm(a: &[f32], b: &[f32], gamma: &[f32], beta: &[f32], eps: f32, out: &mut [f32]) {
        let h = gamma.len();
        for ((ra, rb), ro) in a.chunks_exact(h).zip(b.chunks_exact(h)).zip(out.chunks_exact_mut(h)) {
            let mut acc = [0f32; 16];
            let mut ca = ra.chunks_exact(16);
            let mut cb = rb.chunks_exact(16);
            let mut co = ro.chunks_exact_mut(16);
            for ((xa, xb), xo) in (&mut ca).zip(&mut cb).zip(&mut co) {
                for i in 0..16 {
                    let s = xa[i] + xb[i];
                    xo[i] = s;
                    acc[i] += s;
                }
            }
            let mut rem_sum = 0f32;
            for ((o, &x), &y) in co
                .into_remainder()
                .iter_mut()
                .zip(ca.remainder())
                .zip(cb.remainder())
            {
                let s = x + y;
                *o = s;
                rem_sum += s;
            }
            let row_sum = acc.iter().sum::<f32>() + rem_sum;
            norm_row_with_sum(ro, row_sum, gamma, beta, eps);
        }
    }
}

multiversion! {
    /// LayerNorm of each row of `x`, in place.
    pub fn layer_norm(x: &mut [f32], gamma: &[f32], beta: &[f32], eps: f32) {
        let h = gamma.len();
        for row in x.chunks_exact_mut(h) {
            let s = sum(row);
            norm_row_with_sum(row, s, gamma, beta, eps);
        }
    }
}

multiversion! {
    /// `out[r] = w * (x[r] * (1 / sqrt(mean(x[r]^2) + eps))) * scale` across rows of `w.len()`.
    pub fn rms_norm(x: &[f32], w: &[f32], eps: f32, scale: f32, out: &mut [f32]) {
        let h = w.len();
        let inv_h = 1.0 / h as f32;
        for (xr, or) in x.chunks_exact(h).zip(out.chunks_exact_mut(h)) {
            let mut acc = [0f32; 16];
            let mut chunks = xr.chunks_exact(16);
            for c in &mut chunks {
                for i in 0..16 {
                    acc[i] = fma::<FMA>(c[i], c[i], acc[i]);
                }
            }
            let mut sq = acc.iter().sum::<f32>();
            for &v in chunks.remainder() {
                sq = fma::<FMA>(v, v, sq);
            }
            let inv = 1.0 / (sq * inv_h + eps).sqrt();
            if scale == 1.0 {
                for ((o, &v), &g) in or.iter_mut().zip(xr).zip(w) {
                    *o = g * (v * inv);
                }
            } else {
                for ((o, &v), &g) in or.iter_mut().zip(xr).zip(w) {
                    *o = (g * (v * inv)) * scale;
                }
            }
        }
    }
}

multiversion! {
    /// In-place RMSNorm across rows of `w.len()` values.
    pub fn rms_norm_in_place(x: &mut [f32], w: &[f32], eps: f32) {
        let h = w.len();
        let inv_h = 1.0 / h as f32;
        for row in x.chunks_exact_mut(h) {
            let mut acc = [0f32; 16];
            let mut chunks = row.chunks_exact(16);
            for c in &mut chunks {
                for i in 0..16 {
                    acc[i] = fma::<FMA>(c[i], c[i], acc[i]);
                }
            }
            let mut sq = acc.iter().sum::<f32>();
            for &v in chunks.remainder() {
                sq = fma::<FMA>(v, v, sq);
            }
            let inv = 1.0 / (sq * inv_h + eps).sqrt();
            for (v, &g) in row.iter_mut().zip(w) {
                *v = *v * inv * g;
            }
        }
    }
}

multiversion! {
    /// `out[r] = RmsNorm(a[r] + b[r])` over rows of `gamma.len()` values in 2 passes.
    pub fn add_rms_norm(a: &[f32], b: &[f32], gamma: &[f32], eps: f32, out: &mut [f32]) {
        let h = gamma.len();
        let inv_h = 1.0 / h as f32;
        for ((ra, rb), ro) in a.chunks_exact(h).zip(b.chunks_exact(h)).zip(out.chunks_exact_mut(h)) {
            let mut acc = [0f32; 16];
            let mut ca = ra.chunks_exact(16);
            let mut cb = rb.chunks_exact(16);
            let mut co = ro.chunks_exact_mut(16);
            for ((xa, xb), xo) in (&mut ca).zip(&mut cb).zip(&mut co) {
                for i in 0..16 {
                    let s = xa[i] + xb[i];
                    xo[i] = s;
                    acc[i] = fma::<FMA>(s, s, acc[i]);
                }
            }
            let mut sq = acc.iter().sum::<f32>();
            for ((o, &x), &y) in co
                .into_remainder()
                .iter_mut()
                .zip(ca.remainder())
                .zip(cb.remainder())
            {
                let s = x + y;
                *o = s;
                sq = fma::<FMA>(s, s, sq);
            }
            let inv = 1.0 / (sq * inv_h + eps).sqrt();
            for (o, &g) in ro.iter_mut().zip(gamma) {
                *o = *o * inv * g;
            }
        }
    }
}

multiversion! {
    /// `out[i] = LayerNorm(a[i] + b[i])` over rows of `gamma.len()` values,
    /// also recording each output row's `(min(0, min), max(0, max))` in
    /// `row_ranges` so the following quantization step skips its `min_max`
    /// scan and barrier.
    pub fn add_layer_norm_ranges(a: &[f32], b: &[f32], gamma: &[f32], beta: &[f32], eps: f32, out: &mut [f32], row_ranges: &mut [(f32, f32)]) {
        let h = gamma.len();
        for (((ra, rb), ro), range) in a
            .chunks_exact(h)
            .zip(b.chunks_exact(h))
            .zip(out.chunks_exact_mut(h))
            .zip(row_ranges.iter_mut())
        {
            let mut acc = [0f32; 16];
            let mut ca = ra.chunks_exact(16);
            let mut cb = rb.chunks_exact(16);
            let mut co = ro.chunks_exact_mut(16);
            for ((xa, xb), xo) in (&mut ca).zip(&mut cb).zip(&mut co) {
                for i in 0..16 {
                    let s = xa[i] + xb[i];
                    xo[i] = s;
                    acc[i] += s;
                }
            }
            let mut rem_sum = 0f32;
            for ((o, &x), &y) in co
                .into_remainder()
                .iter_mut()
                .zip(ca.remainder())
                .zip(cb.remainder())
            {
                let s = x + y;
                *o = s;
                rem_sum += s;
            }
            let row_sum = acc.iter().sum::<f32>() + rem_sum;
            *range = norm_row_with_sum_range(ro, row_sum, gamma, beta, eps);
        }
    }
}

multiversion! {
    /// LayerNorm of each row of `x`, in place, recording each row's
    /// `(min(0, min), max(0, max))` in `row_ranges`.
    pub fn layer_norm_ranges(x: &mut [f32], gamma: &[f32], beta: &[f32], eps: f32, row_ranges: &mut [(f32, f32)]) {
        let h = gamma.len();
        for (row, range) in x.chunks_exact_mut(h).zip(row_ranges.iter_mut()) {
            let s = sum(row);
            *range = norm_row_with_sum_range(row, s, gamma, beta, eps);
        }
    }
}

multiversion! {
    /// `out[r] = RmsNorm(a[r] + b[r])` over rows of `gamma.len()` values,
    /// recording each output row's `(min(0, min), max(0, max))` in `row_ranges`.
    pub fn add_rms_norm_ranges(a: &[f32], b: &[f32], gamma: &[f32], eps: f32, out: &mut [f32], row_ranges: &mut [(f32, f32)]) {
        let h = gamma.len();
        let inv_h = 1.0 / h as f32;
        for (((ra, rb), ro), range) in a
            .chunks_exact(h)
            .zip(b.chunks_exact(h))
            .zip(out.chunks_exact_mut(h))
            .zip(row_ranges.iter_mut())
        {
            let mut acc = [0f32; 16];
            let mut ca = ra.chunks_exact(16);
            let mut cb = rb.chunks_exact(16);
            let mut co = ro.chunks_exact_mut(16);
            for ((xa, xb), xo) in (&mut ca).zip(&mut cb).zip(&mut co) {
                for i in 0..16 {
                    let s = xa[i] + xb[i];
                    xo[i] = s;
                    acc[i] = fma::<FMA>(s, s, acc[i]);
                }
            }
            let mut sq = acc.iter().sum::<f32>();
            for ((o, &x), &y) in co
                .into_remainder()
                .iter_mut()
                .zip(ca.remainder())
                .zip(cb.remainder())
            {
                let s = x + y;
                *o = s;
                sq = fma::<FMA>(s, s, sq);
            }
            let inv = 1.0 / (sq * inv_h + eps).sqrt();
            let mut lo = [0f32; 16];
            let mut hi = [0f32; 16];
            let mut co = ro.chunks_exact_mut(16);
            let mut cg = gamma.chunks_exact(16);
            for (xo, xg) in (&mut co).zip(&mut cg) {
                for i in 0..16 {
                    let v = xo[i] * inv * xg[i];
                    xo[i] = v;
                    lo[i] = if v < lo[i] { v } else { lo[i] };
                    hi[i] = if v > hi[i] { v } else { hi[i] };
                }
            }
            let mut l = 0f32;
            let mut hi_s = 0f32;
            for i in 0..16 {
                l = l.min(lo[i]);
                hi_s = hi_s.max(hi[i]);
            }
            for (o, &g) in co.into_remainder().iter_mut().zip(cg.remainder()) {
                let v = *o * inv * g;
                *o = v;
                l = l.min(v);
                hi_s = hi_s.max(v);
            }
            *range = (l, hi_s);
        }
    }
}

#[inline(always)]
fn norm_row_with_sum(row: &mut [f32], row_sum: f32, gamma: &[f32], beta: &[f32], eps: f32) {
    let _ = norm_row_with_sum_range(row, row_sum, gamma, beta, eps);
}

#[inline(always)]
fn norm_row_with_sum_range(
    row: &mut [f32],
    row_sum: f32,
    gamma: &[f32],
    beta: &[f32],
    eps: f32,
) -> (f32, f32) {
    let n = row.len() as f32;
    let mean = row_sum / n;
    let mut var = 0f32;
    let mut acc = [0f32; 16];
    let mut chunks = row.chunks_exact(16);
    for c in &mut chunks {
        for (a, &v) in acc.iter_mut().zip(c) {
            let d = v - mean;
            *a += d * d;
        }
    }
    for &v in chunks.remainder() {
        let d = v - mean;
        var += d * d;
    }
    var += acc.iter().sum::<f32>();
    let inv = 1.0 / (var / n + eps).sqrt();
    let mut lo = [0f32; 16];
    let mut hi = [0f32; 16];
    let mut cr = row.chunks_exact_mut(16);
    let mut cg = gamma.chunks_exact(16);
    let mut cb = beta.chunks_exact(16);
    for ((xr, xg), xb) in (&mut cr).zip(&mut cg).zip(&mut cb) {
        for i in 0..16 {
            let v = (xr[i] - mean) * inv * xg[i] + xb[i];
            xr[i] = v;
            lo[i] = if v < lo[i] { v } else { lo[i] };
            hi[i] = if v > hi[i] { v } else { hi[i] };
        }
    }
    let mut l = 0f32;
    let mut h = 0f32;
    for i in 0..16 {
        l = l.min(lo[i]);
        h = h.max(hi[i]);
    }
    for ((v, &g), &b) in cr
        .into_remainder()
        .iter_mut()
        .zip(cg.remainder())
        .zip(cb.remainder())
    {
        let val = (*v - mean) * inv * g + b;
        *v = val;
        l = l.min(val);
        h = h.max(val);
    }
    (l, h)
}

/// Sum with 16 independent accumulators (vectorizable).
#[inline(always)]
fn sum(x: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    let mut chunks = x.chunks_exact(16);
    for c in &mut chunks {
        for (a, &v) in acc.iter_mut().zip(c) {
            *a += v;
        }
    }
    acc.iter().sum::<f32>() + chunks.remainder().iter().sum::<f32>()
}

multiversion! {
    /// `(min(0, min x), max(0, max x))`.
    pub fn min_max(x: &[f32]) -> (f32, f32) {
        min_max_of(x)
    }
}

#[inline(always)]
fn min_max_of(x: &[f32]) -> (f32, f32) {
    let mut lo = [0f32; 16];
    let mut hi = [0f32; 16];
    let mut chunks = x.chunks_exact(16);
    for c in &mut chunks {
        for i in 0..16 {
            lo[i] = if c[i] < lo[i] { c[i] } else { lo[i] };
            hi[i] = if c[i] > hi[i] { c[i] } else { hi[i] };
        }
    }
    let mut l = 0f32;
    let mut h = 0f32;
    for i in 0..16 {
        l = l.min(lo[i]);
        h = h.max(hi[i]);
    }
    for &v in chunks.remainder() {
        l = l.min(v);
        h = h.max(v);
    }
    (l, h)
}

/// Quantizes `[rows, k]` into `[rows, kp]` u8 (padding 0) and returns
/// row sums: [`super::quant::quantize_rows`] without a libm call.
pub fn quantize_rows_fast(
    x: &[f32],
    k: usize,
    kp: usize,
    scale: f32,
    zp: u8,
    out: &mut [u8],
    row_sums: &mut [i32],
) {
    assert!(kp >= k, "quantize_rows_fast: kp ({kp}) < k ({k})");
    if k == 0 {
        out.fill(0);
        row_sums.fill(0);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        match tier() {
            // SAFETY: `tier()` verified avx512f/bw/dq/vl and `kp >= k`.
            Tier::Avx512 => unsafe {
                quantize_rows_avx512(x, k, kp, scale, zp, out, row_sums);
            },
            // SAFETY: `tier()` verified avx2 and `kp >= k`.
            Tier::Avx2(_) => unsafe {
                quantize_rows_avx2(x, k, kp, scale, zp, out, row_sums);
            },
            Tier::Base => quantize_rows_scalar(x, k, kp, scale, zp, out, row_sums),
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64 and `kp >= k`.
        unsafe {
            quantize_rows_neon(x, k, kp, scale, zp, out, row_sums);
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        quantize_rows_scalar(x, k, kp, scale, zp, out, row_sums);
    }
}

/// Clamp `v` to `[lo, hi]`, mapping `NaN` to `lo` (matching x86 `_mm*_max_ps(v, lo)`).
#[inline(always)]
fn clamp_nan_to_lo(v: f32, lo: f32, hi: f32) -> f32 {
    if v >= lo {
        v.min(hi)
    } else {
        lo
    }
}

// aarch64 always takes the NEON path, so only x86_64's `Tier::Base` and the
// other targets call this.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[inline]
fn quantize_rows_scalar(
    x: &[f32],
    k: usize,
    kp: usize,
    scale: f32,
    zp: u8,
    out: &mut [u8],
    row_sums: &mut [i32],
) {
    const MAGIC: f32 = 12_582_912.0;
    let zpf = f32::from(zp);
    let (lo, hi) = (-zpf, 255.0 - zpf);
    let zpi = i32::from(zp) - MAGIC.to_bits() as i32;
    for ((src, dst), s) in x
        .chunks_exact(k)
        .zip(out.chunks_exact_mut(kp))
        .zip(row_sums.iter_mut())
    {
        let mut acc = 0i32;
        for (d, &v) in dst[..k].iter_mut().zip(src) {
            let r = clamp_nan_to_lo(v / scale, lo, hi) + MAGIC;
            let q = r.to_bits() as i32 + zpi;
            *d = q as u8;
            acc += q;
        }
        dst[k..].fill(0);
        *s = acc;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn quantize_rows_avx512(
    x: &[f32],
    k: usize,
    kp: usize,
    scale: f32,
    zp: u8,
    out: &mut [u8],
    row_sums: &mut [i32],
) {
    use std::arch::x86_64::*;
    const MAGIC: f32 = 12_582_912.0;
    let zpf = f32::from(zp);
    let (lo, hi) = (-zpf, 255.0 - zpf);
    let zpi = i32::from(zp);
    let zpi_magic = zpi - MAGIC.to_bits() as i32;
    let v_scale = _mm512_set1_ps(scale);
    let v_lo = _mm512_set1_ps(lo);
    let v_hi = _mm512_set1_ps(hi);
    let v_zp = _mm512_set1_epi32(zpi);

    for ((src, dst), s) in x
        .chunks_exact(k)
        .zip(out.chunks_exact_mut(kp))
        .zip(row_sums.iter_mut())
    {
        let mut vsum = _mm512_setzero_si512();
        let mut i = 0usize;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        while i + 16 <= k {
            let v = _mm512_div_ps(_mm512_loadu_ps(sp.add(i)), v_scale);
            // Order `(v, v_lo)` returns `v_lo` when `v` is NaN -> 0 after `+ zp`.
            let c = _mm512_min_ps(_mm512_max_ps(v, v_lo), v_hi);
            let q = _mm512_add_epi32(_mm512_cvtps_epi32(c), v_zp);
            vsum = _mm512_add_epi32(vsum, q);
            let packed = _mm512_cvtusepi32_epi8(q);
            _mm_storeu_si128(dp.add(i) as *mut __m128i, packed);
            i += 16;
        }
        let mut acc = _mm512_reduce_add_epi32(vsum);
        while i < k {
            let r = clamp_nan_to_lo(src[i] / scale, lo, hi) + MAGIC;
            let q = r.to_bits() as i32 + zpi_magic;
            dst[i] = q as u8;
            acc += q;
            i += 1;
        }
        dst[k..].fill(0);
        *s = acc;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_rows_avx2(
    x: &[f32],
    k: usize,
    kp: usize,
    scale: f32,
    zp: u8,
    out: &mut [u8],
    row_sums: &mut [i32],
) {
    use std::arch::x86_64::*;
    const MAGIC: f32 = 12_582_912.0;
    let zpf = f32::from(zp);
    let (lo, hi) = (-zpf, 255.0 - zpf);
    let zpi = i32::from(zp);
    let zpi_magic = zpi - MAGIC.to_bits() as i32;
    let v_scale = _mm256_set1_ps(scale);
    let v_lo = _mm256_set1_ps(lo);
    let v_hi = _mm256_set1_ps(hi);
    let v_zp = _mm256_set1_epi32(zpi);
    let v_zero = _mm256_setzero_si256();
    // Fixes cross-lane interleave after two in-lane `packus` instructions.
    let v_perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    for ((src, dst), s) in x
        .chunks_exact(k)
        .zip(out.chunks_exact_mut(kp))
        .zip(row_sums.iter_mut())
    {
        let mut vsum = _mm256_setzero_si256();
        let mut i = 0usize;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        while i + 32 <= k {
            let q0 = _mm256_add_epi32(
                _mm256_cvtps_epi32(_mm256_min_ps(
                    _mm256_max_ps(_mm256_div_ps(_mm256_loadu_ps(sp.add(i)), v_scale), v_lo),
                    v_hi,
                )),
                v_zp,
            );
            let q1 = _mm256_add_epi32(
                _mm256_cvtps_epi32(_mm256_min_ps(
                    _mm256_max_ps(_mm256_div_ps(_mm256_loadu_ps(sp.add(i + 8)), v_scale), v_lo),
                    v_hi,
                )),
                v_zp,
            );
            let q2 = _mm256_add_epi32(
                _mm256_cvtps_epi32(_mm256_min_ps(
                    _mm256_max_ps(
                        _mm256_div_ps(_mm256_loadu_ps(sp.add(i + 16)), v_scale),
                        v_lo,
                    ),
                    v_hi,
                )),
                v_zp,
            );
            let q3 = _mm256_add_epi32(
                _mm256_cvtps_epi32(_mm256_min_ps(
                    _mm256_max_ps(
                        _mm256_div_ps(_mm256_loadu_ps(sp.add(i + 24)), v_scale),
                        v_lo,
                    ),
                    v_hi,
                )),
                v_zp,
            );
            let p01 = _mm256_packus_epi32(q0, q1);
            let p23 = _mm256_packus_epi32(q2, q3);
            let packed = _mm256_packus_epi16(p01, p23);
            vsum = _mm256_add_epi64(vsum, _mm256_sad_epu8(packed, v_zero));
            let ordered = _mm256_permutevar8x32_epi32(packed, v_perm);
            _mm256_storeu_si256(dp.add(i) as *mut __m256i, ordered);
            i += 32;
        }
        let sum_lo = _mm256_castsi256_si128(vsum);
        let sum_hi = _mm256_extracti128_si256(vsum, 1);
        let sum2 = _mm_add_epi64(sum_lo, sum_hi);
        let sum1 = _mm_add_epi64(sum2, _mm_unpackhi_epi64(sum2, sum2));
        let mut acc = _mm_cvtsi128_si64(sum1) as i32;
        while i < k {
            let r = clamp_nan_to_lo(src[i] / scale, lo, hi) + MAGIC;
            let q = r.to_bits() as i32 + zpi_magic;
            dst[i] = q as u8;
            acc += q;
            i += 1;
        }
        dst[k..].fill(0);
        *s = acc;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn quantize_rows_neon(
    x: &[f32],
    k: usize,
    kp: usize,
    scale: f32,
    zp: u8,
    out: &mut [u8],
    row_sums: &mut [i32],
) {
    use std::arch::aarch64::*;
    const MAGIC: f32 = 12_582_912.0;
    let zpf = f32::from(zp);
    let (lo, hi) = (-zpf, 255.0 - zpf);
    let zpi = i32::from(zp);
    let zpi_magic = zpi - MAGIC.to_bits() as i32;
    let v_scale = vdupq_n_f32(scale);
    let v_lo = vdupq_n_f32(lo);
    let v_hi = vdupq_n_f32(hi);
    let v_zp = vdupq_n_s32(zpi);

    for ((src, dst), s) in x
        .chunks_exact(k)
        .zip(out.chunks_exact_mut(kp))
        .zip(row_sums.iter_mut())
    {
        let mut vsum = vdupq_n_u32(0);
        let mut i = 0usize;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        while i + 16 <= k {
            let q0 = vaddq_s32(
                vcvtnq_s32_f32(vminnmq_f32(
                    vmaxnmq_f32(vdivq_f32(vld1q_f32(sp.add(i)), v_scale), v_lo),
                    v_hi,
                )),
                v_zp,
            );
            let q1 = vaddq_s32(
                vcvtnq_s32_f32(vminnmq_f32(
                    vmaxnmq_f32(vdivq_f32(vld1q_f32(sp.add(i + 4)), v_scale), v_lo),
                    v_hi,
                )),
                v_zp,
            );
            let q2 = vaddq_s32(
                vcvtnq_s32_f32(vminnmq_f32(
                    vmaxnmq_f32(vdivq_f32(vld1q_f32(sp.add(i + 8)), v_scale), v_lo),
                    v_hi,
                )),
                v_zp,
            );
            let q3 = vaddq_s32(
                vcvtnq_s32_f32(vminnmq_f32(
                    vmaxnmq_f32(vdivq_f32(vld1q_f32(sp.add(i + 12)), v_scale), v_lo),
                    v_hi,
                )),
                v_zp,
            );
            let p01 = vcombine_u16(vqmovun_s32(q0), vqmovun_s32(q1));
            let p23 = vcombine_u16(vqmovun_s32(q2), vqmovun_s32(q3));
            let packed = vcombine_u8(vqmovn_u16(p01), vqmovn_u16(p23));
            vst1q_u8(dp.add(i), packed);
            vsum = vpadalq_u16(vsum, vpaddlq_u8(packed));
            i += 16;
        }
        let mut acc = vaddvq_u32(vsum) as i32;
        while i < k {
            let r = clamp_nan_to_lo(src[i] / scale, lo, hi) + MAGIC;
            let q = r.to_bits() as i32 + zpi_magic;
            dst[i] = q as u8;
            acc += q;
            i += 1;
        }
        dst[k..].fill(0);
        *s = acc;
    }
}

multiversion! {
    /// Softmax of `x` in place, then multiplied by `1 / Σ` (as ONNX Runtime's
    /// MLAS softmax does).
    pub fn softmax(x: &mut [f32]) {
        softmax_row::<FMA>(x)
    }
}

/// [`softmax`] body, for kernels that are already multiversioned.
#[inline(always)]
pub(crate) fn softmax_row<const F: bool>(x: &mut [f32]) {
    let mut m = [f32::NEG_INFINITY; 16];
    let mut chunks = x.chunks_exact(16);
    for c in &mut chunks {
        for i in 0..16 {
            m[i] = if c[i] > m[i] { c[i] } else { m[i] };
        }
    }
    let mut mx = f32::NEG_INFINITY;
    for &v in m.iter().chain(chunks.remainder()) {
        mx = mx.max(v);
    }
    softmax_row_with_max::<F>(x, mx);
}

/// [`softmax_row`] when the caller already computed `mx = max(x)` in a fused
/// score-epilogue pass.
#[inline(always)]
pub(crate) fn softmax_row_with_max<const F: bool>(x: &mut [f32], mx: f32) {
    for v in x.iter_mut() {
        *v = exp::<F>(*v - mx);
    }
    let inv = 1.0 / sum(x);
    for v in x.iter_mut() {
        *v *= inv;
    }
}

multiversion! {
    /// Computes `out[r] = Σ_c ((rows[r*d + c] - zp) * scale) * y[c]` for a slice of
    /// `u8` vocabulary rows (e.g., T5 tied LM head), tiled 4 rows at a time so `y`
    /// stays in registers across 4 rows.
    pub fn dot_u8_rows_f32(rows: &[u8], d: usize, y: &[f32], scale: f32, zp: u8, out: &mut [f32]) {
        assert_eq!(y.len(), d);
        let n_rows = out.len();
        assert_eq!(rows.len(), n_rows * d);
        if n_rows == 0 || d == 0 {
            out.fill(0.0);
            return;
        }
        // Pre-scale `y` once so the inner loop saves a multiply per byte.
        let mut ys = [0f32; 1024];
        let mut ys_heap;
        let y_scaled: &mut [f32] = if d <= ys.len() {
            &mut ys[..d]
        } else {
            ys_heap = vec![0f32; d];
            &mut ys_heap
        };
        for (dst, &v) in y_scaled.iter_mut().zip(y) {
            *dst = v * scale;
        }
        let zp_offset = f32::from(zp) * sum(y_scaled);
        let mut r = 0usize;
        while r + 4 <= n_rows {
            let r0 = &rows[r * d..(r + 1) * d];
            let r1 = &rows[(r + 1) * d..(r + 2) * d];
            let r2 = &rows[(r + 2) * d..(r + 3) * d];
            let r3 = &rows[(r + 3) * d..(r + 4) * d];
            let (mut a0, mut a1, mut a2, mut a3) = ([0f32; 8], [0f32; 8], [0f32; 8], [0f32; 8]);
            let mut yc = y_scaled.chunks_exact(8);
            let mut c0 = r0.chunks_exact(8);
            let mut c1 = r1.chunks_exact(8);
            let mut c2 = r2.chunks_exact(8);
            let mut c3 = r3.chunks_exact(8);
            for ((((yv, w0), w1), w2), w3) in (&mut yc)
                .zip(&mut c0)
                .zip(&mut c1)
                .zip(&mut c2)
                .zip(&mut c3)
            {
                for i in 0..8 {
                    let xv = yv[i];
                    a0[i] = fma::<FMA>(f32::from(w0[i]), xv, a0[i]);
                    a1[i] = fma::<FMA>(f32::from(w1[i]), xv, a1[i]);
                    a2[i] = fma::<FMA>(f32::from(w2[i]), xv, a2[i]);
                    a3[i] = fma::<FMA>(f32::from(w3[i]), xv, a3[i]);
                }
            }
            let (mut s0, mut s1, mut s2, mut s3) = (
                a0.iter().sum::<f32>(),
                a1.iter().sum::<f32>(),
                a2.iter().sum::<f32>(),
                a3.iter().sum::<f32>(),
            );
            for (i, &xv) in yc.remainder().iter().enumerate() {
                s0 = fma::<FMA>(f32::from(c0.remainder()[i]), xv, s0);
                s1 = fma::<FMA>(f32::from(c1.remainder()[i]), xv, s1);
                s2 = fma::<FMA>(f32::from(c2.remainder()[i]), xv, s2);
                s3 = fma::<FMA>(f32::from(c3.remainder()[i]), xv, s3);
            }
            out[r] = s0 - zp_offset;
            out[r + 1] = s1 - zp_offset;
            out[r + 2] = s2 - zp_offset;
            out[r + 3] = s3 - zp_offset;
            r += 4;
        }
        while r < n_rows {
            let row = &rows[r * d..(r + 1) * d];
            let mut a0 = [0f32; 8];
            let mut yc = y_scaled.chunks_exact(8);
            let mut rc = row.chunks_exact(8);
            for (yv, w0) in (&mut yc).zip(&mut rc) {
                for i in 0..8 {
                    a0[i] = fma::<FMA>(f32::from(w0[i]), yv[i], a0[i]);
                }
            }
            let mut s0 = a0.iter().sum::<f32>();
            for (&xv, &wv) in yc.remainder().iter().zip(rc.remainder()) {
                s0 = fma::<FMA>(f32::from(wv), xv, s0);
            }
            out[r] = s0 - zp_offset;
            r += 1;
        }
    }
}

multiversion! {
    /// Computes `out[r] = Σ_c rows[r*d + c] * y[c]` tiled 4 rows at a time.
    pub fn dot_f32_rows(rows: &[f32], d: usize, y: &[f32], out: &mut [f32]) {
        assert_eq!(y.len(), d);
        let n_rows = out.len();
        assert_eq!(rows.len(), n_rows * d);
        let mut r = 0usize;
        while r + 4 <= n_rows {
            let r0 = &rows[r * d..(r + 1) * d];
            let r1 = &rows[(r + 1) * d..(r + 2) * d];
            let r2 = &rows[(r + 2) * d..(r + 3) * d];
            let r3 = &rows[(r + 3) * d..(r + 4) * d];
            let (mut a0, mut a1, mut a2, mut a3) = ([0f32; 8], [0f32; 8], [0f32; 8], [0f32; 8]);
            let mut yc = y.chunks_exact(8);
            let mut c0 = r0.chunks_exact(8);
            let mut c1 = r1.chunks_exact(8);
            let mut c2 = r2.chunks_exact(8);
            let mut c3 = r3.chunks_exact(8);
            for ((((yv, w0), w1), w2), w3) in (&mut yc)
                .zip(&mut c0)
                .zip(&mut c1)
                .zip(&mut c2)
                .zip(&mut c3)
            {
                for i in 0..8 {
                    let xv = yv[i];
                    a0[i] = fma::<FMA>(w0[i], xv, a0[i]);
                    a1[i] = fma::<FMA>(w1[i], xv, a1[i]);
                    a2[i] = fma::<FMA>(w2[i], xv, a2[i]);
                    a3[i] = fma::<FMA>(w3[i], xv, a3[i]);
                }
            }
            let (mut s0, mut s1, mut s2, mut s3) = (
                a0.iter().sum::<f32>(),
                a1.iter().sum::<f32>(),
                a2.iter().sum::<f32>(),
                a3.iter().sum::<f32>(),
            );
            for (i, &xv) in yc.remainder().iter().enumerate() {
                s0 = fma::<FMA>(c0.remainder()[i], xv, s0);
                s1 = fma::<FMA>(c1.remainder()[i], xv, s1);
                s2 = fma::<FMA>(c2.remainder()[i], xv, s2);
                s3 = fma::<FMA>(c3.remainder()[i], xv, s3);
            }
            out[r] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
            r += 4;
        }
        while r < n_rows {
            let row = &rows[r * d..(r + 1) * d];
            let mut a0 = [0f32; 8];
            let mut yc = y.chunks_exact(8);
            let mut rc = row.chunks_exact(8);
            for (yv, w0) in (&mut yc).zip(&mut rc) {
                for i in 0..8 {
                    a0[i] = fma::<FMA>(w0[i], yv[i], a0[i]);
                }
            }
            let mut s0 = a0.iter().sum::<f32>();
            for (&xv, &wv) in yc.remainder().iter().zip(rc.remainder()) {
                s0 = fma::<FMA>(wv, xv, s0);
            }
            out[r] = s0;
            r += 1;
        }
    }
}

multiversion! {
    /// Returns `(best_idx, best_score)` for `argmax_r (rows[r] · y)` over `f32` rows.
    pub fn argmax_f32_rows(rows: &[f32], d: usize, y: &[f32]) -> (usize, f32) {
        assert_eq!(y.len(), d);
        let n_rows = rows.len().checked_div(d).unwrap_or(0);
        assert_eq!(rows.len(), n_rows * d);
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        let mut r = 0usize;
        while r + 4 <= n_rows {
            let r0 = &rows[r * d..(r + 1) * d];
            let r1 = &rows[(r + 1) * d..(r + 2) * d];
            let r2 = &rows[(r + 2) * d..(r + 3) * d];
            let r3 = &rows[(r + 3) * d..(r + 4) * d];
            let (mut a0, mut a1, mut a2, mut a3) = ([0f32; 8], [0f32; 8], [0f32; 8], [0f32; 8]);
            let mut yc = y.chunks_exact(8);
            let mut c0 = r0.chunks_exact(8);
            let mut c1 = r1.chunks_exact(8);
            let mut c2 = r2.chunks_exact(8);
            let mut c3 = r3.chunks_exact(8);
            for ((((yv, w0), w1), w2), w3) in (&mut yc)
                .zip(&mut c0)
                .zip(&mut c1)
                .zip(&mut c2)
                .zip(&mut c3)
            {
                for i in 0..8 {
                    let xv = yv[i];
                    a0[i] = fma::<FMA>(w0[i], xv, a0[i]);
                    a1[i] = fma::<FMA>(w1[i], xv, a1[i]);
                    a2[i] = fma::<FMA>(w2[i], xv, a2[i]);
                    a3[i] = fma::<FMA>(w3[i], xv, a3[i]);
                }
            }
            let mut vals = [
                a0.iter().sum::<f32>(),
                a1.iter().sum::<f32>(),
                a2.iter().sum::<f32>(),
                a3.iter().sum::<f32>(),
            ];
            for (i, &xv) in yc.remainder().iter().enumerate() {
                vals[0] = fma::<FMA>(c0.remainder()[i], xv, vals[0]);
                vals[1] = fma::<FMA>(c1.remainder()[i], xv, vals[1]);
                vals[2] = fma::<FMA>(c2.remainder()[i], xv, vals[2]);
                vals[3] = fma::<FMA>(c3.remainder()[i], xv, vals[3]);
            }
            for (k, &v) in vals.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_idx = r + k;
                }
            }
            r += 4;
        }
        while r < n_rows {
            let row = &rows[r * d..(r + 1) * d];
            let mut a0 = [0f32; 8];
            let mut yc = y.chunks_exact(8);
            let mut rc = row.chunks_exact(8);
            for (yv, w0) in (&mut yc).zip(&mut rc) {
                for i in 0..8 {
                    a0[i] = fma::<FMA>(w0[i], yv[i], a0[i]);
                }
            }
            let mut s0 = a0.iter().sum::<f32>();
            for (&xv, &wv) in yc.remainder().iter().zip(rc.remainder()) {
                s0 = fma::<FMA>(wv, xv, s0);
            }
            if s0 > best_val {
                best_val = s0;
                best_idx = r;
            }
            r += 1;
        }
        (best_idx, best_val)
    }
}

/// Exact integer argmax `argmax_r (dot_u8(rows[r], h_u8) - zp_h * row_sums[r])`
/// tiled 4 rows at a time with pre-widened `h_u8` (AVX-512 / AVX2) or `udot` (ARM64).
pub fn argmax_u8_rows(
    rows: &[u8],
    row_sums: &[i32],
    d: usize,
    h_u8: &[u8],
    zp_h: i32,
) -> (usize, i32) {
    assert_eq!(h_u8.len(), d);
    let n_rows = row_sums.len();
    assert_eq!(rows.len(), n_rows * d);
    if n_rows == 0 {
        return (0, i32::MIN);
    }
    #[cfg(target_arch = "x86_64")]
    {
        match tier() {
            // SAFETY: `tier()` verified avx512f/bw/dq/vl.
            Tier::Avx512 => unsafe { argmax_u8_rows_avx512(rows, row_sums, d, h_u8, zp_h) },
            // SAFETY: `tier()` verified avx2.
            Tier::Avx2(_) => unsafe { argmax_u8_rows_avx2(rows, row_sums, d, h_u8, zp_h) },
            Tier::Base => argmax_u8_rows_scalar(rows, row_sums, d, h_u8, zp_h),
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: dotprod was detected above.
            return unsafe { argmax_u8_rows_dotprod(rows, row_sums, d, h_u8, zp_h) };
        }
        argmax_u8_rows_scalar(rows, row_sums, d, h_u8, zp_h)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        argmax_u8_rows_scalar(rows, row_sums, d, h_u8, zp_h)
    }
}

fn argmax_u8_rows_scalar(
    rows: &[u8],
    row_sums: &[i32],
    d: usize,
    h_u8: &[u8],
    zp_h: i32,
) -> (usize, i32) {
    let mut best_idx = 0usize;
    let mut best_val = i32::MIN;
    for (r, &rs) in row_sums.iter().enumerate() {
        let row = &rows[r * d..(r + 1) * d];
        let mut dot = 0i32;
        for (&a, &b) in row.iter().zip(h_u8) {
            dot += i32::from(a) * i32::from(b);
        }
        let score = dot - zp_h * rs;
        if score > best_val {
            best_val = score;
            best_idx = r;
        }
    }
    (best_idx, best_val)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn argmax_u8_rows_avx512(
    rows: &[u8],
    row_sums: &[i32],
    d: usize,
    h_u8: &[u8],
    zp_h: i32,
) -> (usize, i32) {
    use std::arch::x86_64::*;
    let n_rows = row_sums.len();
    let mut h16_stack = [0i16; 1024];
    let mut h16_heap;
    let h16: &mut [i16] = if d <= h16_stack.len() {
        &mut h16_stack[..d]
    } else {
        h16_heap = vec![0i16; d];
        &mut h16_heap
    };
    for (dst, &v) in h16.iter_mut().zip(h_u8) {
        *dst = i16::from(v);
    }
    let hp = h16.as_ptr();
    let rp = rows.as_ptr();
    let mut best_idx = 0usize;
    let mut best_val = i32::MIN;
    let mut r = 0usize;
    while r + 4 <= n_rows {
        let (p0, p1, p2, p3) = (
            rp.add(r * d),
            rp.add((r + 1) * d),
            rp.add((r + 2) * d),
            rp.add((r + 3) * d),
        );
        let (mut a0, mut a1, mut a2, mut a3) = (
            _mm512_setzero_si512(),
            _mm512_setzero_si512(),
            _mm512_setzero_si512(),
            _mm512_setzero_si512(),
        );
        let mut c = 0usize;
        while c + 32 <= d {
            let hv = _mm512_loadu_si512(hp.add(c) as *const _);
            let w0 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(p0.add(c) as *const _));
            let w1 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(p1.add(c) as *const _));
            let w2 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(p2.add(c) as *const _));
            let w3 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(p3.add(c) as *const _));
            a0 = _mm512_add_epi32(a0, _mm512_madd_epi16(hv, w0));
            a1 = _mm512_add_epi32(a1, _mm512_madd_epi16(hv, w1));
            a2 = _mm512_add_epi32(a2, _mm512_madd_epi16(hv, w2));
            a3 = _mm512_add_epi32(a3, _mm512_madd_epi16(hv, w3));
            c += 32;
        }
        let mut dots = [
            _mm512_reduce_add_epi32(a0),
            _mm512_reduce_add_epi32(a1),
            _mm512_reduce_add_epi32(a2),
            _mm512_reduce_add_epi32(a3),
        ];
        while c < d {
            let hv = i32::from(h_u8[c]);
            dots[0] += i32::from(*p0.add(c)) * hv;
            dots[1] += i32::from(*p1.add(c)) * hv;
            dots[2] += i32::from(*p2.add(c)) * hv;
            dots[3] += i32::from(*p3.add(c)) * hv;
            c += 1;
        }
        for (k, &dot) in dots.iter().enumerate() {
            let score = dot - zp_h * row_sums[r + k];
            if score > best_val {
                best_val = score;
                best_idx = r + k;
            }
        }
        r += 4;
    }
    while r < n_rows {
        let row = &rows[r * d..(r + 1) * d];
        let mut dot = 0i32;
        for (&a, &b) in row.iter().zip(h_u8) {
            dot += i32::from(a) * i32::from(b);
        }
        let score = dot - zp_h * row_sums[r];
        if score > best_val {
            best_val = score;
            best_idx = r;
        }
        r += 1;
    }
    (best_idx, best_val)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn argmax_u8_rows_avx2(
    rows: &[u8],
    row_sums: &[i32],
    d: usize,
    h_u8: &[u8],
    zp_h: i32,
) -> (usize, i32) {
    use std::arch::x86_64::*;
    #[inline(always)]
    unsafe fn hsum256(v: __m256i) -> i32 {
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256(v, 1);
        let s = _mm_add_epi32(lo, hi);
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01));
        _mm_cvtsi128_si32(s)
    }
    let n_rows = row_sums.len();
    let mut h16_stack = [0i16; 1024];
    let mut h16_heap;
    let h16: &mut [i16] = if d <= h16_stack.len() {
        &mut h16_stack[..d]
    } else {
        h16_heap = vec![0i16; d];
        &mut h16_heap
    };
    for (dst, &v) in h16.iter_mut().zip(h_u8) {
        *dst = i16::from(v);
    }
    let hp = h16.as_ptr();
    let rp = rows.as_ptr();
    let mut best_idx = 0usize;
    let mut best_val = i32::MIN;
    let mut r = 0usize;
    while r + 4 <= n_rows {
        let (p0, p1, p2, p3) = (
            rp.add(r * d),
            rp.add((r + 1) * d),
            rp.add((r + 2) * d),
            rp.add((r + 3) * d),
        );
        let (mut a0, mut a1, mut a2, mut a3) = (
            _mm256_setzero_si256(),
            _mm256_setzero_si256(),
            _mm256_setzero_si256(),
            _mm256_setzero_si256(),
        );
        let mut c = 0usize;
        while c + 16 <= d {
            let hv = _mm256_loadu_si256(hp.add(c) as *const _);
            let w0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(p0.add(c) as *const _));
            let w1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(p1.add(c) as *const _));
            let w2 = _mm256_cvtepu8_epi16(_mm_loadu_si128(p2.add(c) as *const _));
            let w3 = _mm256_cvtepu8_epi16(_mm_loadu_si128(p3.add(c) as *const _));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(hv, w0));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(hv, w1));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(hv, w2));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(hv, w3));
            c += 16;
        }
        let mut dots = [hsum256(a0), hsum256(a1), hsum256(a2), hsum256(a3)];
        while c < d {
            let hv = i32::from(h_u8[c]);
            dots[0] += i32::from(*p0.add(c)) * hv;
            dots[1] += i32::from(*p1.add(c)) * hv;
            dots[2] += i32::from(*p2.add(c)) * hv;
            dots[3] += i32::from(*p3.add(c)) * hv;
            c += 1;
        }
        for (k, &dot) in dots.iter().enumerate() {
            let score = dot - zp_h * row_sums[r + k];
            if score > best_val {
                best_val = score;
                best_idx = r + k;
            }
        }
        r += 4;
    }
    while r < n_rows {
        let row = &rows[r * d..(r + 1) * d];
        let mut dot = 0i32;
        for (&a, &b) in row.iter().zip(h_u8) {
            dot += i32::from(a) * i32::from(b);
        }
        let score = dot - zp_h * row_sums[r];
        if score > best_val {
            best_val = score;
            best_idx = r;
        }
        r += 1;
    }
    (best_idx, best_val)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn argmax_u8_rows_dotprod(
    rows: &[u8],
    row_sums: &[i32],
    d: usize,
    h_u8: &[u8],
    zp_h: i32,
) -> (usize, i32) {
    use std::arch::aarch64::*;
    let n_rows = row_sums.len();
    let hp = h_u8.as_ptr();
    let rp = rows.as_ptr();
    let mut best_idx = 0usize;
    let mut best_val = i32::MIN;
    let mut r = 0usize;
    while r + 4 <= n_rows {
        let (p0, p1, p2, p3) = (
            rp.add(r * d),
            rp.add((r + 1) * d),
            rp.add((r + 2) * d),
            rp.add((r + 3) * d),
        );
        let (mut a0, mut a1, mut a2, mut a3) = (
            vdupq_n_u32(0),
            vdupq_n_u32(0),
            vdupq_n_u32(0),
            vdupq_n_u32(0),
        );
        let mut c = 0usize;
        while c + 16 <= d {
            let hv = vld1q_u8(hp.add(c));
            a0 = vdotq_u32(a0, vld1q_u8(p0.add(c)), hv);
            a1 = vdotq_u32(a1, vld1q_u8(p1.add(c)), hv);
            a2 = vdotq_u32(a2, vld1q_u8(p2.add(c)), hv);
            a3 = vdotq_u32(a3, vld1q_u8(p3.add(c)), hv);
            c += 16;
        }
        let mut dots = [
            vaddvq_u32(a0) as i32,
            vaddvq_u32(a1) as i32,
            vaddvq_u32(a2) as i32,
            vaddvq_u32(a3) as i32,
        ];
        while c < d {
            let hv = i32::from(h_u8[c]);
            dots[0] += i32::from(*p0.add(c)) * hv;
            dots[1] += i32::from(*p1.add(c)) * hv;
            dots[2] += i32::from(*p2.add(c)) * hv;
            dots[3] += i32::from(*p3.add(c)) * hv;
            c += 1;
        }
        for (k, &dot) in dots.iter().enumerate() {
            let score = dot - zp_h * row_sums[r + k];
            if score > best_val {
                best_val = score;
                best_idx = r + k;
            }
        }
        r += 4;
    }
    while r < n_rows {
        let row = &rows[r * d..(r + 1) * d];
        let mut dot = 0i32;
        for (&a, &b) in row.iter().zip(h_u8) {
            dot += i32::from(a) * i32::from(b);
        }
        let score = dot - zp_h * row_sums[r];
        if score > best_val {
            best_val = score;
            best_idx = r;
        }
        r += 1;
    }
    (best_idx, best_val)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_is_within_two_ulp_of_libm() {
        let mut x = -87.0f32;
        while x < 88.0 {
            let (a, b) = (exp::<false>(x), x.exp());
            let c = exp::<true>(x);
            assert!(
                (c.to_bits() as i64 - b.to_bits() as i64).abs() <= 2,
                "fused exp({x}) = {c}, libm {b}"
            );
            let ulp = (a.to_bits() as i64 - b.to_bits() as i64).abs();
            assert!(ulp <= 2, "exp({x}) = {a}, libm {b}");
            x += 0.0137;
        }
        for e in [exp::<false>, exp::<true>] {
            assert_eq!(e(f32::NEG_INFINITY), 0.0);
            assert_eq!(e(f32::MIN), 0.0);
            assert_eq!(e(0.0), 1.0);
        }
    }

    #[test]
    fn erf_is_within_2e7_of_libm() {
        let mut x = -6.0f64;
        while x < 6.0 {
            let want = libm_erf(x);
            for got in [erf::<false>(x as f32), erf::<true>(x as f32)] {
                let got = f64::from(got);
                assert!((got - want).abs() < 2e-7, "erf({x}) = {got}, want {want}");
            }
            x += 0.0007;
        }
    }

    /// Double-precision erf (Abramowitz–Stegun 7.1.26 is not accurate
    /// enough as a reference, so use the series / continued fraction).
    fn libm_erf(x: f64) -> f64 {
        if x.abs() < 3.0 {
            // Maclaurin series.
            let mut sum = x;
            let mut term = x;
            let x2 = x * x;
            for n in 1..200 {
                term *= -x2 / n as f64;
                sum += term / (2 * n + 1) as f64;
            }
            sum * 2.0 / std::f64::consts::PI.sqrt()
        } else {
            // Continued fraction for erfc.
            let a = x.abs();
            let mut f = 0.0;
            for k in (1..200).rev() {
                f = k as f64 / 2.0 / (a + f);
            }
            let erfc = (-a * a).exp() / std::f64::consts::PI.sqrt() / (a + f);
            (1.0 - erfc).copysign(x)
        }
    }

    #[test]
    fn fast_quantize_matches_the_reference() {
        use super::super::quant::{dynamic_params, quantize_rows};
        let x: Vec<f32> = (0..3 * 37)
            .map(|i| ((i * 7919) % 1000) as f32 / 37.0 - 9.0)
            .collect();
        let p = dynamic_params(&x);
        let (lo, hi) = min_max(&x);
        assert_eq!(super::super::quant::params_from_range(lo, hi), p);
        let (mut a, mut b) = (vec![0u8; 3 * 40], vec![0u8; 3 * 40]);
        let (mut sa, mut sb) = (vec![0; 3], vec![0; 3]);
        quantize_rows(&x, 3, 37, 40, p, &mut a, &mut sa);
        quantize_rows_fast(&x, 37, 40, p.scale, p.zero_point, &mut b, &mut sb);
        assert_eq!(a, b);
        assert_eq!(sa, sb);
    }

    #[test]
    fn softmax_sums_to_one_and_ignores_masked() {
        let mut x = [1.0, 2.0, f32::MIN, 3.0];
        softmax(&mut x);
        assert_eq!(x[2], 0.0);
        assert!((x.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    /// The norms that also record ranges give the values of the plain ones,
    /// and the ranges [`min_max`] finds in them.
    #[test]
    fn norms_with_ranges_equal_the_separate_steps() {
        for h in [1usize, 15, 16, 48, 70] {
            let rows = 5;
            let v = |seed: usize, len: usize| -> Vec<f32> {
                (0..len)
                    .map(|i| ((i * 31 + seed) % 97) as f32 / 20.0 - 2.4)
                    .collect()
            };
            let (a, b) = (v(1, rows * h), v(2, rows * h));
            let (gamma, beta) = (v(3, h), v(4, h));
            let mut ranges = vec![(9f32, 9f32); rows];
            let check = |plain: &[f32], out: &[f32], ranges: &[(f32, f32)], what: &str| {
                assert_eq!(plain, out, "{what} {h}");
                for (row, range) in out.chunks_exact(h).zip(ranges) {
                    assert_eq!(min_max(row), *range, "{what} {h}");
                }
            };
            let (mut plain, mut out) = (vec![0f32; rows * h], vec![0f32; rows * h]);
            add_layer_norm(&a, &b, &gamma, &beta, 1e-7, &mut plain);
            add_layer_norm_ranges(&a, &b, &gamma, &beta, 1e-7, &mut out, &mut ranges);
            check(&plain, &out, &ranges, "add_layer_norm");
            add_rms_norm(&a, &b, &gamma, 1e-6, &mut plain);
            add_rms_norm_ranges(&a, &b, &gamma, 1e-6, &mut out, &mut ranges);
            check(&plain, &out, &ranges, "add_rms_norm");
            let (mut plain, mut out) = (a.clone(), a.clone());
            layer_norm(&mut plain, &gamma, &beta, 1e-7);
            layer_norm_ranges(&mut out, &gamma, &beta, 1e-7, &mut ranges);
            check(&plain, &out, &ranges, "layer_norm");
        }
    }
}
