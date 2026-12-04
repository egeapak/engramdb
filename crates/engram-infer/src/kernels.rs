//! Safe, portable SIMD kernels for transformer inference powered by `fearless_simd`.
//!
//! Every kernel dispatches at runtime via `fearless_simd::dispatch!` across
//! AVX-512, AVX2+FMA, SSE4.2, NEON, WASM SIMD128, and scalar fallback from a
//! single `#![forbid(unsafe_code)]` source.

use fearless_simd::{dispatch, prelude::*, Level, Simd};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Maximum inner dimension `k` for exact `i32` accumulation of `u8 * u8`
/// products (`255 * 255 * 32_768 = 2_130_739_200 < i32::MAX`).
pub const MAX_U8_DOT_K: usize = 32_768;

/// Dynamic uint8 quantization parameters matching ONNX `DynamicQuantizeLinear`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuantParams {
    pub scale: f32,
    pub zero_point: u8,
}

/// The activation quantization of row `r`: `a_qp` holds one entry shared by
/// every row, or one per row (a batch of sequences, each quantized alone).
#[inline(always)]
fn row_qp(a_qp: &[QuantParams], r: usize) -> QuantParams {
    if a_qp.len() == 1 {
        a_qp[0]
    } else {
        a_qp[r]
    }
}

/// `a_qp` for rows `r0..r1` (see [`row_qp`]).
#[inline(always)]
fn rows_qp(a_qp: &[QuantParams], r0: usize, r1: usize) -> &[QuantParams] {
    if a_qp.len() == 1 {
        a_qp
    } else {
        &a_qp[r0..r1]
    }
}

/// Optional fused activation applied to each output row of a linear layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Epilogue {
    None,
    Gelu,
    Relu,
}

/// The SIMD level every kernel runs at: the CPU's best, detected once, or a
/// lower one forced with `ENGRAM_INFER_ISA=avx2` (x86) for tests and
/// benchmarks. An unknown or unsupported value keeps the detected level.
pub fn level() -> Level {
    static LEVEL: std::sync::OnceLock<Level> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| {
        let best = Level::new();
        match std::env::var("ENGRAM_INFER_ISA").as_deref() {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Ok("avx2") => best.as_avx2().map_or(best, Level::Avx2),
            _ => best,
        }
    })
}

/// Minimum MACs (`m * k * n`) before spawning parallel row work.
#[cfg(feature = "parallel")]
const PARALLEL_MAC_THRESHOLD: usize = 262_144;

// ---------------------------------------------------------------------------
// Dot product, AXPY, and slice addition
// ---------------------------------------------------------------------------

/// `f32` dot product with 4 independent FMA accumulator chains.
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    dispatch!(level(), simd => dot_f32_kernel(simd, a, b))
}

#[inline(always)]
fn dot_f32_kernel<S: Simd>(simd: S, a: &[f32], b: &[f32]) -> f32 {
    let w = S::f32s::LEN;
    let mut acc = [S::f32s::splat(simd, 0.0); 4];

    let (mut wa, mut wb) = (a.chunks_exact(w * 4), b.chunks_exact(w * 4));
    for (x, y) in (&mut wa).zip(&mut wb) {
        for k in 0..4 {
            let vx = S::f32s::from_slice(simd, &x[k * w..(k + 1) * w]);
            let vy = S::f32s::from_slice(simd, &y[k * w..(k + 1) * w]);
            acc[k] = vx.mul_add(vy, acc[k]);
        }
    }

    let (mut ta, mut tb) = (
        wa.remainder().chunks_exact(w),
        wb.remainder().chunks_exact(w),
    );
    for (x, y) in (&mut ta).zip(&mut tb) {
        let vx = S::f32s::from_slice(simd, x);
        let vy = S::f32s::from_slice(simd, y);
        acc[0] = vx.mul_add(vy, acc[0]);
    }

    let mut sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])).reduce_sum();
    for (&x, &y) in ta.remainder().iter().zip(tb.remainder()) {
        sum += x * y;
    }
    sum
}

/// `dst[i] += scale * x[i]`.
pub fn axpy_f32(dst: &mut [f32], scale: f32, x: &[f32]) {
    assert_eq!(dst.len(), x.len());
    dispatch!(level(), simd => axpy_f32_kernel(simd, dst, scale, x))
}

#[inline(always)]
fn axpy_f32_kernel<S: Simd>(simd: S, dst: &mut [f32], scale: f32, x: &[f32]) {
    let w = S::f32s::LEN;
    let s = S::f32s::splat(simd, scale);
    let mut d_chunks = dst.chunks_exact_mut(w);
    let mut x_chunks = x.chunks_exact(w);
    for (dc, xc) in (&mut d_chunks).zip(&mut x_chunks) {
        let vd = S::f32s::from_slice(simd, dc);
        let vx = S::f32s::from_slice(simd, xc);
        s.mul_add(vx, vd).store_slice(dc);
    }
    for (d, &xv) in d_chunks
        .into_remainder()
        .iter_mut()
        .zip(x_chunks.remainder())
    {
        *d += scale * xv;
    }
}

/// `dst[i] += src[i]`.
pub fn add_in_place(dst: &mut [f32], src: &[f32]) {
    assert_eq!(dst.len(), src.len());
    dispatch!(level(), simd => add_in_place_kernel(simd, dst, src));
}

#[inline(always)]
fn add_in_place_kernel<S: Simd>(simd: S, dst: &mut [f32], src: &[f32]) {
    let w = S::f32s::LEN;
    let mut dc = dst.chunks_exact_mut(w);
    let mut sc = src.chunks_exact(w);
    for (d, s) in (&mut dc).zip(&mut sc) {
        (S::f32s::from_slice(simd, d) + S::f32s::from_slice(simd, s)).store_slice(d);
    }
    for (d, &s) in dc.into_remainder().iter_mut().zip(sc.remainder()) {
        *d += s;
    }
}

// ---------------------------------------------------------------------------
// Linear / MatMul (f32 and dynamically quantized u8, 2x4 tiled)
// ---------------------------------------------------------------------------

/// `out[m, n] = epilogue(x[m, k] @ weight_nt[n, k]^T + bias[n])`.
#[allow(clippy::too_many_arguments)]
pub fn linear_f32(
    x: &[f32],
    weight_nt: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    epilogue: Epilogue,
    out: &mut [f32],
) {
    assert_eq!(x.len(), m * k);
    assert_eq!(weight_nt.len(), n * k);
    assert_eq!(out.len(), m * n);
    if let Some(b) = bias {
        assert_eq!(b.len(), n);
    }
    if m == 0 || n == 0 {
        return;
    }

    let level = level();

    #[cfg(feature = "parallel")]
    if m >= 2 && m.saturating_mul(k).saturating_mul(n) >= PARALLEL_MAC_THRESHOLD {
        out.par_chunks_exact_mut(n)
            .enumerate()
            .for_each(|(row, or)| {
                let xr = &x[row * k..(row + 1) * k];
                dispatch!(level, simd => {
                    linear_f32_row(simd, xr, weight_nt, bias, k, n, epilogue, or);
                });
            });
        return;
    }

    dispatch!(level, simd => {
        for row in 0..m {
            let xr = &x[row * k..(row + 1) * k];
            let or = &mut out[row * n..(row + 1) * n];
            linear_f32_row(simd, xr, weight_nt, bias, k, n, epilogue, or);
        }
    });
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn linear_f32_row<S: Simd>(
    simd: S,
    xr: &[f32],
    weight_nt: &[f32],
    bias: Option<&[f32]>,
    k: usize,
    n: usize,
    epilogue: Epilogue,
    or: &mut [f32],
) {
    let w = S::f32s::LEN;
    let mut col = 0;
    while col + 4 <= n {
        let w0 = &weight_nt[col * k..(col + 1) * k];
        let w1 = &weight_nt[(col + 1) * k..(col + 2) * k];
        let w2 = &weight_nt[(col + 2) * k..(col + 3) * k];
        let w3 = &weight_nt[(col + 3) * k..(col + 4) * k];

        let mut a0 = S::f32s::splat(simd, 0.0);
        let mut a1 = S::f32s::splat(simd, 0.0);
        let mut a2 = S::f32s::splat(simd, 0.0);
        let mut a3 = S::f32s::splat(simd, 0.0);

        let mut cx = xr.chunks_exact(w);
        let mut c0 = w0.chunks_exact(w);
        let mut c1 = w1.chunks_exact(w);
        let mut c2 = w2.chunks_exact(w);
        let mut c3 = w3.chunks_exact(w);
        for ((((xv, r0), r1), r2), r3) in (&mut cx)
            .zip(&mut c0)
            .zip(&mut c1)
            .zip(&mut c2)
            .zip(&mut c3)
        {
            let vx = S::f32s::from_slice(simd, xv);
            a0 = vx.mul_add(S::f32s::from_slice(simd, r0), a0);
            a1 = vx.mul_add(S::f32s::from_slice(simd, r1), a1);
            a2 = vx.mul_add(S::f32s::from_slice(simd, r2), a2);
            a3 = vx.mul_add(S::f32s::from_slice(simd, r3), a3);
        }
        let (mut s0, mut s1, mut s2, mut s3) = (
            a0.reduce_sum(),
            a1.reduce_sum(),
            a2.reduce_sum(),
            a3.reduce_sum(),
        );
        for ((((xv, r0), r1), r2), r3) in cx
            .remainder()
            .iter()
            .zip(c0.remainder())
            .zip(c1.remainder())
            .zip(c2.remainder())
            .zip(c3.remainder())
        {
            s0 += xv * r0;
            s1 += xv * r1;
            s2 += xv * r2;
            s3 += xv * r3;
        }
        if let Some(b) = bias {
            or[col] = s0 + b[col];
            or[col + 1] = s1 + b[col + 1];
            or[col + 2] = s2 + b[col + 2];
            or[col + 3] = s3 + b[col + 3];
        } else {
            or[col] = s0;
            or[col + 1] = s1;
            or[col + 2] = s2;
            or[col + 3] = s3;
        }
        col += 4;
    }
    while col < n {
        let wr = &weight_nt[col * k..(col + 1) * k];
        let s = dot_f32_kernel(simd, xr, wr);
        or[col] = match bias {
            Some(b) => s + b[col],
            None => s,
        };
        col += 1;
    }
    match epilogue {
        Epilogue::None => {}
        Epilogue::Gelu => gelu_kernel(simd, or),
        Epilogue::Relu => relu_kernel(simd, or),
    }
}

/// Computes `min(0, min(x))` and `max(0, max(x))` and derives ONNX
/// `DynamicQuantizeLinear` parameters.
pub fn dynamic_quant_params(x: &[f32]) -> QuantParams {
    let (lo, hi) = dispatch!(level(), simd => min_max_kernel(simd, x));
    let lo = if lo.is_finite() { lo.min(0.0) } else { 0.0 };
    let hi = if hi.is_finite() { hi.max(0.0) } else { 0.0 };
    let raw_scale = (hi - lo) / 255.0;
    let scale =
        if raw_scale.is_finite() && raw_scale >= f32::MIN_POSITIVE && (1.0 / raw_scale).is_finite()
        {
            raw_scale
        } else {
            1.0
        };
    let zp = (0.0 - lo / scale).clamp(0.0, 255.0).round() as u8;
    QuantParams {
        scale,
        zero_point: zp,
    }
}

#[inline(always)]
fn min_max_kernel<S: Simd>(simd: S, x: &[f32]) -> (f32, f32) {
    let w = S::f32s::LEN;
    let mut vmin = S::f32s::splat(simd, 0.0);
    let mut vmax = S::f32s::splat(simd, 0.0);
    let mut chunks = x.chunks_exact(w);
    for c in &mut chunks {
        let v = S::f32s::from_slice(simd, c);
        vmin = vmin.min_precise(v);
        vmax = vmax.max_precise(v);
    }
    let mut lo = vmin.reduce_min();
    let mut hi = vmax.reduce_max();
    for &v in chunks.remainder() {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    (lo, hi)
}

/// Quantizes `x` directly into `out_i16` (`0..=255` stored as `i16`) using
/// `fearless_simd` magic-number bit-extract + `narrow()` (`vpackssdw` / `vqmovn`),
/// returning `sum(out_i16)` as `i32`.
///
/// Storing quantized activations directly as `i16` is ~2.25× faster than scalar
/// byte packing and eliminates 100% of activation widening from QGEMM.
pub fn quantize_to_i16(x: &[f32], qp: QuantParams, out_i16: &mut [i16]) -> i32 {
    assert_eq!(x.len(), out_i16.len());
    assert!(
        x.len() <= (i32::MAX as usize) / 255,
        "quantize_to_i16 len {} could overflow i32 sum",
        x.len()
    );
    assert!(
        qp.scale.is_finite() && qp.scale >= f32::MIN_POSITIVE && (1.0 / qp.scale).is_finite(),
        "invalid QuantParams scale {}",
        qp.scale
    );
    dispatch!(level(), simd => quantize_to_i16_kernel(simd, x, qp, out_i16))
}

#[inline(always)]
fn quantize_to_i16_kernel<S: Simd>(
    simd: S,
    x: &[f32],
    qp: QuantParams,
    out_i16: &mut [i16],
) -> i32 {
    const MAGIC: f32 = 12_582_912.0; // 1.5 * 2^23
    let w = S::f32s::LEN;
    let inv_scale = 1.0 / qp.scale;
    let zpf = f32::from(qp.zero_point);
    let v_inv = S::f32s::splat(simd, inv_scale);
    let v_lo = S::f32s::splat(simd, -zpf);
    let v_hi = S::f32s::splat(simd, 255.0 - zpf);
    let v_magic = S::f32s::splat(simd, MAGIC);
    let v_zpi = S::i32s::splat(simd, i32::from(qp.zero_point) - MAGIC.to_bits() as i32);

    let mut vsum = S::i32s::splat(simd, 0);
    let mut xc = x.chunks_exact(w * 2);
    let mut oc = out_i16.chunks_exact_mut(w * 2);
    for (xr, or) in (&mut xc).zip(&mut oc) {
        let r0 = (S::f32s::from_slice(simd, &xr[..w]) * v_inv)
            .max_precise(v_lo)
            .min_precise(v_hi)
            + v_magic;
        let r1 = (S::f32s::from_slice(simd, &xr[w..]) * v_inv)
            .max_precise(v_lo)
            .min_precise(v_hi)
            + v_magic;
        let q0 = r0.bitcast::<S::i32s>() + v_zpi;
        let q1 = r1.bitcast::<S::i32s>() + v_zpi;
        vsum += q0 + q1;
        q0.narrow(q1).store_slice(or);
    }
    let mut sum = vsum.reduce_sum();
    for (dst, &v) in oc.into_remainder().iter_mut().zip(xc.remainder()) {
        let q = ((v * inv_scale).round_ties_even() + zpf).clamp(0.0, 255.0) as i16;
        *dst = q;
        sum += i32::from(q);
    }
    sum
}

/// Quantizes all `m` rows of `[m, k]` activations directly into `qa_i16_buf`
/// and `row_sums_buf`, returning their shared [`QuantParams`].
pub fn quantize_activations_i16(
    x: &[f32],
    m: usize,
    k: usize,
    qa_i16_buf: &mut [i16],
    row_sums_buf: &mut [i32],
) -> QuantParams {
    assert_eq!(x.len(), m * k);
    assert!(qa_i16_buf.len() >= m * k);
    assert!(row_sums_buf.len() >= m);
    assert!(
        k <= (i32::MAX as usize) / 255,
        "quantize_activations_i16 k={k} could overflow i32 row_sum"
    );
    let qp = dynamic_quant_params(x);
    let level = level();

    #[cfg(feature = "parallel")]
    if m >= 8 && m.saturating_mul(k) >= 32_768 {
        qa_i16_buf[..m * k]
            .par_chunks_exact_mut(k)
            .zip(row_sums_buf[..m].par_iter_mut())
            .enumerate()
            .for_each(|(row, (qr, rsum))| {
                let xr = &x[row * k..(row + 1) * k];
                dispatch!(level, simd => {
                    *rsum = quantize_to_i16_kernel(simd, xr, qp, qr);
                });
            });
        return qp;
    }

    dispatch!(level, simd => {
        for row in 0..m {
            let xr = &x[row * k..(row + 1) * k];
            let qr = &mut qa_i16_buf[row * k..(row + 1) * k];
            row_sums_buf[row] = quantize_to_i16_kernel(simd, xr, qp, qr);
        }
    });
    qp
}

/// Quantizes `x` into `out` using `qp` and returns `sum(out)` as `i32`.
pub fn quantize_u8(x: &[f32], qp: QuantParams, out: &mut [u8]) -> i32 {
    assert_eq!(x.len(), out.len());
    assert!(
        x.len() <= (i32::MAX as usize) / 255,
        "quantize_u8 len {} could overflow i32 sum",
        x.len()
    );
    assert!(
        qp.scale.is_finite() && qp.scale >= f32::MIN_POSITIVE && (1.0 / qp.scale).is_finite(),
        "invalid QuantParams scale {}",
        qp.scale
    );
    dispatch!(level(), simd => quantize_u8_kernel(simd, x, qp, out))
}

#[inline(always)]
fn quantize_u8_kernel<S: Simd>(simd: S, x: &[f32], qp: QuantParams, out: &mut [u8]) -> i32 {
    let w = S::f32s::LEN;
    let inv_scale = 1.0 / qp.scale;
    let zp = f32::from(qp.zero_point);
    let v_inv = S::f32s::splat(simd, inv_scale);
    let v_zp = S::f32s::splat(simd, zp);
    let v_zero = S::f32s::splat(simd, 0.0);
    let v_255 = S::f32s::splat(simd, 255.0);
    let v_magic = S::f32s::splat(simd, 12_582_912.0); // 1.5 * 2^23

    let mut vsum = S::i32s::splat(simd, 0);
    let mut xc = x.chunks_exact(w);
    let mut oc = out.chunks_exact_mut(w);
    for (xr, or) in (&mut xc).zip(&mut oc) {
        let v = S::f32s::from_slice(simd, xr) * v_inv;
        let vc = v
            .max_precise(S::f32s::splat(simd, -256.0))
            .min_precise(S::f32s::splat(simd, 256.0));
        let rounded = (vc + v_magic) - v_magic;
        let qf = (rounded + v_zp).max_precise(v_zero).min_precise(v_255);
        let qi: S::i32s = S::i32s::truncate_from(qf);
        vsum += qi;
        for (dst, &val) in or.iter_mut().zip(qi.as_slice()) {
            *dst = val as u8;
        }
    }
    let mut sum = vsum.reduce_sum();
    for (dst, &v) in oc.into_remainder().iter_mut().zip(xc.remainder()) {
        let q = ((v * inv_scale).round_ties_even() + zp).clamp(0.0, 255.0) as u8;
        *dst = q;
        sum += i32::from(q);
    }
    sum
}

/// Exact `i32` dot product of two `u8` slices using portable `fearless_simd`
/// `widen` (`u8 -> u16 -> i16`) + `pairwise_dot_product` (`i16 * i16 -> i32`).
///
/// Panics if `a.len() > MAX_U8_DOT_K` (`32_768`) to prevent `i32` overflow.
pub fn dot_u8_i32(a: &[u8], b: &[u8]) -> i32 {
    debug_assert_eq!(a.len(), b.len());
    assert!(
        a.len() <= MAX_U8_DOT_K,
        "dot_u8_i32 len {} exceeds MAX_U8_DOT_K ({MAX_U8_DOT_K})",
        a.len()
    );
    dispatch!(level(), simd => dot_u8_i32_kernel(simd, a, b))
}

#[inline(always)]
fn dot_u8_i32_kernel<S: Simd>(simd: S, a: &[u8], b: &[u8]) -> i32 {
    let w = S::u8s::LEN;
    let mut acc = S::i32s::splat(simd, 0);
    let (mut ca, mut cb) = (a.chunks_exact(w), b.chunks_exact(w));
    for (xa, xb) in (&mut ca).zip(&mut cb) {
        let va = S::u8s::from_slice(simd, xa);
        let vb = S::u8s::from_slice(simd, xb);
        let (a_lo, a_hi) = va.widen();
        let (b_lo, b_hi) = vb.widen();
        let a_lo: S::i16s = a_lo.bitcast();
        let a_hi: S::i16s = a_hi.bitcast();
        let b_lo: S::i16s = b_lo.bitcast();
        let b_hi: S::i16s = b_hi.bitcast();
        acc = acc + a_lo.pairwise_dot_product(b_lo) + a_hi.pairwise_dot_product(b_hi);
    }
    let mut sum = acc.reduce_sum();
    for (&x, &y) in ca.remainder().iter().zip(cb.remainder()) {
        sum += i32::from(x) * i32::from(y);
    }
    sum
}

#[inline(always)]
fn dot_i16_u8_kernel<S: Simd>(simd: S, a_i16: &[i16], w_u8: &[u8]) -> i32 {
    let w8 = S::u8s::LEN;
    let w16 = S::i16s::LEN;
    let mut acc = S::i32s::splat(simd, 0);
    let mut off = 0;
    while off + w8 <= w_u8.len() {
        let (bl, bh) = S::u8s::from_slice(simd, &w_u8[off..off + w8]).widen();
        let (bl, bh): (S::i16s, S::i16s) = (bl.bitcast(), bh.bitcast());
        acc += S::i16s::from_slice(simd, &a_i16[off..off + w16]).pairwise_dot_product(bl)
            + S::i16s::from_slice(simd, &a_i16[off + w16..off + w8]).pairwise_dot_product(bh);
        off += w8;
    }
    let mut sum = acc.reduce_sum();
    for (&a, &b) in a_i16[off..].iter().zip(&w_u8[off..]) {
        sum += i32::from(a) * i32::from(b);
    }
    sum
}

/// Dynamically quantized uint8 linear layer matching ONNX `MatMulInteger`.
#[allow(clippy::too_many_arguments)]
pub fn linear_u8(
    x: &[f32],
    weight_nt: &[u8],
    w_qp: QuantParams,
    w_col_sums: &[i32],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    epilogue: Epilogue,
    packed: Option<&PackedU8>,
    qa_i16_buf: &mut [i16],
    row_sums_buf: &mut [i32],
    out: &mut [f32],
) {
    let a_qp = quantize_activations_i16(x, m, k, qa_i16_buf, row_sums_buf);
    linear_u8_prequant_i16(
        &qa_i16_buf[..m * k],
        &row_sums_buf[..m],
        a_qp,
        weight_nt,
        w_qp,
        w_col_sums,
        bias,
        m,
        k,
        n,
        epilogue,
        packed,
        out,
    );
}

/// Quantized uint8 linear layer over pre-quantized `i16` activations (`qa_i16`, `row_sums`, `a_qp`),
/// using **panel-major `4×3` (4 activation rows × 3 weight columns)** register tiling
/// (`12` accs + `2` weight + `1` act = `15` live SIMD regs, zero spills on AVX2) with
/// L2-resident `ROW_BLOCK = 32` × `COL_PANEL = 48` cache blocking and exact `i64` zero-point math.
#[allow(clippy::too_many_arguments)]
pub fn linear_u8_prequant_i16(
    qa_i16: &[i16],
    row_sums: &[i32],
    a_qp: QuantParams,
    weight_nt: &[u8],
    w_qp: QuantParams,
    w_col_sums: &[i32],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    epilogue: Epilogue,
    packed: Option<&PackedU8>,
    out: &mut [f32],
) {
    linear_u8_prequant_rows(
        qa_i16,
        row_sums,
        &[a_qp],
        weight_nt,
        w_qp,
        w_col_sums,
        bias,
        m,
        k,
        n,
        epilogue,
        packed,
        out,
    );
}

/// [`linear_u8_prequant_i16`] with the activation quantization given per
/// row (`a_qp.len() == m`) or shared (`a_qp.len() == 1`). A batch of
/// sequences quantized one by one runs as one multiply and returns, row for
/// row, the bits each sequence gets alone.
#[allow(clippy::too_many_arguments)]
pub fn linear_u8_prequant_rows(
    qa_i16: &[i16],
    row_sums: &[i32],
    a_qp: &[QuantParams],
    weight_nt: &[u8],
    w_qp: QuantParams,
    w_col_sums: &[i32],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    epilogue: Epilogue,
    packed: Option<&PackedU8>,
    out: &mut [f32],
) {
    assert!(
        a_qp.len() == 1 || a_qp.len() == m,
        "a_qp must have 1 or m entries"
    );
    assert_eq!(qa_i16.len(), m * k);
    assert_eq!(row_sums.len(), m);
    assert_eq!(weight_nt.len(), n * k);
    assert_eq!(w_col_sums.len(), n);
    assert_eq!(out.len(), m * n);
    if let Some(b) = bias {
        assert_eq!(b.len(), n);
    }
    assert!(
        k <= MAX_U8_DOT_K,
        "linear_u8 k={k} exceeds MAX_U8_DOT_K ({MAX_U8_DOT_K})"
    );
    if m == 0 || n == 0 {
        return;
    }

    let level = level();

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if let (Some(packed), Some(t)) = (packed, level.as_avx512()) {
        assert!(
            packed.k == k && packed.n == n,
            "packed weights do not match the layer"
        );
        dot_u8i8::linear(
            t, qa_i16, row_sums, a_qp, w_qp, packed, w_col_sums, bias, m, epilogue, out,
        );
        return;
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let _ = (level, packed);
    i16_path(
        qa_i16, row_sums, a_qp, w_qp, weight_nt, w_col_sums, bias, m, k, n, epilogue, out,
    );
}

/// The `i16` kernel: weights widened to `i16` per load. Widening them once
/// at load instead was measured 12% slower (twice the bytes to stream).
#[allow(clippy::too_many_arguments)]
fn i16_path(
    qa_i16: &[i16],
    row_sums: &[i32],
    a_qp: &[QuantParams],
    w_qp: QuantParams,
    weight_nt: &[u8],
    w_col_sums: &[i32],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    epilogue: Epilogue,
    out: &mut [f32],
) {
    const COL_PANEL: usize = 48;
    const ROW_BLOCK: usize = 32;
    let level = level();
    #[cfg(feature = "parallel")]
    if m >= 8 && m.saturating_mul(k).saturating_mul(n) >= PARALLEL_MAC_THRESHOLD {
        // Choose a row-block chunk size that is a multiple of 4 (for 4x3 tiling),
        // <= ROW_BLOCK, and gives at least one chunk per thread.
        let threads = rayon::current_num_threads().max(1);
        let target_rows = m.div_ceil(threads).div_ceil(4) * 4;
        let block_rows = target_rows.clamp(4, ROW_BLOCK);
        out.par_chunks_mut(block_rows * n)
            .enumerate()
            .for_each(|(blk_idx, out_blk)| {
                let m0 = blk_idx * block_rows;
                let rows = out_blk.len() / n;
                let qa_blk = &qa_i16[m0 * k..(m0 + rows) * k];
                let rs_blk = &row_sums[m0..m0 + rows];
                dispatch!(level, simd => {
                    let mut col0 = 0;
                    while col0 < n {
                        let col1 = (col0 + COL_PANEL).min(n);
                        qgemm_4x3_panel(
                            simd,
                            qa_blk,
                            rs_blk,
                            rows_qp(a_qp, m0, m0 + rows),
                            w_qp,
                            weight_nt,
                            w_col_sums,
                            bias,
                            rows,
                            col0,
                            col1,
                            k,
                            n,
                            out_blk,
                        );
                        col0 = col1;
                    }
                    apply_epilogue_rows(simd, out_blk, epilogue);
                });
            });
        return;
    }

    dispatch!(level, simd => {
        let mut m0 = 0;
        while m0 < m {
            let m1 = (m0 + ROW_BLOCK).min(m);
            let rows = m1 - m0;
            let qa_blk = &qa_i16[m0 * k..m1 * k];
            let rs_blk = &row_sums[m0..m1];
            let out_blk = &mut out[m0 * n..m1 * n];
            let mut col0 = 0;
            while col0 < n {
                let col1 = (col0 + COL_PANEL).min(n);
                qgemm_4x3_panel(
                    simd,
                    qa_blk,
                    rs_blk,
                    rows_qp(a_qp, m0, m1),
                    w_qp,
                    weight_nt,
                    w_col_sums,
                    bias,
                    rows,
                    col0,
                    col1,
                    k,
                    n,
                    out_blk,
                );
                col0 = col1;
            }
            apply_epilogue_rows(simd, out_blk, epilogue);
            m0 = m1;
        }
    });
}

#[inline(always)]
fn apply_epilogue_rows<S: Simd>(simd: S, buf: &mut [f32], epilogue: Epilogue) {
    match epilogue {
        Epilogue::None => {}
        Epilogue::Gelu => gelu_kernel(simd, buf),
        Epilogue::Relu => relu_kernel(simd, buf),
    }
}

/// Panel-major `4×3` QGEMM over `rows` activations and columns `col0..col1`.
/// Keeps `weight_nt[col0..col1]` hot in L1/L2 across all `rows` with zero AVX2 spills.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn qgemm_4x3_panel<S: Simd>(
    simd: S,
    qa_i16: &[i16],
    row_sums: &[i32],
    a_qp: &[QuantParams],
    w_qp: QuantParams,
    weight_nt: &[u8],
    w_col_sums: &[i32],
    bias: Option<&[f32]>,
    rows: usize,
    col0: usize,
    col1: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
) {
    let w8 = S::u8s::LEN;
    let w16 = S::i16s::LEN;
    let zw = i64::from(w_qp.zero_point);
    // Per row: `za`, `K·za·zw - zw·Σa` and the combined scale.
    let row_terms = |r: usize| {
        let q = row_qp(a_qp, r);
        let za = i64::from(q.zero_point);
        (
            za,
            (k as i64) * za * zw - zw * i64::from(row_sums[r]),
            q.scale * w_qp.scale,
        )
    };

    let mut col = col0;
    while col + 3 <= col1 {
        let w0 = &weight_nt[col * k..(col + 1) * k];
        let w1 = &weight_nt[(col + 1) * k..(col + 2) * k];
        let w2 = &weight_nt[(col + 2) * k..(col + 3) * k];

        let (cs0, cs1, cs2) = (
            i64::from(w_col_sums[col]),
            i64::from(w_col_sums[col + 1]),
            i64::from(w_col_sums[col + 2]),
        );
        let (b0, b1, b2) = match bias {
            Some(b) => (b[col], b[col + 1], b[col + 2]),
            None => (0.0, 0.0, 0.0),
        };

        let mut r = 0;
        while r + 4 <= rows {
            let a0 = &qa_i16[r * k..(r + 1) * k];
            let a1 = &qa_i16[(r + 1) * k..(r + 2) * k];
            let a2 = &qa_i16[(r + 2) * k..(r + 3) * k];
            let a3 = &qa_i16[(r + 3) * k..(r + 4) * k];

            let (mut s00, mut s01, mut s02) = (
                S::i32s::splat(simd, 0),
                S::i32s::splat(simd, 0),
                S::i32s::splat(simd, 0),
            );
            let (mut s10, mut s11, mut s12) = (
                S::i32s::splat(simd, 0),
                S::i32s::splat(simd, 0),
                S::i32s::splat(simd, 0),
            );
            let (mut s20, mut s21, mut s22) = (
                S::i32s::splat(simd, 0),
                S::i32s::splat(simd, 0),
                S::i32s::splat(simd, 0),
            );
            let (mut s30, mut s31, mut s32) = (
                S::i32s::splat(simd, 0),
                S::i32s::splat(simd, 0),
                S::i32s::splat(simd, 0),
            );

            let mut off = 0;
            while off + w8 <= k {
                let (bl, bh) = S::u8s::from_slice(simd, &w0[off..off + w8]).widen();
                let (bl, bh): (S::i16s, S::i16s) = (bl.bitcast(), bh.bitcast());
                s00 += S::i16s::from_slice(simd, &a0[off..off + w16]).pairwise_dot_product(bl)
                    + S::i16s::from_slice(simd, &a0[off + w16..off + w8]).pairwise_dot_product(bh);
                s10 += S::i16s::from_slice(simd, &a1[off..off + w16]).pairwise_dot_product(bl)
                    + S::i16s::from_slice(simd, &a1[off + w16..off + w8]).pairwise_dot_product(bh);
                s20 += S::i16s::from_slice(simd, &a2[off..off + w16]).pairwise_dot_product(bl)
                    + S::i16s::from_slice(simd, &a2[off + w16..off + w8]).pairwise_dot_product(bh);
                s30 += S::i16s::from_slice(simd, &a3[off..off + w16]).pairwise_dot_product(bl)
                    + S::i16s::from_slice(simd, &a3[off + w16..off + w8]).pairwise_dot_product(bh);

                let (bl, bh) = S::u8s::from_slice(simd, &w1[off..off + w8]).widen();
                let (bl, bh): (S::i16s, S::i16s) = (bl.bitcast(), bh.bitcast());
                s01 += S::i16s::from_slice(simd, &a0[off..off + w16]).pairwise_dot_product(bl)
                    + S::i16s::from_slice(simd, &a0[off + w16..off + w8]).pairwise_dot_product(bh);
                s11 += S::i16s::from_slice(simd, &a1[off..off + w16]).pairwise_dot_product(bl)
                    + S::i16s::from_slice(simd, &a1[off + w16..off + w8]).pairwise_dot_product(bh);
                s21 += S::i16s::from_slice(simd, &a2[off..off + w16]).pairwise_dot_product(bl)
                    + S::i16s::from_slice(simd, &a2[off + w16..off + w8]).pairwise_dot_product(bh);
                s31 += S::i16s::from_slice(simd, &a3[off..off + w16]).pairwise_dot_product(bl)
                    + S::i16s::from_slice(simd, &a3[off + w16..off + w8]).pairwise_dot_product(bh);

                let (bl, bh) = S::u8s::from_slice(simd, &w2[off..off + w8]).widen();
                let (bl, bh): (S::i16s, S::i16s) = (bl.bitcast(), bh.bitcast());
                s02 += S::i16s::from_slice(simd, &a0[off..off + w16]).pairwise_dot_product(bl)
                    + S::i16s::from_slice(simd, &a0[off + w16..off + w8]).pairwise_dot_product(bh);
                s12 += S::i16s::from_slice(simd, &a1[off..off + w16]).pairwise_dot_product(bl)
                    + S::i16s::from_slice(simd, &a1[off + w16..off + w8]).pairwise_dot_product(bh);
                s22 += S::i16s::from_slice(simd, &a2[off..off + w16]).pairwise_dot_product(bl)
                    + S::i16s::from_slice(simd, &a2[off + w16..off + w8]).pairwise_dot_product(bh);
                s32 += S::i16s::from_slice(simd, &a3[off..off + w16]).pairwise_dot_product(bl)
                    + S::i16s::from_slice(simd, &a3[off + w16..off + w8]).pairwise_dot_product(bh);

                off += w8;
            }

            let (mut d00, mut d01, mut d02) = (
                i64::from(s00.reduce_sum()),
                i64::from(s01.reduce_sum()),
                i64::from(s02.reduce_sum()),
            );
            let (mut d10, mut d11, mut d12) = (
                i64::from(s10.reduce_sum()),
                i64::from(s11.reduce_sum()),
                i64::from(s12.reduce_sum()),
            );
            let (mut d20, mut d21, mut d22) = (
                i64::from(s20.reduce_sum()),
                i64::from(s21.reduce_sum()),
                i64::from(s22.reduce_sum()),
            );
            let (mut d30, mut d31, mut d32) = (
                i64::from(s30.reduce_sum()),
                i64::from(s31.reduce_sum()),
                i64::from(s32.reduce_sum()),
            );
            for t in off..k {
                let (v0, v1, v2, v3) = (
                    i64::from(a0[t]),
                    i64::from(a1[t]),
                    i64::from(a2[t]),
                    i64::from(a3[t]),
                );
                let (b0v, b1v, b2v) = (i64::from(w0[t]), i64::from(w1[t]), i64::from(w2[t]));
                d00 += v0 * b0v;
                d01 += v0 * b1v;
                d02 += v0 * b2v;
                d10 += v1 * b0v;
                d11 += v1 * b1v;
                d12 += v1 * b2v;
                d20 += v2 * b0v;
                d21 += v2 * b1v;
                d22 += v2 * b2v;
                d30 += v3 * b0v;
                d31 += v3 * b1v;
                d32 += v3 * b2v;
            }

            for (rr, [d0, d1, d2]) in [
                [d00, d01, d02],
                [d10, d11, d12],
                [d20, d21, d22],
                [d30, d31, d32],
            ]
            .into_iter()
            .enumerate()
            {
                let (za, rt, scale) = row_terms(r + rr);
                let o = &mut out[(r + rr) * n + col..(r + rr) * n + col + 3];
                o[0] = ((d0 + rt - za * cs0) as f32) * scale + b0;
                o[1] = ((d1 + rt - za * cs1) as f32) * scale + b1;
                o[2] = ((d2 + rt - za * cs2) as f32) * scale + b2;
            }

            r += 4;
        }
        // Remaining 1..3 rows for these 3 columns.
        while r < rows {
            let ar = &qa_i16[r * k..(r + 1) * k];
            let (za, rt, scale) = row_terms(r);
            let d0 = i64::from(dot_i16_u8_kernel(simd, ar, w0));
            let d1 = i64::from(dot_i16_u8_kernel(simd, ar, w1));
            let d2 = i64::from(dot_i16_u8_kernel(simd, ar, w2));
            out[r * n + col] = ((d0 + rt - za * cs0) as f32) * scale + b0;
            out[r * n + col + 1] = ((d1 + rt - za * cs1) as f32) * scale + b1;
            out[r * n + col + 2] = ((d2 + rt - za * cs2) as f32) * scale + b2;
            r += 1;
        }
        col += 3;
    }

    // Remaining 1..2 columns.
    while col < col1 {
        let wc = &weight_nt[col * k..(col + 1) * k];
        let csc = i64::from(w_col_sums[col]);
        let bv = bias.map_or(0.0, |b| b[col]);
        for r in 0..rows {
            let ar = &qa_i16[r * k..(r + 1) * k];
            let (za, rt, scale) = row_terms(r);
            let d = i64::from(dot_i16_u8_kernel(simd, ar, wc));
            out[r * n + col] = ((d + rt - za * csc) as f32) * scale + bv;
        }
        col += 1;
    }
}

// ---------------------------------------------------------------------------
// u8 × i8 dot-product kernels (AVX-512 VNNI `vpdpbusd`)
// ---------------------------------------------------------------------------

/// Output columns per packed weight panel: four AVX-512 registers of 16
/// `i32` sums.
pub const PANEL: usize = 64;

/// `k` values per packed group: one `vpdpbusd` lane sums 4 byte products.
const K_GROUP: usize = 4;

/// Largest `k` the packed kernel takes: its epilogue sums in `i32`, exact
/// below `2^31 / (255·128 + 255·128 + 255·255)` ≈ 16_480. Larger layers run
/// the `i16` kernel.
pub const PACKED_MAX_K: usize = 16_384;

/// A `u8` weight matrix packed for the `u8 × i8` dot-product kernels.
///
/// Layout `[panel][k / 4][64 columns][4 k]`, `k` padded to a multiple of 4
/// and `n` to a multiple of [`PANEL`] with zeros. `vpdpbusd` multiplies
/// unsigned activation bytes by *signed* weight bytes, so each weight is
/// stored as `w ^ 0x80` (`w - 128` as `i8`); the kernel adds `128 · Σa` back,
/// which makes the integer sums exactly `Σ a · w`, the same integers as the
/// `i16` kernel.
#[derive(Debug, Clone)]
pub struct PackedU8 {
    k: usize,
    kp: usize,
    n: usize,
    data: Vec<u8>,
}

impl PackedU8 {
    /// Packs `weight_nt` (`[n, k]`, row-major: one row per output column).
    pub fn pack(weight_nt: &[u8], k: usize, n: usize) -> Self {
        assert_eq!(weight_nt.len(), n * k);

        assert!(
            k <= PACKED_MAX_K,
            "packed u8 kernel k={k} exceeds {PACKED_MAX_K}"
        );
        let kp = k.div_ceil(K_GROUP) * K_GROUP;
        let panels = n.div_ceil(PANEL);
        let mut data = vec![0x80u8; panels * kp * PANEL];
        for p in 0..panels {
            for c in 0..PANEL {
                let col = p * PANEL + c;
                if col >= n {
                    continue;
                }
                let w = &weight_nt[col * k..(col + 1) * k];
                for (row, &v) in w.iter().enumerate() {
                    let (kg, kk) = (row / K_GROUP, row % K_GROUP);
                    data[((p * (kp / K_GROUP) + kg) * PANEL + c) * K_GROUP + kk] = v ^ 0x80;
                }
            }
        }
        Self { k, kp, n, data }
    }

    /// Whether the current SIMD level runs the packed kernel on a layer with
    /// inner dimension `k`. Layers pack their weights only when it does.
    pub fn supported(k: usize) -> bool {
        if k > PACKED_MAX_K {
            return false;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            level().as_avx512().is_some()
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            false
        }
    }

    /// Resident bytes of the packed copy.
    pub fn bytes(&self) -> usize {
        self.data.len()
    }

    fn panel(&self, p: usize) -> &[u8] {
        let len = self.kp * PANEL;
        &self.data[p * len..(p + 1) * len]
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod dot_u8i8 {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;
    use std::cell::RefCell;

    use fearless_simd::{f32x16, i32x16, prelude::*, u8x64, Avx512};
    #[cfg(feature = "parallel")]
    use rayon::prelude::*;

    use super::{
        apply_epilogue_rows, row_qp, rows_qp, Epilogue, PackedU8, QuantParams, K_GROUP, PANEL,
    };

    /// Rows per register tile: 4 rows × 4 registers = 16 accumulators.
    const MR: usize = 4;

    thread_local! {
        /// The activations as bytes, `k` padded to `kp`; reused across calls.
        static QA_U8: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    }

    fearless_simd::kernel!(
        /// `tile[r][c] = Σ_k a[r][k] · (w[k][c] - 128)` over one panel.
        #[inline]
        fn tile<const R: usize>(
            t: Avx512,
            rows: &[u8],
            kp: usize,
            panel: &[u8],
            out: &mut [[i32; PANEL]; MR],
        ) {
            let mut acc = [[_mm512_setzero_si512(); 4]; R];
            let a_rows: [&[u8]; R] = core::array::from_fn(|r| &rows[r * kp..(r + 1) * kp]);
            for (kg, wg) in panel
                .as_chunks::<{ PANEL * K_GROUP }>()
                .0
                .iter()
                .enumerate()
            {
                let w0: __m512i = u8x64::from_slice(t, &wg[0..64]).into();
                let w1: __m512i = u8x64::from_slice(t, &wg[64..128]).into();
                let w2: __m512i = u8x64::from_slice(t, &wg[128..192]).into();
                let w3: __m512i = u8x64::from_slice(t, &wg[192..256]).into();
                let o = kg * K_GROUP;
                for (acc_r, ar) in acc.iter_mut().zip(&a_rows) {
                    let four: [u8; 4] = ar[o..o + K_GROUP].try_into().unwrap();
                    let a = _mm512_set1_epi32(i32::from_le_bytes(four));
                    acc_r[0] = _mm512_dpbusd_epi32(acc_r[0], a, w0);
                    acc_r[1] = _mm512_dpbusd_epi32(acc_r[1], a, w1);
                    acc_r[2] = _mm512_dpbusd_epi32(acc_r[2], a, w2);
                    acc_r[3] = _mm512_dpbusd_epi32(acc_r[3], a, w3);
                }
            }
            for (acc_r, out_r) in acc.iter().zip(out.iter_mut()) {
                for (j, &v) in acc_r.iter().enumerate() {
                    let v: i32x16<Avx512> = v.simd_into(t);
                    v.store_slice(&mut out_r[j * 16..(j + 1) * 16]);
                }
            }
        }
    );

    /// The integer and float parts of one multiply that every block shares.
    #[derive(Clone, Copy)]
    struct Job<'a> {
        t: Avx512,
        qa: &'a [u8],
        kp: usize,
        row_sums: &'a [i32],
        a_qp: &'a [QuantParams],
        zw: i32,
        w_scale: f32,
        packed: &'a PackedU8,
        w_col_sums: &'a [i32],
        bias: Option<&'a [f32]>,
        epilogue: Epilogue,
    }

    impl Job<'_> {
        /// `dst[c] = ((acc[c] + base - za·Σw[c]) as f32) · scale + bias[c]`,
        /// 16 columns at a time. The integer is exact in `i32` (see
        /// [`linear`]) and converts with the same rounding as the scalar
        /// form; multiply and add stay separate (no FMA), so the result has
        /// the same bits as the `i16` kernel's.
        #[inline(always)]
        fn dequant(
            &self,
            acc: &[i32; PANEL],
            (base, za, scale): (i32, i32, f32),
            col0: usize,
            dst: &mut [f32],
        ) {
            let t = self.t;
            let cols = dst.len();
            let vbase = i32x16::splat(t, base);
            let vza = i32x16::splat(t, za);
            let vscale = f32x16::splat(t, scale);
            let mut c = 0;
            while c + 16 <= cols {
                let a = i32x16::from_slice(t, &acc[c..c + 16]);
                let cs = i32x16::from_slice(t, &self.w_col_sums[col0 + c..col0 + c + 16]);
                let v = a + vbase - vza * cs;
                let mut f = v.to_float::<f32x16<Avx512>>() * vscale;
                if let Some(b) = self.bias {
                    f += f32x16::from_slice(t, &b[col0 + c..col0 + c + 16]);
                }
                f.store_slice(&mut dst[c..c + 16]);
                c += 16;
            }
            for (cc, d) in dst.iter_mut().enumerate().skip(c) {
                let col = col0 + cc;
                let v = acc[cc] + base - za * self.w_col_sums[col];
                *d = (v as f32) * scale + self.bias.map_or(0.0, |b| b[col]);
            }
        }

        /// Panels `panels` of every row into `out`, a row-major buffer of
        /// row stride `ld` whose column 0 is output column `col_base`, then
        /// the epilogue over `out`.
        #[inline(always)]
        fn panels(
            &self,
            panels: std::ops::Range<usize>,
            out: &mut [f32],
            ld: usize,
            col_base: usize,
        ) {
            let n = self.packed.n;
            let kp = self.kp;
            let rows = self.row_sums.len();
            let mut tile_buf = [[0i32; PANEL]; MR];
            for p in panels {
                let col0 = p * PANEL;
                let cols = PANEL.min(n - col0);
                let panel = self.packed.panel(p);
                let mut r = 0;
                while r < rows {
                    let mr = MR.min(rows - r);
                    let a = &self.qa[r * kp..(r + mr) * kp];
                    match mr {
                        4 => tile::<4>(self.t, a, kp, panel, &mut tile_buf),
                        3 => tile::<3>(self.t, a, kp, panel, &mut tile_buf),
                        2 => tile::<2>(self.t, a, kp, panel, &mut tile_buf),
                        _ => tile::<1>(self.t, a, kp, panel, &mut tile_buf),
                    }
                    for (rr, acc) in tile_buf.iter().enumerate().take(mr) {
                        let row = r + rr;
                        let rs = self.row_sums[row];
                        let q = row_qp(self.a_qp, row);
                        let za = i32::from(q.zero_point);
                        // `d = Σ a·(w - 128) + 128·Σa = Σ a·w`, then the zero
                        // points: `d - zw·Σa + K·za·zw - za·Σw`.
                        let k_za_zw = self.packed.k as i32 * za * self.zw;
                        let base = 128 * rs + k_za_zw - self.zw * rs;
                        let o = row * ld + col0 - col_base;
                        let terms = (base, za, q.scale * self.w_scale);
                        self.dequant(acc, terms, col0, &mut out[o..o + cols]);
                    }
                    r += mr;
                }
            }
            apply_epilogue_rows(self.t, out, self.epilogue);
        }
    }

    /// Minimum `m · k · n` before a multiply with fewer rows than
    /// `4 · threads` (a short query) is split across threads by column
    /// panels. Below it one thread is faster: measured on the eval corpus
    /// at 1M, 3M and 8M (`examples/embed_bench.rs`).
    #[cfg(feature = "parallel")]
    const PANEL_SPLIT_MACS: usize = 3_000_000;

    thread_local! {
        /// Per-panel results of a multiply split across threads.
        static PANEL_OUT: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    }

    /// [`super::linear_u8_prequant_i16`] on the packed weights.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn linear(
        t: Avx512,
        qa_i16: &[i16],
        row_sums: &[i32],
        a_qp: &[QuantParams],
        w_qp: QuantParams,
        packed: &PackedU8,
        w_col_sums: &[i32],
        bias: Option<&[f32]>,
        m: usize,
        epilogue: Epilogue,
        out: &mut [f32],
    ) {
        let (k, kp, n) = (packed.k, packed.kp, packed.n);
        QA_U8.with_borrow_mut(|qa| {
            qa.clear();
            qa.resize(m * kp, 0);
            for (dst, src) in qa.chunks_exact_mut(kp).zip(qa_i16.chunks_exact(k)) {
                // Values are `0..=255` by construction.
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d = s as u8;
                }
            }
            // Every partial sum of the epilogue stays below
            // `(255·128 + 255·128 + 255·255)·k < 2^31` for
            // `k <= PACKED_MAX_K`, so it is exact in `i32`.
            let job = Job {
                t,
                qa,
                kp,
                row_sums: &row_sums[..m],
                a_qp,
                zw: i32::from(w_qp.zero_point),
                w_scale: w_qp.scale,
                packed,
                w_col_sums,
                bias,
                epilogue,
            };
            let panels = n.div_ceil(PANEL);
            #[cfg(feature = "parallel")]
            let threads = rayon::current_num_threads().max(1);
            // Enough rows for every thread: split by row blocks, which
            // writes `out` directly.
            #[cfg(feature = "parallel")]
            if m >= 4 * threads
                && m.saturating_mul(k).saturating_mul(n) >= super::PARALLEL_MAC_THRESHOLD
            {
                let block_rows = (m.div_ceil(threads).div_ceil(MR) * MR).clamp(MR, 32);
                out.par_chunks_mut(block_rows * n)
                    .zip(job.row_sums.par_chunks(block_rows))
                    .enumerate()
                    .for_each(|(b, (out_blk, rs))| {
                        let m0 = b * block_rows;
                        let sub = Job {
                            qa: &job.qa[m0 * kp..(m0 + rs.len()) * kp],
                            row_sums: rs,
                            a_qp: rows_qp(job.a_qp, m0, m0 + rs.len()),
                            ..job
                        };
                        t.vectorize(
                            #[inline(always)]
                            || sub.panels(0..panels, out_blk, n, 0),
                        );
                    });
                return;
            }
            // Few rows (a short query): split by column panels.
            #[cfg(feature = "parallel")]
            if panels > 1 && m.saturating_mul(k).saturating_mul(n) >= PANEL_SPLIT_MACS {
                // Each task writes one panel's `[m, 64]` block, contiguous,
                // so the split needs no shared mutable output; the blocks
                // are then copied into place.
                PANEL_OUT.with_borrow_mut(|tmp| {
                    tmp.clear();
                    tmp.resize(panels * m * PANEL, 0.0);
                    tmp.par_chunks_mut(m * PANEL)
                        .enumerate()
                        .for_each(|(p, blk)| {
                            t.vectorize(
                                #[inline(always)]
                                || job.panels(p..p + 1, blk, PANEL, p * PANEL),
                            );
                        });
                    for (p, blk) in tmp.chunks_exact(m * PANEL).enumerate() {
                        let col0 = p * PANEL;
                        let cols = PANEL.min(n - col0);
                        for (dst, src) in out.chunks_exact_mut(n).zip(blk.as_chunks::<PANEL>().0) {
                            dst[col0..col0 + cols].copy_from_slice(&src[..cols]);
                        }
                    }
                });
                return;
            }
            t.vectorize(
                #[inline(always)]
                || job.panels(0..panels, out, n, 0),
            );
        });
    }
}

// ---------------------------------------------------------------------------
// Normalization: LayerNorm, Fused Add+LayerNorm, RMSNorm, Fused Add+RMSNorm
// ---------------------------------------------------------------------------

/// LayerNorm in place over `x` (length `hidden`):
/// `y_i = (x_i - mean) / sqrt(var + eps) * gamma_i + beta_i`.
pub fn layer_norm_in_place(x: &mut [f32], gamma: &[f32], beta: &[f32], eps: f32) {
    debug_assert_eq!(x.len(), gamma.len());
    debug_assert_eq!(x.len(), beta.len());
    dispatch!(level(), simd => layer_norm_kernel(simd, x, gamma, beta, eps))
}

#[inline(always)]
fn layer_norm_kernel<S: Simd>(simd: S, x: &mut [f32], gamma: &[f32], beta: &[f32], eps: f32) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let w = S::f32s::LEN;

    let mut vsum = S::f32s::splat(simd, 0.0);
    let mut chunks = x.chunks_exact(w);
    for c in &mut chunks {
        vsum += S::f32s::from_slice(simd, c);
    }
    let mut sum = vsum.reduce_sum();
    for &v in chunks.remainder() {
        sum += v;
    }
    let mean = sum / (n as f32);
    let vmean = S::f32s::splat(simd, mean);

    let mut vvar = S::f32s::splat(simd, 0.0);
    let mut chunks = x.chunks_exact(w);
    for c in &mut chunks {
        let d = S::f32s::from_slice(simd, c) - vmean;
        vvar = d.mul_add(d, vvar);
    }
    let mut var = vvar.reduce_sum();
    for &v in chunks.remainder() {
        let d = v - mean;
        var += d * d;
    }
    let inv_std = 1.0 / (var / (n as f32) + eps).sqrt();
    let vinv = S::f32s::splat(simd, inv_std);

    let mut xc = x.chunks_exact_mut(w);
    let mut gc = gamma.chunks_exact(w);
    let mut bc = beta.chunks_exact(w);
    for ((xr, gr), br) in (&mut xc).zip(&mut gc).zip(&mut bc) {
        let v = (S::f32s::from_slice(simd, xr) - vmean) * vinv;
        let g = S::f32s::from_slice(simd, gr);
        let b = S::f32s::from_slice(simd, br);
        v.mul_add(g, b).store_slice(xr);
    }
    for ((xr, &g), &b) in xc
        .into_remainder()
        .iter_mut()
        .zip(gc.remainder())
        .zip(bc.remainder())
    {
        *xr = (*xr - mean) * inv_std * g + b;
    }
}

/// Fused residual add + LayerNorm: `out = LayerNorm(a + b)`.
pub fn add_layer_norm(
    a: &[f32],
    b: &[f32],
    gamma: &[f32],
    beta: &[f32],
    eps: f32,
    out: &mut [f32],
) {
    let h = gamma.len();
    if h == 0 || a.is_empty() {
        return;
    }
    debug_assert_eq!(beta.len(), h);
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), out.len());
    debug_assert_eq!(a.len() % h, 0);
    dispatch!(level(), simd => {
        for ((ra, rb), ro) in a
            .chunks_exact(h)
            .zip(b.chunks_exact(h))
            .zip(out.chunks_exact_mut(h))
        {
            add_slices_kernel(simd, ra, rb, ro);
            layer_norm_kernel(simd, ro, gamma, beta, eps);
        }
    });
}

/// Fused residual add + RMSNorm: `out = RmsNorm(a + b)`.
pub fn add_rms_norm(a: &[f32], b: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let h = weight.len();
    if h == 0 || a.is_empty() {
        return;
    }
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), out.len());
    debug_assert_eq!(a.len() % h, 0);
    dispatch!(level(), simd => {
        for ((ra, rb), ro) in a
            .chunks_exact(h)
            .zip(b.chunks_exact(h))
            .zip(out.chunks_exact_mut(h))
        {
            add_slices_kernel(simd, ra, rb, ro);
            rms_norm_kernel(simd, ro, weight, eps);
        }
    });
}

#[inline(always)]
fn add_slices_kernel<S: Simd>(simd: S, a: &[f32], b: &[f32], out: &mut [f32]) {
    let w = S::f32s::LEN;
    let mut ac = a.chunks_exact(w);
    let mut bc = b.chunks_exact(w);
    let mut oc = out.chunks_exact_mut(w);
    for ((ar, br), or) in (&mut ac).zip(&mut bc).zip(&mut oc) {
        (S::f32s::from_slice(simd, ar) + S::f32s::from_slice(simd, br)).store_slice(or);
    }
    for ((&av, &bv), ov) in ac
        .remainder()
        .iter()
        .zip(bc.remainder())
        .zip(oc.into_remainder())
    {
        *ov = av + bv;
    }
}

/// T5-style RMSNorm in place: `y_i = x_i / sqrt(mean(x^2) + eps) * weight_i`.
pub fn rms_norm_in_place(x: &mut [f32], weight: &[f32], eps: f32) {
    debug_assert_eq!(x.len(), weight.len());
    dispatch!(level(), simd => rms_norm_kernel(simd, x, weight, eps))
}

#[inline(always)]
fn rms_norm_kernel<S: Simd>(simd: S, x: &mut [f32], weight: &[f32], eps: f32) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let w = S::f32s::LEN;
    let mut vss = S::f32s::splat(simd, 0.0);
    let mut chunks = x.chunks_exact(w);
    for c in &mut chunks {
        let v = S::f32s::from_slice(simd, c);
        vss = v.mul_add(v, vss);
    }
    let mut ss = vss.reduce_sum();
    for &v in chunks.remainder() {
        ss += v * v;
    }
    let inv_rms = 1.0 / (ss / (n as f32) + eps).sqrt();
    let vinv = S::f32s::splat(simd, inv_rms);

    let mut xc = x.chunks_exact_mut(w);
    let mut wc = weight.chunks_exact(w);
    for (xr, wr) in (&mut xc).zip(&mut wc) {
        let v = S::f32s::from_slice(simd, xr) * vinv * S::f32s::from_slice(simd, wr);
        v.store_slice(xr);
    }
    for (xr, &wv) in xc.into_remainder().iter_mut().zip(wc.remainder()) {
        *xr = *xr * inv_rms * wv;
    }
}

// ---------------------------------------------------------------------------
// Vectorized exp, Softmax, GELU, ReLU, GEGLU
// ---------------------------------------------------------------------------

/// Fast SIMD `e^x` (~1 ULP in `[-87, 88]`, 0 below `-87.33654`), pure safe
/// `fearless_simd` using the magic-number rounding trick + Cephes polynomial.
#[inline(always)]
fn exp_f32s<S: Simd>(simd: S, x: S::f32s) -> S::f32s {
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    const MAGIC: f32 = 12_582_912.0; // 1.5 * 2^23
    const MIN_X: f32 = -87.33654;

    let lo = S::f32s::splat(simd, MIN_X);
    let hi = S::f32s::splat(simd, 88.0);
    let xc = x.max(lo).min(hi);

    let magic = S::f32s::splat(simd, MAGIC);
    let nm = xc.mul_add(S::f32s::splat(simd, LOG2E), magic);
    let n = nm - magic;
    let r = (-n).mul_add(
        S::f32s::splat(simd, LN2_LO),
        (-n).mul_add(S::f32s::splat(simd, LN2_HI), xc),
    );

    let mut p = S::f32s::splat(simd, 1.987_569_1e-4);
    p = p.mul_add(r, S::f32s::splat(simd, 1.398_199_9e-3));
    p = p.mul_add(r, S::f32s::splat(simd, 8.333_452e-3));
    p = p.mul_add(r, S::f32s::splat(simd, 4.166_579_6e-2));
    p = p.mul_add(r, S::f32s::splat(simd, 1.666_666_5e-1));
    p = p.mul_add(r, S::f32s::splat(simd, 0.5));
    let e = p.mul_add(r * r, r) + S::f32s::splat(simd, 1.0);

    let nm_bits: S::u32s = nm.bitcast();
    let magic_bits = S::u32s::splat(simd, MAGIC.to_bits());
    let bias = S::u32s::splat(simd, 127);
    let exp_bits = (nm_bits - magic_bits + bias) << 23;
    let pow2n: S::f32s = exp_bits.bitcast();
    let v = e * pow2n;

    let underflow = x.simd_lt(lo);
    underflow.select(S::f32s::splat(simd, 0.0), v)
}

/// Softmax in place over `x`. All-`-inf` rows yield all zeros instead of `NaN`.
pub fn softmax_in_place(x: &mut [f32]) {
    dispatch!(level(), simd => softmax_kernel(simd, x))
}

#[inline(always)]
fn softmax_kernel<S: Simd>(simd: S, x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let w = S::f32s::LEN;

    let mut vmax = S::f32s::splat(simd, f32::NEG_INFINITY);
    let mut chunks = x.chunks_exact(w);
    for c in &mut chunks {
        vmax = vmax.max_precise(S::f32s::from_slice(simd, c));
    }
    let mut max_val = vmax.reduce_max();
    for &v in chunks.remainder() {
        max_val = max_val.max(v);
    }
    if !max_val.is_finite() {
        x.fill(0.0);
        return;
    }
    let vmax = S::f32s::splat(simd, max_val);

    let mut vsum = S::f32s::splat(simd, 0.0);
    let mut chunks = x.chunks_exact_mut(w);
    for c in &mut chunks {
        let e = exp_f32s(simd, S::f32s::from_slice(simd, c) - vmax);
        e.store_slice(c);
        vsum += e;
    }
    let mut sum = vsum.reduce_sum();
    for v in chunks.into_remainder() {
        let e = (*v - max_val).exp();
        *v = e;
        sum += e;
    }

    let inv_sum = 1.0 / sum;
    let vinv = S::f32s::splat(simd, inv_sum);
    let mut chunks = x.chunks_exact_mut(w);
    for c in &mut chunks {
        (S::f32s::from_slice(simd, c) * vinv).store_slice(c);
    }
    for v in chunks.into_remainder() {
        *v *= inv_sum;
    }
}

/// Fast SIMD `erf(x)` (~1.5e-7 max abs error on `[-5, 5]`).
#[inline(always)]
fn erf_f32s<S: Simd>(simd: S, x: S::f32s) -> S::f32s {
    let a = x.abs();
    let t = a * a;

    let mut p = S::f32s::splat(simd, 7.933_494e-5);
    p = p.mul_add(t, S::f32s::splat(simd, -8.034_846_4e-4));
    p = p.mul_add(t, S::f32s::splat(simd, 5.191_218_6e-3));
    p = p.mul_add(t, S::f32s::splat(simd, -2.685_54e-2));
    p = p.mul_add(t, S::f32s::splat(simd, 1.128_362_6e-1));
    p = p.mul_add(t, S::f32s::splat(simd, -3.761_263e-1));
    p = p.mul_add(t, S::f32s::splat(simd, std::f32::consts::FRAC_2_SQRT_PI));
    let small = a * p;

    let mut q = S::f32s::splat(simd, -4.104_853_7e-8);
    q = q.mul_add(a, S::f32s::splat(simd, 9.603_848e-7));
    q = q.mul_add(a, S::f32s::splat(simd, -8.218_798e-6));
    q = q.mul_add(a, S::f32s::splat(simd, 1.227_925_1e-5));
    q = q.mul_add(a, S::f32s::splat(simd, 3.765_638_4e-4));
    q = q.mul_add(a, S::f32s::splat(simd, -4.206_083e-3));
    q = q.mul_add(a, S::f32s::splat(simd, 2.548_406_8e-2));
    q = q.mul_add(a, S::f32s::splat(simd, -1.090_252_5e-1));
    q = q.mul_add(a, S::f32s::splat(simd, -6.325_818_3e-1));
    q = q.mul_add(a, S::f32s::splat(simd, -1.129_922));
    q = q.mul_add(a, S::f32s::splat(simd, 2.640_036e-4));
    let one = S::f32s::splat(simd, 1.0);
    let large = one - exp_f32s(simd, q);

    let lt1 = a.simd_lt(one);
    let lt4 = a.simd_lt(S::f32s::splat(simd, 4.0));
    let r = lt1.select(small, lt4.select(large, one));
    r.copysign(x)
}

/// Exact erf-based GELU in place: `0.5 * x * (1 + erf(x / sqrt(2)))`.
pub fn gelu_in_place(x: &mut [f32]) {
    dispatch!(level(), simd => gelu_kernel(simd, x))
}

#[inline(always)]
fn gelu_kernel<S: Simd>(simd: S, x: &mut [f32]) {
    let w = S::f32s::LEN;
    let inv_sqrt2 = S::f32s::splat(simd, std::f32::consts::FRAC_1_SQRT_2);
    let one = S::f32s::splat(simd, 1.0);
    let half = S::f32s::splat(simd, 0.5);

    let mut chunks = x.chunks_exact_mut(w);
    for c in &mut chunks {
        let v = S::f32s::from_slice(simd, c);
        let e = erf_f32s(simd, v * inv_sqrt2);
        (v * (e + one) * half).store_slice(c);
    }
    for v in chunks.into_remainder() {
        *v = gelu_scalar(*v);
    }
}

#[inline(always)]
fn gelu_scalar(x: f32) -> f32 {
    let s = x * std::f32::consts::FRAC_1_SQRT_2;
    let a = s.abs();
    let e = if a < 1.0 {
        let t = a * a;
        let mut p = 7.933_494e-5f32;
        p = p.mul_add(t, -8.034_846_4e-4);
        p = p.mul_add(t, 5.191_218_6e-3);
        p = p.mul_add(t, -2.685_54e-2);
        p = p.mul_add(t, 1.128_362_6e-1);
        p = p.mul_add(t, -3.761_263e-1);
        p = p.mul_add(t, std::f32::consts::FRAC_2_SQRT_PI);
        (a * p).copysign(s)
    } else if a < 4.0 {
        let mut q = -4.104_853_7e-8f32;
        q = q.mul_add(a, 9.603_848e-7);
        q = q.mul_add(a, -8.218_798e-6);
        q = q.mul_add(a, 1.227_925_1e-5);
        q = q.mul_add(a, 3.765_638_4e-4);
        q = q.mul_add(a, -4.206_083e-3);
        q = q.mul_add(a, 2.548_406_8e-2);
        q = q.mul_add(a, -1.090_252_5e-1);
        q = q.mul_add(a, -6.325_818_3e-1);
        q = q.mul_add(a, -1.129_922);
        q = q.mul_add(a, 2.640_036e-4);
        (1.0 - q.exp()).copysign(s)
    } else {
        1.0f32.copysign(s)
    };
    0.5 * x * (1.0 + e)
}

/// ReLU in place: `max(x, 0)` (used by T5 FFN).
pub fn relu_in_place(x: &mut [f32]) {
    dispatch!(level(), simd => relu_kernel(simd, x))
}

#[inline(always)]
fn relu_kernel<S: Simd>(simd: S, x: &mut [f32]) {
    let w = S::f32s::LEN;
    let zero = S::f32s::splat(simd, 0.0);
    let mut chunks = x.chunks_exact_mut(w);
    for c in &mut chunks {
        S::f32s::from_slice(simd, c).max(zero).store_slice(c);
    }
    for v in chunks.into_remainder() {
        *v = v.max(0.0);
    }
}

/// GEGLU activation (used by JinaBERT reranker): `out[i] = gelu(gate[i]) * up[i]`.
pub fn geglu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    debug_assert_eq!(gate.len(), up.len());
    debug_assert_eq!(gate.len(), out.len());
    dispatch!(level(), simd => geglu_kernel(simd, gate, up, out))
}

#[inline(always)]
fn geglu_kernel<S: Simd>(simd: S, gate: &[f32], up: &[f32], out: &mut [f32]) {
    let w = S::f32s::LEN;
    let inv_sqrt2 = S::f32s::splat(simd, std::f32::consts::FRAC_1_SQRT_2);
    let one = S::f32s::splat(simd, 1.0);
    let half = S::f32s::splat(simd, 0.5);

    let mut gc = gate.chunks_exact(w);
    let mut uc = up.chunks_exact(w);
    let mut oc = out.chunks_exact_mut(w);
    for ((g, u), o) in (&mut gc).zip(&mut uc).zip(&mut oc) {
        let vg = S::f32s::from_slice(simd, g);
        let vu = S::f32s::from_slice(simd, u);
        let e = erf_f32s(simd, vg * inv_sqrt2);
        let gelu_g = vg * (e + one) * half;
        (gelu_g * vu).store_slice(o);
    }
    for ((&g, &u), o) in gc
        .remainder()
        .iter()
        .zip(uc.remainder())
        .zip(oc.into_remainder())
    {
        *o = gelu_scalar(g) * u;
    }
}

// ---------------------------------------------------------------------------
// Scaled Dot-Product Attention (zero-allocation scratch) & Mean Pooling
// ---------------------------------------------------------------------------

/// Minimum per-head scratch floats required by [`multi_head_attention`].
///
/// Sized for `np = ceil(seq_len / 64) * 64` (covers up to AVX-512 `4 * 16 = 64`
/// key blocks): `kt[head_dim, np] + vh[seq_len, head_dim] + scores[4, np]`.
pub fn attention_scratch_len(seq_len: usize, head_dim: usize) -> usize {
    let np = seq_len.div_ceil(64) * 64;
    head_dim * np + seq_len * head_dim + 4 * np
}

/// Recommended scratch floats for zero-allocation parallel [`multi_head_attention`].
///
/// Allocates `heads` disjoint output buffers `[seq_len, head_dim]` plus `heads`
/// disjoint per-head scratch regions so every layer runs with zero heap allocations.
pub fn attention_scratch_len_parallel(seq_len: usize, heads: usize, head_dim: usize) -> usize {
    let per_head = attention_scratch_len(seq_len, head_dim);
    #[cfg(feature = "parallel")]
    {
        if heads >= 2 {
            return heads * (seq_len * head_dim + per_head);
        }
    }
    let _ = heads;
    per_head
}

/// Multi-head scaled dot-product attention on `[seq, hidden]` Q, K, V buffers.
///
/// Uses transposed-K `4 query rows × 2*w keys` outer-product FMA register
/// blocking (zero horizontal reductions in `Q @ K^T`, 4× reuse of `K` and `V`),
/// inlined SIMD softmax, and head-level parallelism under `feature = "parallel"`.
#[allow(clippy::too_many_arguments)]
pub fn multi_head_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    heads: usize,
    head_dim: usize,
    attn_bias: Option<&[f32]>,
    scratch: &mut [f32],
    out: &mut [f32],
) {
    let hidden = heads * head_dim;
    assert_eq!(q.len(), seq_len * hidden);
    assert_eq!(k.len(), seq_len * hidden);
    assert_eq!(v.len(), seq_len * hidden);
    assert_eq!(out.len(), seq_len * hidden);
    assert!(scratch.len() >= attention_scratch_len(seq_len, head_dim));
    if let Some(bias) = attn_bias {
        assert_eq!(bias.len(), heads * seq_len * seq_len);
    }
    if seq_len == 0 || heads == 0 || head_dim == 0 {
        return;
    }

    let level = level();

    #[cfg(feature = "parallel")]
    if heads >= 2 && seq_len >= 16 {
        // Compute each head into a contiguous `[seq_len, head_dim]` buffer in
        // parallel, then scatter into `[seq_len, hidden]` (zero unsafe!).
        let head_elems = seq_len * head_dim;
        let per_head_scratch = attention_scratch_len(seq_len, head_dim);
        let need_total = heads * (head_elems + per_head_scratch);
        let mut fallback_buf;
        let buf: &mut [f32] = if scratch.len() >= need_total {
            &mut scratch[..need_total]
        } else {
            fallback_buf = vec![0.0f32; need_total];
            &mut fallback_buf
        };
        let (head_outs, all_scratches) = buf.split_at_mut(heads * head_elems);
        head_outs
            .par_chunks_exact_mut(head_elems)
            .zip(all_scratches.par_chunks_exact_mut(per_head_scratch))
            .enumerate()
            .for_each(|(h, (h_out, local_scratch))| {
                let bias_head =
                    attn_bias.map(|b| &b[h * seq_len * seq_len..(h + 1) * seq_len * seq_len]);
                dispatch!(level, simd => {
                    attn_head_blocked_kernel(
                        simd,
                        q,
                        k,
                        v,
                        seq_len,
                        hidden,
                        h * head_dim,
                        head_dim,
                        bias_head,
                        local_scratch,
                        h_out,
                        head_dim,
                        0,
                    );
                });
            });
        for i in 0..seq_len {
            let dst_row = &mut out[i * hidden..(i + 1) * hidden];
            for h in 0..heads {
                let src =
                    &head_outs[h * head_elems + i * head_dim..h * head_elems + (i + 1) * head_dim];
                dst_row[h * head_dim..(h + 1) * head_dim].copy_from_slice(src);
            }
        }
        return;
    }

    dispatch!(level, simd => {
        for h in 0..heads {
            let bias_head =
                attn_bias.map(|b| &b[h * seq_len * seq_len..(h + 1) * seq_len * seq_len]);
            attn_head_blocked_kernel(
                simd,
                q,
                k,
                v,
                seq_len,
                hidden,
                h * head_dim,
                head_dim,
                bias_head,
                scratch,
                out,
                hidden,
                h * head_dim,
            );
        }
    });
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn attn_head_blocked_kernel<S: Simd>(
    simd: S,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq: usize,
    hidden: usize,
    hoff: usize,
    hd: usize,
    bias_head: Option<&[f32]>,
    scratch: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
    out_off: usize,
) {
    let w = S::f32s::LEN;
    let kstep = 2 * w;
    let np = seq.div_ceil(kstep) * kstep;
    let (kt, rest) = scratch.split_at_mut(hd * np);
    let (vh, rest) = rest.split_at_mut(seq * hd);
    let scores = &mut rest[..4 * np];
    let scale = 1.0 / (hd as f32).sqrt();
    let vscale = S::f32s::splat(simd, scale);

    // Pack K transposed `[hd, np]` and V `[seq, hd]`.
    for j in 0..seq {
        let src = &k[j * hidden + hoff..j * hidden + hoff + hd];
        for c in 0..hd {
            kt[c * np + j] = src[c];
        }
        vh[j * hd..(j + 1) * hd].copy_from_slice(&v[j * hidden + hoff..j * hidden + hoff + hd]);
    }
    for c in 0..hd {
        kt[c * np + seq..c * np + np].fill(0.0);
    }

    // 4 query rows at a time.
    let mut i0 = 0;
    while i0 + 4 <= seq {
        let q0 = &q[i0 * hidden + hoff..i0 * hidden + hoff + hd];
        let q1 = &q[(i0 + 1) * hidden + hoff..(i0 + 1) * hidden + hoff + hd];
        let q2 = &q[(i0 + 2) * hidden + hoff..(i0 + 2) * hidden + hoff + hd];
        let q3 = &q[(i0 + 3) * hidden + hoff..(i0 + 3) * hidden + hoff + hd];

        // Q @ K^T: 4 rows x 2*w keys (8 accs, zero spills on AVX2).
        for j0 in (0..np).step_by(kstep) {
            let (mut a00, mut a01) = (S::f32s::splat(simd, 0.0), S::f32s::splat(simd, 0.0));
            let (mut a10, mut a11) = (S::f32s::splat(simd, 0.0), S::f32s::splat(simd, 0.0));
            let (mut a20, mut a21) = (S::f32s::splat(simd, 0.0), S::f32s::splat(simd, 0.0));
            let (mut a30, mut a31) = (S::f32s::splat(simd, 0.0), S::f32s::splat(simd, 0.0));

            for c in 0..hd {
                let kv0 = S::f32s::from_slice(simd, &kt[c * np + j0..c * np + j0 + w]);
                let kv1 = S::f32s::from_slice(simd, &kt[c * np + j0 + w..c * np + j0 + kstep]);
                let s0 = S::f32s::splat(simd, q0[c]);
                let s1 = S::f32s::splat(simd, q1[c]);
                let s2 = S::f32s::splat(simd, q2[c]);
                let s3 = S::f32s::splat(simd, q3[c]);
                a00 = s0.mul_add(kv0, a00);
                a01 = s0.mul_add(kv1, a01);
                a10 = s1.mul_add(kv0, a10);
                a11 = s1.mul_add(kv1, a11);
                a20 = s2.mul_add(kv0, a20);
                a21 = s2.mul_add(kv1, a21);
                a30 = s3.mul_add(kv0, a30);
                a31 = s3.mul_add(kv1, a31);
            }
            (a00 * vscale).store_slice(&mut scores[j0..j0 + w]);
            (a01 * vscale).store_slice(&mut scores[j0 + w..j0 + kstep]);
            (a10 * vscale).store_slice(&mut scores[np + j0..np + j0 + w]);
            (a11 * vscale).store_slice(&mut scores[np + j0 + w..np + j0 + kstep]);
            (a20 * vscale).store_slice(&mut scores[2 * np + j0..2 * np + j0 + w]);
            (a21 * vscale).store_slice(&mut scores[2 * np + j0 + w..2 * np + j0 + kstep]);
            (a30 * vscale).store_slice(&mut scores[3 * np + j0..3 * np + j0 + w]);
            (a31 * vscale).store_slice(&mut scores[3 * np + j0 + w..3 * np + j0 + kstep]);
        }

        // Optional additive bias + inlined SIMD softmax for the 4 rows.
        for r in 0..4 {
            let row = &mut scores[r * np..r * np + seq];
            if let Some(bh) = bias_head {
                let brow = &bh[(i0 + r) * seq..(i0 + r + 1) * seq];
                add_in_place_kernel(simd, row, brow);
            }
            softmax_kernel(simd, row);
        }

        // P @ V: 4 rows x 2*w dims at a time.
        let mut d0 = 0;
        while d0 + kstep <= hd {
            let (mut o00, mut o01) = (S::f32s::splat(simd, 0.0), S::f32s::splat(simd, 0.0));
            let (mut o10, mut o11) = (S::f32s::splat(simd, 0.0), S::f32s::splat(simd, 0.0));
            let (mut o20, mut o21) = (S::f32s::splat(simd, 0.0), S::f32s::splat(simd, 0.0));
            let (mut o30, mut o31) = (S::f32s::splat(simd, 0.0), S::f32s::splat(simd, 0.0));
            for j in 0..seq {
                let vj0 = S::f32s::from_slice(simd, &vh[j * hd + d0..j * hd + d0 + w]);
                let vj1 = S::f32s::from_slice(simd, &vh[j * hd + d0 + w..j * hd + d0 + kstep]);
                let p0 = S::f32s::splat(simd, scores[j]);
                let p1 = S::f32s::splat(simd, scores[np + j]);
                let p2 = S::f32s::splat(simd, scores[2 * np + j]);
                let p3 = S::f32s::splat(simd, scores[3 * np + j]);
                o00 = p0.mul_add(vj0, o00);
                o01 = p0.mul_add(vj1, o01);
                o10 = p1.mul_add(vj0, o10);
                o11 = p1.mul_add(vj1, o11);
                o20 = p2.mul_add(vj0, o20);
                o21 = p2.mul_add(vj1, o21);
                o30 = p3.mul_add(vj0, o30);
                o31 = p3.mul_add(vj1, o31);
            }
            let r0 = i0 * out_stride + out_off + d0;
            let r1 = (i0 + 1) * out_stride + out_off + d0;
            let r2 = (i0 + 2) * out_stride + out_off + d0;
            let r3 = (i0 + 3) * out_stride + out_off + d0;
            o00.store_slice(&mut out[r0..r0 + w]);
            o01.store_slice(&mut out[r0 + w..r0 + kstep]);
            o10.store_slice(&mut out[r1..r1 + w]);
            o11.store_slice(&mut out[r1 + w..r1 + kstep]);
            o20.store_slice(&mut out[r2..r2 + w]);
            o21.store_slice(&mut out[r2 + w..r2 + kstep]);
            o30.store_slice(&mut out[r3..r3 + w]);
            o31.store_slice(&mut out[r3 + w..r3 + kstep]);
            d0 += kstep;
        }
        if d0 < hd {
            for r in 0..4 {
                let dst = &mut out
                    [(i0 + r) * out_stride + out_off + d0..(i0 + r) * out_stride + out_off + hd];
                dst.fill(0.0);
                let srow = &scores[r * np..r * np + seq];
                for (j, &p) in srow.iter().enumerate() {
                    axpy_f32_kernel(simd, dst, p, &vh[j * hd + d0..j * hd + hd]);
                }
            }
        }
        i0 += 4;
    }

    // Tail 1..3 query rows.
    while i0 < seq {
        let qi = &q[i0 * hidden + hoff..i0 * hidden + hoff + hd];
        for j0 in (0..np).step_by(kstep) {
            let (mut a0, mut a1) = (S::f32s::splat(simd, 0.0), S::f32s::splat(simd, 0.0));
            for c in 0..hd {
                let kv0 = S::f32s::from_slice(simd, &kt[c * np + j0..c * np + j0 + w]);
                let kv1 = S::f32s::from_slice(simd, &kt[c * np + j0 + w..c * np + j0 + kstep]);
                let s = S::f32s::splat(simd, qi[c]);
                a0 = s.mul_add(kv0, a0);
                a1 = s.mul_add(kv1, a1);
            }
            (a0 * vscale).store_slice(&mut scores[j0..j0 + w]);
            (a1 * vscale).store_slice(&mut scores[j0 + w..j0 + kstep]);
        }
        let row = &mut scores[..seq];
        if let Some(bh) = bias_head {
            add_in_place_kernel(simd, row, &bh[i0 * seq..(i0 + 1) * seq]);
        }
        softmax_kernel(simd, row);
        let dst = &mut out[i0 * out_stride + out_off..i0 * out_stride + out_off + hd];
        dst.fill(0.0);
        for (j, &p) in row.iter().enumerate() {
            axpy_f32_kernel(simd, dst, p, &vh[j * hd..(j + 1) * hd]);
        }
        i0 += 1;
    }
}

/// Mean pool `[seq_len, hidden]` rows and L2-normalize into `out[hidden]`.
pub fn mean_pool_l2(rows: &[f32], seq_len: usize, hidden: usize, out: &mut [f32]) {
    debug_assert_eq!(rows.len(), seq_len * hidden);
    debug_assert_eq!(out.len(), hidden);
    out.fill(0.0);
    if seq_len == 0 || hidden == 0 {
        return;
    }
    let inv_len = 1.0 / (seq_len as f32);
    dispatch!(level(), simd => {
        for row in rows.chunks_exact(hidden) {
            axpy_f32_kernel(simd, out, inv_len, row);
        }
        let norm = dot_f32_kernel(simd, out, out).sqrt() + 1e-12;
        scale_in_place_kernel(simd, out, 1.0 / norm);
    });
}

#[inline(always)]
fn scale_in_place_kernel<S: Simd>(simd: S, x: &mut [f32], scale: f32) {
    let w = S::f32s::LEN;
    let vs = S::f32s::splat(simd, scale);
    let mut chunks = x.chunks_exact_mut(w);
    for c in &mut chunks {
        (S::f32s::from_slice(simd, c) * vs).store_slice(c);
    }
    for v in chunks.into_remainder() {
        *v *= scale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth(len: usize, seed: usize) -> Vec<f32> {
        (0..len)
            .map(|i| (((i * 37 + seed * 17) % 101) as f32 - 50.0) / 13.0)
            .collect()
    }

    #[test]
    fn dot_f32_matches_scalar() {
        for len in [0, 1, 7, 16, 32, 65, 384, 513] {
            let a = synth(len, 1);
            let b = synth(len, 2);
            let want: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            let got = dot_f32(&a, &b);
            assert!(
                (got - want).abs() < 1e-3,
                "len={len}: got={got}, want={want}"
            );
        }
    }

    #[test]
    fn dot_u8_i32_is_exact() {
        for len in [0, 1, 15, 16, 31, 32, 63, 64, 384, 1536] {
            let a: Vec<u8> = (0..len).map(|i| ((i * 73 + 11) % 256) as u8).collect();
            let b: Vec<u8> = (0..len).map(|i| ((i * 41 + 29) % 256) as u8).collect();
            let want: i32 = a
                .iter()
                .zip(&b)
                .map(|(&x, &y)| i32::from(x) * i32::from(y))
                .sum();
            let got = dot_u8_i32(&a, &b);
            assert_eq!(got, want, "len={len}");
        }
    }

    #[test]
    fn linear_f32_and_u8_match_reference_and_fused_epilogue() {
        for m in [1, 2, 5] {
            let (k, n) = (48, 21);
            let x = synth(m * k, 3);
            let w = synth(n * k, 4);
            let bias = synth(n, 5);

            let mut got_f32 = vec![0.0; m * n];
            linear_f32(&x, &w, Some(&bias), m, k, n, Epilogue::None, &mut got_f32);

            for r in 0..m {
                for c in 0..n {
                    let mut ref_v = bias[c];
                    for i in 0..k {
                        ref_v += x[r * k + i] * w[c * k + i];
                    }
                    assert!((got_f32[r * n + c] - ref_v).abs() < 1e-3);
                }
            }

            let w_qp = dynamic_quant_params(&w);
            let mut w_q = vec![0u8; n * k];
            let mut col_sums = vec![0i32; n];
            for c in 0..n {
                col_sums[c] =
                    quantize_u8(&w[c * k..(c + 1) * k], w_qp, &mut w_q[c * k..(c + 1) * k]);
            }
            let mut qa = vec![0i16; m * k];
            let mut rsums = vec![0i32; m];
            let mut got_u8 = vec![0.0; m * n];
            linear_u8(
                &x,
                &w_q,
                w_qp,
                &col_sums,
                Some(&bias),
                m,
                k,
                n,
                Epilogue::None,
                None,
                &mut qa,
                &mut rsums,
                &mut got_u8,
            );
            let cos = dot_f32(&got_f32, &got_u8)
                / (dot_f32(&got_f32, &got_f32).sqrt() * dot_f32(&got_u8, &got_u8).sqrt());
            assert!(cos > 0.999, "m={m} u8 vs f32 linear cosine={cos}");

            let mut got_u8_gelu = vec![0.0; m * n];
            linear_u8(
                &x,
                &w_q,
                w_qp,
                &col_sums,
                Some(&bias),
                m,
                k,
                n,
                Epilogue::Gelu,
                None,
                &mut qa,
                &mut rsums,
                &mut got_u8_gelu,
            );
            let mut expected_gelu = got_u8.clone();
            gelu_in_place(&mut expected_gelu);
            for (a, b) in got_u8_gelu.iter().zip(&expected_gelu) {
                assert!((a - b).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn packed_u8_kernel_returns_the_same_bits_as_the_i16_kernel() {
        // Odd k (padding), n beyond one panel and not a multiple of it, and
        // m large enough for the parallel row split.
        for (m, k, n) in [
            (1, 48, 21),
            (3, 50, 70),
            (5, 384, 64),
            (37, 130, 129),
            (64, 384, 384),
        ] {
            let x = synth(m * k, 7);
            let w = synth(n * k, 8);
            let bias = synth(n, 9);
            let w_qp = dynamic_quant_params(&w);
            let mut w_q = vec![0u8; n * k];
            let mut col_sums = vec![0i32; n];
            for c in 0..n {
                col_sums[c] =
                    quantize_u8(&w[c * k..(c + 1) * k], w_qp, &mut w_q[c * k..(c + 1) * k]);
            }
            let packed = PackedU8::pack(&w_q, k, n);
            for epi in [Epilogue::None, Epilogue::Gelu] {
                let mut qa = vec![0i16; m * k];
                let mut rsums = vec![0i32; m];
                let mut plain = vec![0.0; m * n];
                let mut fast = vec![0.0; m * n];
                for (p, out) in [(None, &mut plain), (Some(&packed), &mut fast)] {
                    linear_u8(
                        &x,
                        &w_q,
                        w_qp,
                        &col_sums,
                        Some(&bias),
                        m,
                        k,
                        n,
                        epi,
                        p,
                        &mut qa,
                        &mut rsums,
                        out,
                    );
                }
                let same = plain
                    .iter()
                    .zip(&fast)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(
                    same,
                    "m={m} k={k} n={n} {epi:?}: packed kernel changed the output"
                );
            }
        }
    }

    #[test]
    fn softmax_all_neg_inf_returns_zeros() {
        let mut x = vec![f32::NEG_INFINITY; 19];
        softmax_in_place(&mut x);
        assert!(x.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn dynamic_quant_params_handles_subnormal_and_inf() {
        let p = dynamic_quant_params(&[0.0, f32::MIN_POSITIVE * 0.5]);
        assert!(p.scale.is_finite() && p.scale > 0.0);
        let p2 = dynamic_quant_params(&[f32::NEG_INFINITY, f32::INFINITY]);
        assert_eq!(p2.scale, 1.0);
    }

    #[test]
    fn layer_norm_and_rms_norm_match_scalar() {
        for h in [1, 7, 32, 384] {
            let src = synth(h, 6);
            let gamma = synth(h, 7);
            let beta = synth(h, 8);
            let eps = 1e-12;

            let mut got = src.clone();
            layer_norm_in_place(&mut got, &gamma, &beta, eps);

            let mean = src.iter().sum::<f32>() / (h as f32);
            let var = src.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / (h as f32);
            let inv_std = 1.0 / (var + eps).sqrt();
            for i in 0..h {
                let want = (src[i] - mean) * inv_std * gamma[i] + beta[i];
                assert!((got[i] - want).abs() < 1e-5, "ln h={h} i={i}");
            }

            let mut got_rms = src.clone();
            rms_norm_in_place(&mut got_rms, &gamma, 1e-6);
            let rms = (src.iter().map(|v| v * v).sum::<f32>() / (h as f32) + 1e-6).sqrt();
            for i in 0..h {
                let want = (src[i] / rms) * gamma[i];
                assert!((got_rms[i] - want).abs() < 1e-5, "rms h={h} i={i}");
            }
        }
    }

    #[test]
    fn softmax_matches_scalar_and_handles_neg_inf() {
        for len in [1, 5, 16, 33, 128] {
            let mut got = synth(len, 9);
            if len > 4 {
                got[len - 1] = f32::NEG_INFINITY;
            }
            let src = got.clone();
            softmax_in_place(&mut got);

            let max = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = src.iter().map(|&v| (v - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for (i, (&g, e)) in got.iter().zip(exps).enumerate() {
                let want = e / sum;
                assert!(
                    (g - want).abs() < 1e-6,
                    "len={len} i={i}: g={g} want={want}"
                );
            }
            if len > 4 {
                assert_eq!(got[len - 1], 0.0);
            }
        }
    }

    #[test]
    fn gelu_matches_reference() {
        let mut x: Vec<f32> = (-50..=50).map(|i| i as f32 * 0.1).collect();
        let src = x.clone();
        gelu_in_place(&mut x);
        for (&s, &g) in src.iter().zip(&x) {
            let want = gelu_scalar(s);
            assert!((g - want).abs() < 1e-6, "x={s}: got={g} want={want}");
        }
        assert!((gelu_scalar(0.0)).abs() < 1e-6);
        assert!((gelu_scalar(1.0) - 0.841_344_7).abs() < 1e-5);
        assert!((gelu_scalar(-1.0) - (-0.158_655_26)).abs() < 1e-5);
    }

    #[test]
    fn geglu_and_relu_match_scalar() {
        let gate = synth(37, 10);
        let up = synth(37, 11);
        let mut out = vec![0.0; 37];
        geglu(&gate, &up, &mut out);
        for i in 0..37 {
            assert!((out[i] - gelu_scalar(gate[i]) * up[i]).abs() < 1e-5);
        }

        let mut r = gate.clone();
        relu_in_place(&mut r);
        for i in 0..37 {
            assert_eq!(r[i], gate[i].max(0.0));
        }
    }

    #[test]
    fn attention_with_bias_matches_scalar() {
        // Test both serial (seq < 16) and parallel (seq >= 16) paths, tail
        // query rows (seq % 4 != 0), multiple heads, and non-2*w head_dims.
        for &(seq, heads, head_dim) in &[(6, 3, 12), (18, 3, 20), (16, 2, 32)] {
            let hidden = heads * head_dim;
            let q = synth(seq * hidden, 12 + seq);
            let k = synth(seq * hidden, 13 + seq);
            let v = synth(seq * hidden, 14 + seq);
            let bias = synth(heads * seq * seq, 15 + seq);
            let mut scratch = vec![0.0; attention_scratch_len(seq, head_dim)];
            let mut out = vec![0.0; seq * hidden];
            multi_head_attention(
                &q,
                &k,
                &v,
                seq,
                heads,
                head_dim,
                Some(&bias),
                &mut scratch,
                &mut out,
            );

            let scale = 1.0 / (head_dim as f32).sqrt();
            let mut scores = vec![0.0; seq];
            for h in 0..heads {
                let h_off = h * head_dim;
                let b_off = h * seq * seq;
                for i in 0..seq {
                    for j in 0..seq {
                        let mut dot = 0.0;
                        for d in 0..head_dim {
                            dot += q[i * hidden + h_off + d] * k[j * hidden + h_off + d];
                        }
                        scores[j] = dot * scale + bias[b_off + i * seq + j];
                    }
                    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = scores.iter().map(|&s| (s - max).exp()).collect();
                    let sum: f32 = exps.iter().sum();
                    for d in 0..head_dim {
                        let want: f32 = (0..seq)
                            .map(|j| (exps[j] / sum) * v[j * hidden + h_off + d])
                            .sum();
                        let got = out[i * hidden + h_off + d];
                        assert!(
                            (got - want).abs() < 1e-4,
                            "mismatch seq={seq} h={h} i={i} d={d}: got {got}, want {want}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn subnormal_dynamic_quant_has_finite_reciprocal() {
        let tiny = vec![0.0f32, 1e-40, -1e-40, 2e-40, 0.0, 1e-42, -1e-42, 0.0];
        let qp = dynamic_quant_params(&tiny);
        assert!(qp.scale.is_finite() && qp.scale > 0.0);
        assert!((1.0 / qp.scale).is_finite());
        let mut qa = vec![0i16; tiny.len()];
        let mut rs = vec![0i32; 1];
        let _ = quantize_activations_i16(&tiny, 1, tiny.len(), &mut qa, &mut rs);
        assert!(qa.iter().all(|&q| (0..=255).contains(&q)));
    }
}
