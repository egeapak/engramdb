//! Scaled dot-product attention for an encoder, on the `[tokens, hidden]`
//! layout the linear layers produce, so no transpose to
//! `[batch, heads, seq, head_dim]` is needed.
//!
//! Per (sequence, head): `ctx_i = Σ_j softmax_j(q_i · k_j / √d) · v_j`, with
//! padding keys removed. The ONNX graph adds `f32::MIN` to padded scores,
//! which makes their weight exactly 0 after softmax; leaving them out gives
//! the same weights.

use super::math::{fma, multiversion, softmax_row, softmax_row_with_max};

/// Shapes of one attention call.
#[derive(Debug, Clone, Copy)]
pub struct AttnShape {
    pub batch: usize,
    pub seq: usize,
    pub heads: usize,
    pub head_dim: usize,
}

impl AttnShape {
    pub fn hidden(&self) -> usize {
        self.heads * self.head_dim
    }
}

/// Computes attention for one (sequence `b`, head `h`) into `out`.
/// `scratch` must hold at least [`scratch_len`] floats.
///
/// # Safety
///
/// `out` points at `batch * seq * hidden` writable floats. The call writes
/// only this head's columns of this sequence's rows, so calls for different
/// (b, h) may run at the same time.
#[allow(clippy::too_many_arguments)]
pub unsafe fn head(
    s: AttnShape,
    b: usize,
    h: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    valid: usize,
    scratch: &mut [f32],
    out: *mut f32,
) {
    if s.head_dim == 32 {
        head_d32(s, b, h, q, k, v, valid, scratch, out)
    } else {
        head_impl(s, b, h, q, k, v, valid, scratch, out)
    }
}

/// Scratch floats [`head`] needs for one (sequence, head).
pub fn scratch_len(s: AttnShape) -> usize {
    let np = s.seq.div_ceil(KEYS) * KEYS;
    // K transposed + V packed + 4 score rows.
    s.head_dim * np + s.head_dim * np + ROWS * np + s.seq * (s.head_dim + 1)
}

/// Query rows per register tile.
const ROWS: usize = 4;
const D: usize = 32;
/// Keys per padded block: key counts and score rows are padded to this.
const KEYS: usize = 32;
/// Keys (or outputs) per register tile: [`KEYS`] at the AVX-512 tier, half
/// at the others. A tile is 4 rows of it: with 32 it needs 16 AVX2 or 32
/// NEON registers for the accumulators alone, and spilled them to memory on
/// every add. The width changes only which outputs are computed together;
/// each output is the same chain of operations, so results are identical.
const fn tile_keys(wide: bool) -> usize {
    if wide {
        KEYS
    } else {
        KEYS / 2
    }
}

multiversion! {
    /// [`head`] for a head size of 32 (MiniLM), register-blocked: a tile of
    /// query rows × `tile_keys` keys stays in registers while the 32 products are
    /// summed, and the weighted sum of values keeps rows × `tile_keys` outputs in
    /// registers. Same sums in the same order per output as the generic
    /// version, so the results are identical.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn head_d32(s: AttnShape, b: usize, h: usize, q: &[f32], k: &[f32], v: &[f32], valid: usize, scratch: &mut [f32], out: *mut f32) {
        // 8 rows measured 12× slower on AVX-512: the tile no longer stays
        // in registers.
        if WIDE {
            head_d32_rows::<FMA, { tile_keys(true) }>(s, b, h, q, k, v, valid, scratch, out)
        } else {
            head_d32_rows::<FMA, { tile_keys(false) }>(s, b, h, q, k, v, valid, scratch, out)
        }
    }
}

/// `acc += s · x`, elementwise.
#[inline(always)]
fn axpy<const F: bool, const N: usize>(acc: &mut [f32; N], s: f32, x: &[f32; N]) {
    for l in 0..N {
        acc[l] = fma::<F>(s, x[l], acc[l]);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn head_d32_rows<const F: bool, const N: usize>(
    s: AttnShape,
    b: usize,
    h: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    valid: usize,
    scratch: &mut [f32],
    out: *mut f32,
) {
    let hid = s.hidden();
    let base = b * s.seq;
    let off = h * D;
    let np = valid.div_ceil(KEYS) * KEYS;
    let (kt, rest) = scratch.split_at_mut(D * np);
    let (vh, rest) = rest.split_at_mut(D * np);
    let scores = &mut rest[..ROWS * np];
    for j in 0..np {
        for c in 0..D {
            kt[c * np + j] = if j < valid {
                k[(base + j) * hid + off + c]
            } else {
                0.0
            };
        }
    }
    for j in 0..valid {
        vh[j * D..(j + 1) * D]
            .copy_from_slice(&v[(base + j) * hid + off..(base + j) * hid + off + D]);
    }
    // Multiply by 1/√d, as ONNX Runtime's fused attention applies the
    // scale (the graph's `Div` is folded into it at the optimization level
    // EngramDB runs).
    let scale = 1.0 / (D as f32).sqrt();
    let mut i0 = 0;
    while i0 < s.seq {
        let rows = ROWS.min(s.seq - i0);
        let mut qr = [[0f32; D]; ROWS];
        for r in 0..rows {
            let at = (base + i0 + r) * hid + off;
            qr[r].copy_from_slice(&q[at..at + D]);
        }
        // Scores: 4 rows × N keys per tile (independent sums).
        // Fixed-size arrays let the compiler drop bounds checks and keep
        // the tile in registers.
        for j0 in (0..np).step_by(N) {
            // One accumulator array per row, named, not `[[f32; N]; ROWS]`
            // indexed by a loop: the fully optimized build (fat LTO) kept
            // the 2-D array on the stack and ran 1.7× slower.
            let (mut a0, mut a1, mut a2, mut a3) = ([0f32; N], [0f32; N], [0f32; N], [0f32; N]);
            for c in 0..D {
                let kv: &[f32; N] = kt[c * np + j0..c * np + j0 + N].try_into().unwrap();
                axpy::<F, N>(&mut a0, qr[0][c], kv);
                axpy::<F, N>(&mut a1, qr[1][c], kv);
                axpy::<F, N>(&mut a2, qr[2][c], kv);
                axpy::<F, N>(&mut a3, qr[3][c], kv);
            }
            for (r, acc) in [a0, a1, a2, a3].iter().enumerate() {
                let dst: &mut [f32; N] = (&mut scores[r * np + j0..r * np + j0 + N])
                    .try_into()
                    .unwrap();
                for l in 0..N {
                    dst[l] = acc[l] * scale;
                }
            }
        }
        // Softmax over the whole padded row: padding keys are set to -inf,
        // whose weight is exactly 0, so no row has a scalar tail.
        for r in 0..rows {
            let row = &mut scores[r * np..(r + 1) * np];
            row[valid..].fill(f32::NEG_INFINITY);
            softmax_row::<F>(row);
        }
        // Weighted sum of values: 4 rows × N outputs per tile, again in
        // named accumulators.
        for c0 in (0..D).step_by(N) {
            let (mut a0, mut a1, mut a2, mut a3) = ([0f32; N], [0f32; N], [0f32; N], [0f32; N]);
            for (j, vr) in vh[..valid * D].chunks_exact(D).enumerate() {
                let vr: &[f32; N] = vr[c0..c0 + N].try_into().unwrap();
                axpy::<F, N>(&mut a0, scores[j], vr);
                axpy::<F, N>(&mut a1, scores[np + j], vr);
                axpy::<F, N>(&mut a2, scores[2 * np + j], vr);
                axpy::<F, N>(&mut a3, scores[3 * np + j], vr);
            }
            let acc = [a0, a1, a2, a3];
            for r in 0..rows {
                let at = (base + i0 + r) * hid + off + c0;
                std::slice::from_raw_parts_mut(out.add(at), N).copy_from_slice(&acc[r]);
            }
        }
        i0 += rows;
    }
}

multiversion! {
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn head_impl(s: AttnShape, b: usize, h: usize, q: &[f32], k: &[f32], v: &[f32], valid: usize, scratch: &mut [f32], out: *mut f32) {
        let hid = s.hidden();
        let d = s.head_dim;
        let base = b * s.seq;
        let off = h * d;
        // K transposed for this head: kt[c][j] = k[base + j][off + c], so a
        // row of scores is a sum of `d` vector-scalar products over j.
        let (kt, scores) = scratch.split_at_mut(d * valid);
        let scores = &mut scores[..valid];
        for j in 0..valid {
            let kr = &k[(base + j) * hid + off..(base + j) * hid + off + d];
            for c in 0..d {
                kt[c * valid + j] = kr[c];
            }
        }
        let scale = 1.0 / (d as f32).sqrt();
        for i in 0..s.seq {
            let qr = &q[(base + i) * hid + off..(base + i) * hid + off + d];
            scores.fill(0.0);
            for c in 0..d {
                let qc = qr[c];
                let row = &kt[c * valid..(c + 1) * valid];
                for (sc, &kv) in scores.iter_mut().zip(row) {
                    *sc = fma::<FMA>(qc, kv, *sc);
                }
            }
            for sc in scores.iter_mut() {
                *sc *= scale;
            }
            softmax_row::<FMA>(scores);
            let o = std::slice::from_raw_parts_mut(out.add((base + i) * hid + off), d);
            o.fill(0.0);
            for (j, &p) in scores.iter().enumerate() {
                let vr = &v[(base + j) * hid + off..(base + j) * hid + off + d];
                for (ov, &vv) in o.iter_mut().zip(vr) {
                    *ov = fma::<FMA>(p, vv, *ov);
                }
            }
        }
    }
}

/// One head of attention in its general form, for the models whose scores
/// carry an additive bias (ALiBi, T5's relative buckets, DeBERTa's
/// disentangled terms), whose queries and keys differ (cross-attention,
/// decoding with a cache), or whose keys are masked causally:
///
/// `out_i = Σ_j softmax_j(q_i · k_j / div + bias[i][j]) · v_j` over the keys
/// `j < keys(i)`, where `keys(i) = nk`, or `min(nk, causal + i + 1)` when
/// `causal` is set.
#[derive(Debug, Clone, Copy)]
pub struct Head<'a> {
    /// Query rows, `nq` of them, `q_stride` floats apart; the head's values
    /// start at column `off` of each row.
    pub q: &'a [f32],
    pub q_stride: usize,
    /// Key and value rows, `nk` of them, `kv_stride` floats apart.
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub kv_stride: usize,
    /// First column of this head in the q, k, v and output rows.
    pub off: usize,
    pub d: usize,
    pub nq: usize,
    pub nk: usize,
    /// Divisor of the dot products (`√d`, or 1 for T5).
    pub div: f32,
    /// `[nq, nk]` row-major, added after the division.
    pub bias: Option<&'a [f32]>,
    /// ALiBi: `slope · |i − j|` added after the division (after `bias`
    /// when both are set), computed in place instead of read from a
    /// `[nq, nk]` matrix. The same value as that matrix would hold.
    pub alibi: Option<f32>,
    /// Query `i` sees keys `0..causal + i + 1`.
    pub causal: Option<usize>,
    /// Output rows are `out_stride` floats apart.
    pub out_stride: usize,
}

/// Scratch floats [`head_general`] needs.
pub fn general_scratch_len(d: usize, nk: usize) -> usize {
    let np = nk.div_ceil(KEYS) * KEYS;
    // K transposed + V packed contiguous + ROWS score rows.
    d * np + nk * d + ROWS * np
}

/// Safe bounds-checked wrapper around [`head_general`] for `#![forbid(unsafe_code)]` callers.
pub fn head_general_safe(a: &Head<'_>, scratch: &mut [f32], out: &mut [f32]) {
    if a.nq == 0 || a.d == 0 {
        return;
    }
    let min_out = (a.nq - 1) * a.out_stride + a.off + a.d;
    assert!(out.len() >= min_out, "head_general_safe: out too small");
    if a.nk == 0 {
        for q in 0..a.nq {
            let row = q * a.out_stride + a.off;
            out[row..row + a.d].fill(0.0);
        }
        return;
    }
    assert!(
        scratch.len() >= general_scratch_len(a.d, a.nk),
        "head_general_safe: scratch too small"
    );
    let min_q = (a.nq - 1) * a.q_stride + a.off + a.d;
    assert!(a.q.len() >= min_q, "head_general_safe: q too small");
    let min_kv = (a.nk - 1) * a.kv_stride + a.off + a.d;
    assert!(
        a.k.len() >= min_kv && a.v.len() >= min_kv,
        "head_general_safe: k/v too small"
    );
    if let Some(b) = a.bias {
        assert!(b.len() >= a.nq * a.nk, "head_general_safe: bias too small");
    }
    // SAFETY: bounds for `q`, `k`, `v`, `bias`, `scratch`, and `out` were checked above.
    unsafe { head_general(a, scratch, out.as_mut_ptr()) }
}

multiversion! {
    /// Multiversioned single-query multi-head unscaled attention (T5 decoder self/cross attention).
    ///
    /// Computes all `heads` in one target-feature dispatch with 4-key unrolled dot products
    /// and vectorized softmax + value accumulation.
    #[allow(clippy::too_many_arguments)]
    pub fn single_query_attention(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        kv_len: usize,
        heads: usize,
        head_dim: usize,
        buckets: &[usize],
        rel_bias: Option<&[f32]>,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        let attn_d = heads * head_dim;
        assert_eq!(q.len(), attn_d);
        assert_eq!(out.len(), attn_d);
        assert!(scores.len() >= kv_len);
        assert!(k.len() >= kv_len * attn_d && v.len() >= kv_len * attn_d);
        out.fill(0.0);
        if kv_len == 0 || head_dim == 0 {
            return;
        }
        let sc = &mut scores[..kv_len];
        for h in 0..heads {
            let h_off = h * head_dim;
            let q_row = &q[h_off..h_off + head_dim];
            let mut j = 0usize;
            while j + 4 <= kv_len {
                let k0 = &k[j * attn_d + h_off..j * attn_d + h_off + head_dim];
                let k1 = &k[(j + 1) * attn_d + h_off..(j + 1) * attn_d + h_off + head_dim];
                let k2 = &k[(j + 2) * attn_d + h_off..(j + 2) * attn_d + h_off + head_dim];
                let k3 = &k[(j + 3) * attn_d + h_off..(j + 3) * attn_d + h_off + head_dim];
                let (mut a0, mut a1, mut a2, mut a3) = ([0f32; 8], [0f32; 8], [0f32; 8], [0f32; 8]);
                let mut qc = q_row.chunks_exact(8);
                let mut c0 = k0.chunks_exact(8);
                let mut c1 = k1.chunks_exact(8);
                let mut c2 = k2.chunks_exact(8);
                let mut c3 = k3.chunks_exact(8);
                for ((((qv, b0), b1), b2), b3) in (&mut qc)
                    .zip(&mut c0)
                    .zip(&mut c1)
                    .zip(&mut c2)
                    .zip(&mut c3)
                {
                    for i in 0..8 {
                        let qx = qv[i];
                        a0[i] = fma::<FMA>(qx, b0[i], a0[i]);
                        a1[i] = fma::<FMA>(qx, b1[i], a1[i]);
                        a2[i] = fma::<FMA>(qx, b2[i], a2[i]);
                        a3[i] = fma::<FMA>(qx, b3[i], a3[i]);
                    }
                }
                let mut s0 = a0.iter().sum::<f32>();
                let mut s1 = a1.iter().sum::<f32>();
                let mut s2 = a2.iter().sum::<f32>();
                let mut s3 = a3.iter().sum::<f32>();
                for (i, &qx) in qc.remainder().iter().enumerate() {
                    s0 = fma::<FMA>(qx, c0.remainder()[i], s0);
                    s1 = fma::<FMA>(qx, c1.remainder()[i], s1);
                    s2 = fma::<FMA>(qx, c2.remainder()[i], s2);
                    s3 = fma::<FMA>(qx, c3.remainder()[i], s3);
                }
                if let Some(rb) = rel_bias {
                    s0 += rb[buckets[j] * heads + h];
                    s1 += rb[buckets[j + 1] * heads + h];
                    s2 += rb[buckets[j + 2] * heads + h];
                    s3 += rb[buckets[j + 3] * heads + h];
                }
                sc[j] = s0;
                sc[j + 1] = s1;
                sc[j + 2] = s2;
                sc[j + 3] = s3;
                j += 4;
            }
            while j < kv_len {
                let k0 = &k[j * attn_d + h_off..j * attn_d + h_off + head_dim];
                let mut a0 = [0f32; 8];
                let mut qc = q_row.chunks_exact(8);
                let mut c0 = k0.chunks_exact(8);
                for (qv, b0) in (&mut qc).zip(&mut c0) {
                    for i in 0..8 {
                        a0[i] = fma::<FMA>(qv[i], b0[i], a0[i]);
                    }
                }
                let mut s0 = a0.iter().sum::<f32>();
                for (&qx, &kx) in qc.remainder().iter().zip(c0.remainder()) {
                    s0 = fma::<FMA>(qx, kx, s0);
                }
                if let Some(rb) = rel_bias {
                    s0 += rb[buckets[j] * heads + h];
                }
                sc[j] = s0;
                j += 1;
            }
            softmax_row::<FMA>(sc);
            let out_slice = &mut out[h_off..h_off + head_dim];
            for (jj, &p) in sc.iter().enumerate() {
                let v_row = &v[jj * attn_d + h_off..jj * attn_d + h_off + head_dim];
                for (o, &vv) in out_slice.iter_mut().zip(v_row) {
                    *o = fma::<FMA>(p, vv, *o);
                }
            }
        }
    }
}

/// `out[r][l] = Σ_c rows[r][c] · m[c · stride + j0 + l]` for 4 rows and 32
/// columns, the sum over `c` in order (each output one chain of `fma`s, as
/// a plain loop would compute it), with the tile in registers.
#[inline(always)]
fn tile4<const F: bool, const N: usize>(
    rows: [&[f32]; ROWS],
    m: &[f32],
    stride: usize,
    j0: usize,
    d: usize,
) -> [[f32; N]; ROWS] {
    let (mut a0, mut a1, mut a2, mut a3) = ([0f32; N], [0f32; N], [0f32; N], [0f32; N]);
    let [r0, r1, r2, r3] = rows;
    let (r0, r1, r2, r3) = (&r0[..d], &r1[..d], &r2[..d], &r3[..d]);
    for c in 0..d {
        let kv: &[f32; N] = m[c * stride + j0..c * stride + j0 + N].try_into().unwrap();
        axpy::<F, N>(&mut a0, r0[c], kv);
        axpy::<F, N>(&mut a1, r1[c], kv);
        axpy::<F, N>(&mut a2, r2[c], kv);
        axpy::<F, N>(&mut a3, r3[c], kv);
    }
    [a0, a1, a2, a3]
}

multiversion! {
    /// Computes one [`Head`] into `out` (this head's columns of `nq` rows).
    ///
    /// # Safety
    ///
    /// `out` points at `nq` rows of `out_stride` writable floats. Calls for
    /// different heads write disjoint columns and may run at the same time.
    pub unsafe fn head_general(a: &Head<'_>, scratch: &mut [f32], out: *mut f32) {
        if a.d.is_multiple_of(KEYS) && a.nk > 0 {
            if WIDE {
                head_general_tiled::<FMA, { tile_keys(true) }>(a, 1.0, scratch, out)
            } else {
                head_general_tiled::<FMA, { tile_keys(false) }>(a, 1.0, scratch, out)
            }
        } else {
            head_general_plain::<FMA>(a, 1.0, scratch, out)
        }
    }
}

multiversion! {
    /// [`head_general`] dividing each key element by `k_div` while transposing
    /// `K` into scratch, avoiding a separate pass and barrier over the full `K`
    /// matrix (used by DeBERTa's disentangled attention).
    ///
    /// # Safety
    ///
    /// Same as [`head_general`].
    pub unsafe fn head_general_kdiv(a: &Head<'_>, k_div: f32, scratch: &mut [f32], out: *mut f32) {
        if a.d.is_multiple_of(KEYS) && a.nk > 0 {
            if WIDE {
                head_general_tiled::<FMA, { tile_keys(true) }>(a, k_div, scratch, out)
            } else {
                head_general_tiled::<FMA, { tile_keys(false) }>(a, k_div, scratch, out)
            }
        } else {
            head_general_plain::<FMA>(a, k_div, scratch, out)
        }
    }
}

/// [`head_general`] register-blocked (head size a multiple of 32): tiles of
/// 4 query rows × `tile_keys` keys for the scores and 4 rows × as many outputs for the
/// weighted sum of values. Every output is the same chain of operations as
/// in [`head_general_plain`], so the results are identical.
#[inline(always)]
unsafe fn head_general_tiled<const F: bool, const N: usize>(
    a: &Head<'_>,
    k_div: f32,
    scratch: &mut [f32],
    out: *mut f32,
) {
    let (d, nk, off) = (a.d, a.nk, a.off);
    let np = nk.div_ceil(KEYS) * KEYS;
    let (kt, rest) = scratch.split_at_mut(d * np);
    let (vh, rest) = rest.split_at_mut(nk * d);
    let scores = &mut rest[..ROWS * np];
    for c in 0..d {
        kt[c * np + nk..(c + 1) * np].fill(0.0);
    }
    if k_div == 1.0 {
        for j in 0..nk {
            let kr = &a.k[j * a.kv_stride + off..j * a.kv_stride + off + d];
            for c in 0..d {
                kt[c * np + j] = kr[c];
            }
        }
    } else {
        for j in 0..nk {
            let kr = &a.k[j * a.kv_stride + off..j * a.kv_stride + off + d];
            for c in 0..d {
                kt[c * np + j] = kr[c] / k_div;
            }
        }
    }
    // Pack V contiguous for this head so the value-accumulation loop streams
    // L1-resident memory instead of striding across `kv_stride` per key.
    for j in 0..nk {
        let vr = &a.v[j * a.kv_stride + off..j * a.kv_stride + off + d];
        vh[j * d..(j + 1) * d].copy_from_slice(vr);
    }
    let keys_of = |i: usize| a.causal.map_or(nk, |c| nk.min(c + i + 1));
    let mut i0 = 0;
    while i0 < a.nq {
        let rows = ROWS.min(a.nq - i0);
        let row = |r: usize| {
            let i = i0 + r.min(rows - 1);
            &a.q[i * a.q_stride + off..i * a.q_stride + off + d]
        };
        let qr = [row(0), row(1), row(2), row(3)];
        let max_keys = keys_of(i0 + rows - 1);
        for j0 in (0..max_keys).step_by(N) {
            let t = tile4::<F, N>(qr, kt, np, j0, d);
            for (r, acc) in t.iter().enumerate() {
                scores[r * np + j0..r * np + j0 + N].copy_from_slice(acc);
            }
        }
        for r in 0..rows {
            let i = i0 + r;
            let keys = keys_of(i);
            let sc = &mut scores[r * np..r * np + keys];
            let mx = fuse_score_epilogue(
                sc,
                i,
                a.div,
                a.bias.map(|b| &b[i * nk..i * nk + keys]),
                a.alibi,
            );
            softmax_row_with_max::<F>(sc, mx);
            // Keys this row does not see weigh exactly 0 in the shared loop.
            scores[r * np + keys..r * np + max_keys].fill(0.0);
        }
        for c0 in (0..d).step_by(N) {
            let (mut a0, mut a1, mut a2, mut a3) = ([0f32; N], [0f32; N], [0f32; N], [0f32; N]);
            for j in 0..max_keys {
                let at = j * d + c0;
                let vr: &[f32; N] = vh[at..at + N].try_into().unwrap();
                axpy::<F, N>(&mut a0, scores[j], vr);
                axpy::<F, N>(&mut a1, scores[np + j], vr);
                axpy::<F, N>(&mut a2, scores[2 * np + j], vr);
                axpy::<F, N>(&mut a3, scores[3 * np + j], vr);
            }
            for (r, acc) in [a0, a1, a2, a3].iter().enumerate().take(rows) {
                let at = (i0 + r) * a.out_stride + off + c0;
                std::slice::from_raw_parts_mut(out.add(at), N).copy_from_slice(acc);
            }
        }
        i0 += rows;
    }
}

/// Applies `/ div`, `+ bias`, `+ alibi` and finds `max(sc)` in a single
/// vectorizable pass over `sc` (using 16-wide max accumulators so the
/// reduction never introduces a scalar loop-carried dependency), keeping the
/// exact same f32 operations in the exact same order.
#[inline(always)]
fn fuse_score_epilogue(
    sc: &mut [f32],
    i: usize,
    div: f32,
    bias: Option<&[f32]>,
    alibi: Option<f32>,
) -> f32 {
    let mut m = [f32::NEG_INFINITY; 16];
    let mut mx = f32::NEG_INFINITY;
    match (div != 1.0, bias, alibi) {
        (true, None, Some(slope)) => {
            // Cast distances through `i32` before `f32`: AVX2 has `vcvtdq2ps`
            // (8-wide `i32 -> f32`) but no `u64 -> f32`, so converting `usize`
            // directly scalarized the entire loop on x86-64 AVX2 (+19% slower).
            let split = (i + 1).min(sc.len());
            let mut j = 0usize;
            let mut chunks = sc[..split].chunks_exact_mut(16);
            for c in &mut chunks {
                for l in 0..16 {
                    let v = c[l] / div + slope * ((i - (j + l)) as i32) as f32;
                    c[l] = v;
                    m[l] = if v > m[l] { v } else { m[l] };
                }
                j += 16;
            }
            for s in chunks.into_remainder() {
                let v = *s / div + slope * ((i - j) as i32) as f32;
                *s = v;
                mx = mx.max(v);
                j += 1;
            }
            let mut off = 1usize;
            let mut chunks = sc[split..].chunks_exact_mut(16);
            for c in &mut chunks {
                for l in 0..16 {
                    let v = c[l] / div + slope * ((off + l) as i32) as f32;
                    c[l] = v;
                    m[l] = if v > m[l] { v } else { m[l] };
                }
                off += 16;
            }
            for s in chunks.into_remainder() {
                let v = *s / div + slope * (off as i32) as f32;
                *s = v;
                mx = mx.max(v);
                off += 1;
            }
        }
        (false, Some(b), None) => {
            let mut cs = sc.chunks_exact_mut(16);
            let mut cb = b.chunks_exact(16);
            for (s, bv) in (&mut cs).zip(&mut cb) {
                for l in 0..16 {
                    let v = s[l] + bv[l];
                    s[l] = v;
                    m[l] = if v > m[l] { v } else { m[l] };
                }
            }
            for (s, &bv) in cs.into_remainder().iter_mut().zip(cb.remainder()) {
                let v = *s + bv;
                *s = v;
                mx = mx.max(v);
            }
        }
        (true, Some(b), None) => {
            let mut cs = sc.chunks_exact_mut(16);
            let mut cb = b.chunks_exact(16);
            for (s, bv) in (&mut cs).zip(&mut cb) {
                for l in 0..16 {
                    let v = s[l] / div + bv[l];
                    s[l] = v;
                    m[l] = if v > m[l] { v } else { m[l] };
                }
            }
            for (s, &bv) in cs.into_remainder().iter_mut().zip(cb.remainder()) {
                let v = *s / div + bv;
                *s = v;
                mx = mx.max(v);
            }
        }
        _ => {
            if div != 1.0 {
                for s in sc.iter_mut() {
                    *s /= div;
                }
            }
            if let Some(b) = bias {
                for (s, &bv) in sc.iter_mut().zip(b) {
                    *s += bv;
                }
            }
            if let Some(slope) = alibi {
                for (j, s) in sc.iter_mut().enumerate() {
                    *s += slope * (i as i32 - j as i32).abs() as f32;
                }
            }
            let mut chunks = sc.chunks_exact(16);
            for c in &mut chunks {
                for l in 0..16 {
                    m[l] = if c[l] > m[l] { c[l] } else { m[l] };
                }
            }
            for &v in chunks.remainder() {
                mx = mx.max(v);
            }
        }
    }
    for &v in &m {
        mx = mx.max(v);
    }
    mx
}

#[inline(always)]
unsafe fn head_general_plain<const F: bool>(
    a: &Head<'_>,
    k_div: f32,
    scratch: &mut [f32],
    out: *mut f32,
) {
    let (d, nk, off) = (a.d, a.nk, a.off);
    if nk == 0 {
        for i in 0..a.nq {
            std::slice::from_raw_parts_mut(out.add(i * a.out_stride + off), d).fill(0.0);
        }
        return;
    }
    let (kt, scores) = scratch.split_at_mut(d * nk);
    if k_div == 1.0 {
        for j in 0..nk {
            let kr = &a.k[j * a.kv_stride + off..j * a.kv_stride + off + d];
            for c in 0..d {
                kt[c * nk + j] = kr[c];
            }
        }
    } else {
        for j in 0..nk {
            let kr = &a.k[j * a.kv_stride + off..j * a.kv_stride + off + d];
            for c in 0..d {
                kt[c * nk + j] = kr[c] / k_div;
            }
        }
    }
    for i in 0..a.nq {
        let keys = a.causal.map_or(nk, |c| nk.min(c + i + 1));
        let sc = &mut scores[..keys];
        let qr = &a.q[i * a.q_stride + off..i * a.q_stride + off + d];
        sc.fill(0.0);
        for c in 0..d {
            let qc = qr[c];
            let row = &kt[c * nk..c * nk + keys];
            for (s, &kv) in sc.iter_mut().zip(row) {
                *s = fma::<F>(qc, kv, *s);
            }
        }
        if a.div != 1.0 {
            for s in sc.iter_mut() {
                *s /= a.div;
            }
        }
        if let Some(bias) = a.bias {
            for (s, &b) in sc.iter_mut().zip(&bias[i * nk..i * nk + keys]) {
                *s += b;
            }
        }
        if let Some(slope) = a.alibi {
            for (j, s) in sc.iter_mut().enumerate() {
                *s += slope * (i as i32 - j as i32).abs() as f32;
            }
        }
        softmax_row::<F>(sc);
        let o = std::slice::from_raw_parts_mut(out.add(i * a.out_stride + off), d);
        o.fill(0.0);
        for (j, &p) in sc.iter().enumerate() {
            let vr = &a.v[j * a.kv_stride + off..j * a.kv_stride + off + d];
            for (ov, &vv) in o.iter_mut().zip(vr) {
                *ov = fma::<F>(p, vv, *ov);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_a_plain_reference() {
        let s = AttnShape {
            batch: 2,
            seq: 5,
            heads: 2,
            head_dim: 4,
        };
        let n = s.batch * s.seq * s.hidden();
        let f = |seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 31 + seed * 17) % 23) as f32 - 11.0) / 7.0)
                .collect()
        };
        let (q, k, v) = (f(1), f(2), f(3));
        let valid = [5usize, 3];
        let mut out = vec![0f32; n];
        let mut scratch = vec![0f32; scratch_len(s)];
        for b in 0..2 {
            for h in 0..2 {
                unsafe {
                    head(
                        s,
                        b,
                        h,
                        &q,
                        &k,
                        &v,
                        valid[b],
                        &mut scratch,
                        out.as_mut_ptr(),
                    )
                };
            }
        }
        let hid = s.hidden();
        for b in 0..2 {
            for h in 0..2 {
                for i in 0..s.seq {
                    let mut sc: Vec<f64> = (0..valid[b])
                        .map(|j| {
                            (0..4)
                                .map(|c| {
                                    f64::from(q[(b * 5 + i) * hid + h * 4 + c])
                                        * f64::from(k[(b * 5 + j) * hid + h * 4 + c])
                                })
                                .sum::<f64>()
                                / 2.0
                        })
                        .collect();
                    let m = sc.iter().cloned().fold(f64::MIN, f64::max);
                    sc.iter_mut().for_each(|x| *x = (*x - m).exp());
                    let z: f64 = sc.iter().sum();
                    for c in 0..4 {
                        let want: f64 = (0..valid[b])
                            .map(|j| sc[j] / z * f64::from(v[(b * 5 + j) * hid + h * 4 + c]))
                            .sum();
                        let got = out[(b * 5 + i) * hid + h * 4 + c];
                        assert!((f64::from(got) - want).abs() < 1e-5, "{got} vs {want}");
                    }
                }
            }
        }
    }

    #[test]
    fn rel_bias_matches_a_plain_reference() {
        let (n, d, heads, rows) = (37usize, 32usize, 2usize, 90usize);
        let stride = rows + 32;
        let hid = d * heads;
        let f = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((i * 31 + seed * 17) % 23) as f32 - 11.0) / 7.0)
                .collect()
        };
        let (q, k) = (f(n * hid, 1), f(n * hid, 2));
        let (mut pk, mut pq) = (f(d * stride, 3), f(d * stride, 4));
        for c in 0..d {
            pk[c * stride + rows..(c + 1) * stride].fill(0.0);
            pq[c * stride + rows..(c + 1) * stride].fill(0.0);
        }
        // A nondecreasing index with a flat start (clipped buckets).
        let index: Vec<u16> = (0..2 * n - 1).map(|t| (t.max(5) + 3) as u16).collect();
        let scale = 3.5f32;
        let w = usize::from(index[2 * n - 2]) - usize::from(index[0]) + 1;
        let mut scratch = vec![0f32; rel_bias_scratch_len(n, w)];
        for h in 0..heads {
            let mut bias = vec![0f32; n * n];
            rel_bias(
                &RelBias {
                    q: &q,
                    k: &k,
                    stride: hid,
                    off: h * d,
                    d,
                    n,
                    pos_k_t: &pk,
                    pos_q_t: &pq,
                    rows: stride,
                    index: &index,
                    scale,
                },
                &mut scratch,
                &mut bias,
            );
            for i in 0..n {
                for j in 0..n {
                    let r = usize::from(index[i + n - 1 - j]);
                    let dot = |x: &[f32], p: &[f32]| -> f64 {
                        (0..d)
                            .map(|c| f64::from(x[c]) * f64::from(p[c * stride + r]))
                            .sum()
                    };
                    let want = dot(&q[i * hid + h * d..], &pk) / f64::from(scale)
                        + dot(&k[j * hid + h * d..], &pq) / f64::from(scale);
                    let got = f64::from(bias[i * n + j]);
                    assert!((got - want).abs() < 1e-3, "({i}, {j}): {got} vs {want}");
                }
            }
        }
    }

    /// In-place ALiBi gives exactly what the same values read from a bias
    /// matrix give, on the tiled path (d = 32, 64) and the plain one
    /// (d = 4), with and without a causal mask.
    #[test]
    fn alibi_in_place_equals_the_bias_matrix() {
        for &(n, d) in &[(5usize, 4usize), (37, 32), (70, 64)] {
            let f = |len: usize, seed: usize| -> Vec<f32> {
                (0..len)
                    .map(|i| (((i * 31 + seed * 17) % 23) as f32 - 11.0) / 7.0)
                    .collect()
            };
            let (q, k, v) = (f(n * d, 1), f(n * d, 2), f(n * d, 3));
            let slope = -0.0625f32;
            let mut matrix = vec![0f32; n * n];
            for i in 0..n {
                for j in 0..n {
                    matrix[i * n + j] = slope * i.abs_diff(j) as f32;
                }
            }
            for causal in [None, Some(3)] {
                let run = |bias: Option<&[f32]>, alibi: Option<f32>| {
                    let a = Head {
                        q: &q,
                        q_stride: d,
                        k: &k,
                        v: &v,
                        kv_stride: d,
                        off: 0,
                        d,
                        nq: n,
                        nk: n,
                        div: 2.0,
                        bias,
                        alibi,
                        causal,
                        out_stride: d,
                    };
                    let mut out = vec![0f32; n * d];
                    let mut scratch = vec![0f32; general_scratch_len(d, n)];
                    unsafe { head_general(&a, &mut scratch, out.as_mut_ptr()) };
                    out
                };
                let want = run(Some(&matrix), None);
                let got = run(None, Some(slope));
                assert_eq!(got, want, "n {n}, d {d}, causal {causal:?}");
            }
        }
    }

    #[test]
    fn general_head_matches_a_plain_reference() {
        for &(nq, nk, d, heads) in &[(3usize, 6usize, 4usize, 2usize), (22, 22, 32, 12)] {
            let hid = d * heads;
            let f = |n: usize, seed: usize| -> Vec<f32> {
                (0..n)
                    .map(|i| (((i * 31 + seed * 17) % 23) as f32 - 11.0) / 7.0)
                    .collect()
            };
            let (q, k, v) = (f(nq * hid, 1), f(nk * hid, 2), f(nk * hid, 3));
            let bias = f(nq * nk, 4);
            for causal in [None, Some(2)] {
                let mut out = vec![0f32; nq * hid];
                let mut scratch = vec![0f32; general_scratch_len(d, nk)];
                for h in 0..heads {
                    let a = Head {
                        q: &q,
                        q_stride: hid,
                        k: &k,
                        v: &v,
                        kv_stride: hid,
                        off: h * d,
                        d,
                        nq,
                        nk,
                        div: 2.0,
                        bias: Some(&bias),
                        alibi: None,
                        causal,
                        out_stride: hid,
                    };
                    unsafe { head_general(&a, &mut scratch, out.as_mut_ptr()) };
                }
                for h in 0..heads {
                    for i in 0..nq {
                        let keys = causal.map_or(nk, |c| nk.min(c + i + 1));
                        let mut sc: Vec<f64> = (0..keys)
                            .map(|j| {
                                (0..d)
                                    .map(|c| {
                                        f64::from(q[i * hid + h * d + c])
                                            * f64::from(k[j * hid + h * d + c])
                                    })
                                    .sum::<f64>()
                                    / 2.0
                                    + f64::from(bias[i * nk + j])
                            })
                            .collect();
                        let m = sc.iter().cloned().fold(f64::MIN, f64::max);
                        sc.iter_mut().for_each(|x| *x = (*x - m).exp());
                        let z: f64 = sc.iter().sum();
                        for c in 0..d {
                            let want: f64 = (0..keys)
                                .map(|j| sc[j] / z * f64::from(v[j * hid + h * d + c]))
                                .sum();
                            let got = out[i * hid + h * d + c];
                            assert!((f64::from(got) - want).abs() < 1e-5, "{got} vs {want}");
                        }
                    }
                }
            }
        }
    }

    /// Dividing the keys inside the head gives what divided keys give.
    #[test]
    fn head_with_a_key_divisor_equals_divided_keys() {
        // 32: tiled. 24: the plain path.
        for d in [32usize, 24] {
            for n in [1usize, 7, 33] {
                let v = |seed: usize| -> Vec<f32> {
                    (0..n * d)
                        .map(|i| ((i * 37 + seed) % 89) as f32 / 30.0 - 1.4)
                        .collect()
                };
                let (q, k, val) = (v(1), v(2), v(3));
                let bias: Vec<f32> = (0..n * n).map(|i| (i % 7) as f32 * 0.1).collect();
                let k_div = 9.797_959_f32;
                let divided: Vec<f32> = k.iter().map(|x| x / k_div).collect();
                let run = |keys: &[f32], k_div: f32| {
                    let head = Head {
                        q: &q,
                        q_stride: d,
                        k: keys,
                        v: &val,
                        kv_stride: d,
                        off: 0,
                        d,
                        nq: n,
                        nk: n,
                        div: 1.0,
                        bias: Some(&bias),
                        alibi: None,
                        causal: None,
                        out_stride: d,
                    };
                    let mut scratch = vec![0f32; general_scratch_len(d, n)];
                    let mut out = vec![0f32; n * d];
                    // SAFETY: `out` holds the head's `n` rows of `d` values.
                    unsafe { head_general_kdiv(&head, k_div, &mut scratch, out.as_mut_ptr()) };
                    out
                };
                assert_eq!(run(&k, k_div), run(&divided, 1.0), "d {d}, n {n}");
            }
        }
    }
}

/// One (sequence, head) of DeBERTa's disentangled attention bias:
/// `bias[i][j] = (c2p / s + 0) + p2c / s` with `c2p = q_i · pos_k[r]`,
/// `p2c = k_j · pos_q[r]` and `r = index[i − j + n − 1]`.
pub struct RelBias<'a> {
    /// Query and key rows (`n` each, `stride` floats apart, the head at
    /// column `off`, `d` wide).
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub stride: usize,
    pub off: usize,
    pub d: usize,
    pub n: usize,
    /// This head's projected relative embeddings, transposed: `[d][rows]`,
    /// each row padded with at least 32 zeros after the last embedding.
    pub pos_k_t: &'a [f32],
    pub pos_q_t: &'a [f32],
    pub rows: usize,
    /// The relative embedding row of each `i − j`, `2n − 1` of them,
    /// nondecreasing.
    pub index: &'a [u16],
    /// `s`.
    pub scale: f32,
}

/// Scratch floats [`rel_bias`] needs for `n` tokens whose rows span
/// `width` relative embedding rows.
pub fn rel_bias_scratch_len(n: usize, width: usize) -> usize {
    let np = width.div_ceil(KEYS) * KEYS;
    2 * n * np
}

multiversion! {
    /// Writes [`RelBias`] into `bias` (`[n][n]`). The products are row
    /// times matrix, as the graph's `MatMul` then `GatherElements`, over
    /// only the relative embedding rows the sequence uses, in tiles of
    /// 4 rows × `tile_keys` embedding rows.
    pub fn rel_bias(a: &RelBias<'_>, scratch: &mut [f32], bias: &mut [f32]) {
        if WIDE {
            rel_bias_n::<FMA, { tile_keys(true) }>(a, scratch, bias)
        } else {
            rel_bias_n::<FMA, { tile_keys(false) }>(a, scratch, bias)
        }
    }
}

/// Computes `out[i, w0..w0+NK] = (x[i] · pos_t[.., rmin+w0..rmin+w0+NK]) / scale`
/// with `w0` as the outer loop and a packed `d × NK` L1-resident strip of `pos_t`,
/// avoiding strided 2 KB reads of `pos_t` on every 4-row block.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn rel_proj_scaled<const FMA: bool, const NK: usize>(
    x: &[f32],
    stride: usize,
    off: usize,
    d: usize,
    n: usize,
    pos_t: &[f32],
    pos_rows: usize,
    rmin: usize,
    np: usize,
    scale: f32,
    out: &mut [f32],
) {
    fn row(m: &[f32], i: usize, stride: usize, off: usize, d: usize) -> &[f32] {
        &m[i * stride + off..i * stride + off + d]
    }
    if d <= 64 {
        let mut strip = [[0.0f32; NK]; 64];
        for w0 in (0..np).step_by(NK) {
            for c in 0..d {
                strip[c].copy_from_slice(
                    &pos_t[c * pos_rows + rmin + w0..c * pos_rows + rmin + w0 + NK],
                );
            }
            let mut j0 = 0;
            while j0 < n {
                let rows = ROWS.min(n - j0);
                let r0 = row(x, j0, stride, off, d);
                let r1 = row(x, j0 + 1.min(rows - 1), stride, off, d);
                let r2 = row(x, j0 + 2.min(rows - 1), stride, off, d);
                let r3 = row(x, j0 + 3.min(rows - 1), stride, off, d);
                let (mut a0, mut a1, mut a2, mut a3) =
                    ([0f32; NK], [0f32; NK], [0f32; NK], [0f32; NK]);
                for c in 0..d {
                    let kv = &strip[c];
                    axpy::<FMA, NK>(&mut a0, r0[c], kv);
                    axpy::<FMA, NK>(&mut a1, r1[c], kv);
                    axpy::<FMA, NK>(&mut a2, r2[c], kv);
                    axpy::<FMA, NK>(&mut a3, r3[c], kv);
                }
                for (r, acc) in [a0, a1, a2, a3].iter().enumerate().take(rows) {
                    let dst = &mut out[(j0 + r) * np + w0..(j0 + r) * np + w0 + NK];
                    for (o, &v) in dst.iter_mut().zip(acc) {
                        *o = v / scale;
                    }
                }
                j0 += rows;
            }
        }
    } else {
        let mut j0 = 0;
        while j0 < n {
            let rows = ROWS.min(n - j0);
            let xr = [0, 1, 2, 3].map(|r| row(x, j0 + r.min(rows - 1), stride, off, d));
            for w0 in (0..np).step_by(NK) {
                let t = tile4::<FMA, NK>(xr, pos_t, pos_rows, rmin + w0, d);
                for (r, acc) in t.iter().enumerate().take(rows) {
                    let dst = &mut out[(j0 + r) * np + w0..(j0 + r) * np + w0 + NK];
                    for (o, &v) in dst.iter_mut().zip(acc) {
                        *o = v / scale;
                    }
                }
            }
            j0 += rows;
        }
    }
}

#[inline(always)]
fn rel_bias_n<const FMA: bool, const NK: usize>(
    a: &RelBias<'_>,
    scratch: &mut [f32],
    bias: &mut [f32],
) {
    let (n, d) = (a.n, a.d);
    let rmin = usize::from(a.index[0]);
    let width = usize::from(a.index[2 * n - 2]) - rmin + 1;
    let np = width.div_ceil(KEYS) * KEYS;
    let (p2c, c2p_all) = scratch.split_at_mut(n * np);
    let c2p_all = &mut c2p_all[..n * np];
    let (stride, off) = (a.stride, a.off);
    // p2c of every key row, divided by the scale.
    rel_proj_scaled::<FMA, NK>(
        a.k, stride, off, d, n, a.pos_q_t, a.rows, rmin, np, a.scale, p2c,
    );
    // c2p of every query row, divided by the scale.
    rel_proj_scaled::<FMA, NK>(
        a.q, stride, off, d, n, a.pos_k_t, a.rows, rmin, np, a.scale, c2p_all,
    );
    // Gather into `[n][n]`.
    for i in 0..n {
        let c2p = &c2p_all[i * np..(i + 1) * np];
        let out = &mut bias[i * n..(i + 1) * n];
        // `i − j + n − 1` runs from `i + n − 1` down to `i`.
        let idx = &a.index[i..i + n];
        for (j, o) in out.iter_mut().enumerate() {
            let w = usize::from(idx[n - 1 - j]) - rmin;
            *o = (c2p[w] + 0.0) + p2c[j * np + w];
        }
    }
}
