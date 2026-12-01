//! Scaled dot-product attention for an encoder, on the `[tokens, hidden]`
//! layout the linear layers produce, so no transpose to
//! `[batch, heads, seq, head_dim]` is needed.
//!
//! Per (sequence, head): `ctx_i = Σ_j softmax_j(q_i · k_j / √d) · v_j`, with
//! padding keys removed. The ONNX graph adds `f32::MIN` to padded scores,
//! which makes their weight exactly 0 after softmax; leaving them out gives
//! the same weights.

use super::math::{fma, multiversion, softmax_row};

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
/// Keys per register tile.
const KEYS: usize = 32;

multiversion! {
    /// [`head`] for a head size of 32 (MiniLM), register-blocked: a tile of
    /// query rows × 32 keys stays in registers while the 32 products are
    /// summed, and the weighted sum of values keeps rows × 32 outputs in
    /// registers. Same sums in the same order per output as the generic
    /// version, so the results are identical.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn head_d32(s: AttnShape, b: usize, h: usize, q: &[f32], k: &[f32], v: &[f32], valid: usize, scratch: &mut [f32], out: *mut f32) {
        // 8 rows measured 12× slower on AVX-512: the tile no longer stays
        // in registers.
        head_d32_rows::<FMA>(s, b, h, q, k, v, valid, scratch, out)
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
unsafe fn head_d32_rows<const F: bool>(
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
        // Scores: 4 rows × 32 keys per tile (8 independent sums).
        // Fixed-size arrays let the compiler drop bounds checks and keep
        // the tile in registers.
        for j0 in (0..np).step_by(KEYS) {
            // One accumulator array per row, named, not `[[f32; KEYS]; ROWS]`
            // indexed by a loop: the fully optimized build (fat LTO) kept
            // the 2-D array on the stack and ran 1.7× slower.
            let (mut a0, mut a1, mut a2, mut a3) =
                ([0f32; KEYS], [0f32; KEYS], [0f32; KEYS], [0f32; KEYS]);
            for c in 0..D {
                let kv: &[f32; KEYS] = kt[c * np + j0..c * np + j0 + KEYS].try_into().unwrap();
                axpy::<F, KEYS>(&mut a0, qr[0][c], kv);
                axpy::<F, KEYS>(&mut a1, qr[1][c], kv);
                axpy::<F, KEYS>(&mut a2, qr[2][c], kv);
                axpy::<F, KEYS>(&mut a3, qr[3][c], kv);
            }
            for (r, acc) in [a0, a1, a2, a3].iter().enumerate() {
                let dst: &mut [f32; KEYS] = (&mut scores[r * np + j0..r * np + j0 + KEYS])
                    .try_into()
                    .unwrap();
                for l in 0..KEYS {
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
        // Weighted sum of values: 4 rows × 32 outputs per tile, again in
        // named accumulators.
        let (mut a0, mut a1, mut a2, mut a3) = ([0f32; D], [0f32; D], [0f32; D], [0f32; D]);
        for (j, vr) in vh[..valid * D].chunks_exact(D).enumerate() {
            let vr: &[f32; D] = vr.try_into().unwrap();
            axpy::<F, D>(&mut a0, scores[j], vr);
            axpy::<F, D>(&mut a1, scores[np + j], vr);
            axpy::<F, D>(&mut a2, scores[2 * np + j], vr);
            axpy::<F, D>(&mut a3, scores[3 * np + j], vr);
        }
        let acc = [a0, a1, a2, a3];
        for r in 0..rows {
            let at = (base + i0 + r) * hid + off;
            std::slice::from_raw_parts_mut(out.add(at), D).copy_from_slice(&acc[r]);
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
    /// Query `i` sees keys `0..causal + i + 1`.
    pub causal: Option<usize>,
    /// Output rows are `out_stride` floats apart.
    pub out_stride: usize,
}

/// Scratch floats [`head_general`] needs.
pub fn general_scratch_len(d: usize, nk: usize) -> usize {
    d * nk + nk
}

multiversion! {
    /// Computes one [`Head`] into `out` (this head's columns of `nq` rows).
    ///
    /// # Safety
    ///
    /// `out` points at `nq` rows of `out_stride` writable floats. Calls for
    /// different heads write disjoint columns and may run at the same time.
    pub unsafe fn head_general(a: &Head<'_>, scratch: &mut [f32], out: *mut f32) {
        let (d, nk, off) = (a.d, a.nk, a.off);
        if nk == 0 {
            for i in 0..a.nq {
                std::slice::from_raw_parts_mut(out.add(i * a.out_stride + off), d).fill(0.0);
            }
            return;
        }
        let (kt, scores) = scratch.split_at_mut(d * nk);
        for j in 0..nk {
            let kr = &a.k[j * a.kv_stride + off..j * a.kv_stride + off + d];
            for c in 0..d {
                kt[c * nk + j] = kr[c];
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
                    *s = fma::<FMA>(qc, kv, *s);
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
            softmax_row::<FMA>(sc);
            let o = std::slice::from_raw_parts_mut(out.add(i * a.out_stride + off), d);
            o.fill(0.0);
            for (j, &p) in sc.iter().enumerate() {
                let vr = &a.v[j * a.kv_stride + off..j * a.kv_stride + off + d];
                for (ov, &vv) in o.iter_mut().zip(vr) {
                    *ov = fma::<FMA>(p, vv, *ov);
                }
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
}
