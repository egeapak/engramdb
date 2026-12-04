//! Whole-pass uint8 Transformer encoder execution on a [`Team`].
//!
//! Runs every layer inside a single [`Team::run`] invocation so threads stay
//! hot across all 6 projections, self-attention, and residual+norm steps with
//! only a [`crate::team::SpinBarrier`] between steps—eliminating per-op Rayon
//! wake-up overhead on short queries while scaling cleanly on multi-core CPUs.
//!
//! Also supports unpadded batch token packing (`seq_lens` with >1 sequence):
//! all sequences' tokens are concatenated into one `[total_tokens, hidden]`
//! matrix for every linear projection (maximizing AMX/VNNI/AVX2 tile reuse),
//! while dynamic quantization ranges and self-attention stay strictly
//! per-sequence so a text's output never depends on the batch it is in.

use crate::kernels::attention::{self as attn, AttnShape, Head};
use crate::kernels::math;
use crate::kernels::qgemm::{
    pad_k, qgemm_tile, release_tiles, Epilogue, PackedWeights, QuantizedRows,
};
use crate::kernels::quant::{params_from_range, QParams};
use crate::team::{Member, Shared, Team};

/// Up to this many values (`m * k`), each member scans the per-sequence range
/// itself instead of paying a barrier to share per-row ranges.
const SMALL_TENSOR: usize = 32 * 1024;

/// Rows per matrix-multiply work item (two AMX tiles, eight VNNI tiles).
const ROW_BLOCK: usize = 32;

/// Normalization variant for [`run_u8_encoder_pass`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PassNorm {
    LayerNorm { eps: f32 },
    RmsNorm { eps: f32 },
}

/// Borrowed uint8 weights and norms for one Post-LN Transformer encoder layer.
pub struct U8LayerRef<'a> {
    pub query_w: &'a PackedWeights,
    pub query_b: Option<&'a [f32]>,
    pub key_w: &'a PackedWeights,
    pub key_b: Option<&'a [f32]>,
    pub value_w: &'a PackedWeights,
    pub value_b: Option<&'a [f32]>,
    pub attn_out_w: &'a PackedWeights,
    pub attn_out_b: Option<&'a [f32]>,
    pub attn_norm_gamma: &'a [f32],
    pub attn_norm_beta: &'a [f32],
    pub ffn_up_w: &'a PackedWeights,
    pub ffn_up_b: Option<&'a [f32]>,
    pub ffn_down_w: &'a PackedWeights,
    pub ffn_down_b: Option<&'a [f32]>,
    pub ffn_norm_gamma: &'a [f32],
    pub ffn_norm_beta: &'a [f32],
}

/// Reusable scratch buffers for [`run_u8_encoder_pass`] (zero per-call heap
/// allocations once warmed up).
#[derive(Debug, Default)]
pub struct PassBuffers {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    ctx: Vec<f32>,
    tmp: Vec<f32>,
    x2: Vec<f32>,
    inter: Vec<f32>,
    qa: Vec<u8>,
    row_sums: Vec<i32>,
    row_q: Vec<QParams>,
    row_range: Vec<(f32, f32)>,
    attn_scratch: Vec<f32>,
}

struct Packing {
    start: Vec<usize>,
    seq_of: Vec<usize>,
}

impl Packing {
    fn new(lens: &[usize]) -> Self {
        let mut start = Vec::with_capacity(lens.len() + 1);
        let total: usize = lens.iter().sum();
        let mut seq_of = Vec::with_capacity(total);
        start.push(0);
        for (b, &l) in lens.iter().enumerate() {
            start.push(start[b] + l);
            seq_of.extend(std::iter::repeat_n(b, l));
        }
        Self { start, seq_of }
    }

    #[inline]
    fn rows(&self) -> usize {
        self.seq_of.len()
    }

    #[inline]
    fn len(&self, b: usize) -> usize {
        self.start[b + 1] - self.start[b]
    }
}

struct QBufs {
    qa: Shared<u8>,
    row_sums: Shared<i32>,
    row_q: Shared<QParams>,
    row_range: Shared<(f32, f32)>,
}

struct Bufs {
    x: Shared<f32>,
    q: Shared<f32>,
    k: Shared<f32>,
    v: Shared<f32>,
    ctx: Shared<f32>,
    tmp: Shared<f32>,
    x2: Shared<f32>,
    inter: Shared<f32>,
    qb: QBufs,
    scratch: Shared<f32>,
    scratch_len: usize,
}

struct Job<'a> {
    w: &'a PackedWeights,
    bias: Option<&'a [f32]>,
    out: *mut f32,
    epi: Epilogue,
}

// SAFETY: `Job` is constructed inside `run_u8_encoder_pass` and only passed to
// `gemm_step` where concurrent team members write disjoint `(panel, row)` tiles.
unsafe impl Sync for Job<'_> {}

fn attention_items(t: &Member<'_>, pack: &Packing, heads: usize) -> Vec<(usize, usize)> {
    let batch = pack.start.len() - 1;
    let cost = |b: usize| (pack.len(b) * pack.len(b)).max(1);
    let total: usize = (0..batch).map(|b| cost(b) * heads).sum();
    let (lo, hi) = t.share(total);
    let mut items = Vec::new();
    let mut at = 0;
    for b in 0..batch {
        for hd in 0..heads {
            if at >= lo && at < hi {
                items.push((b, hd));
            }
            at += cost(b);
        }
    }
    items
}

unsafe fn quantize_step(t: &Member<'_>, b: &QBufs, pack: &Packing, src: &Shared<f32>, k: usize) {
    let m = pack.rows();
    let (r0, r1) = t.share(m);
    let src = &src.get()[..m * k];
    let small = m * k <= SMALL_TENSOR;
    if !small {
        for (r, range) in (r0..r1).zip(b.row_range.part(r0, r1)) {
            *range = math::min_max(&src[r * k..(r + 1) * k]);
        }
        t.sync();
    }
    let kp = pad_k(k);
    let mut r = r0;
    while r < r1 {
        let seq = pack.seq_of[r];
        let end = r1.min(pack.start[seq + 1]);
        let rows = pack.start[seq]..pack.start[seq + 1];
        let (lo, hi) = if small {
            math::min_max(&src[rows.start * k..rows.end * k])
        } else {
            b.row_range.get()[rows]
                .iter()
                .fold((0f32, 0f32), |(lo, hi), &(l, h)| (lo.min(l), hi.max(h)))
        };
        let qp = params_from_range(lo, hi);
        math::quantize_rows_fast(
            &src[r * k..end * k],
            k,
            kp,
            qp.scale,
            qp.zero_point,
            b.qa.part(r * kp, end * kp),
            b.row_sums.part(r, end),
        );
        b.row_q.part(r, end).fill(qp);
        r = end;
    }
    t.sync();
}

unsafe fn gemm_step(t: &Member<'_>, b: &QBufs, m: usize, k: usize, jobs: &[Job<'_>]) {
    let kp = pad_k(k);
    let a = QuantizedRows {
        data: &b.qa.get()[..m * kp],
        row_sums: &b.row_sums.get()[..m],
        m,
        row_q: &b.row_q.get()[..m],
    };
    let blocks = m.div_ceil(ROW_BLOCK);
    let total: usize = jobs.iter().map(|j| j.w.panels() * blocks).sum();
    let (i0, i1) = t.share(total);
    let mut base = 0;
    for j in jobs {
        let items = j.w.panels() * blocks;
        for i in i0.max(base)..i1.min(base + items) {
            let local = i - base;
            let (p, rb) = (local / blocks, local % blocks);
            let (m0, m1) = (rb * ROW_BLOCK, ((rb + 1) * ROW_BLOCK).min(m));
            qgemm_tile(&a, j.w, j.bias, j.out, p, m0, m1, j.epi);
        }
        base += items;
    }
    t.sync();
}

fn add_rms_norm_rows(a: &[f32], b: &[f32], gamma: &[f32], eps: f32, out: &mut [f32]) {
    let d = gamma.len();
    for ((ar, br), or) in a
        .chunks_exact(d)
        .zip(b.chunks_exact(d))
        .zip(out.chunks_exact_mut(d))
    {
        let mut sq = 0.0f32;
        for ((&av, &bv), ov) in ar.iter().zip(br).zip(or.iter_mut()) {
            let s = av + bv;
            *ov = s;
            sq += s * s;
        }
        let inv = 1.0 / (sq / d as f32 + eps).sqrt();
        for (ov, &g) in or.iter_mut().zip(gamma) {
            *ov = *ov * inv * g;
        }
    }
}

/// Runs all `layers` of a uint8 Post-LN Transformer encoder in place on `x`
/// (`[total_tokens, hidden_size]`), packed across `seq_lens`, using `team`.
///
/// `emb_norm` (if `Some((gamma, beta))`) is applied to `x` at the start of the
/// team pass so even the embedding normalization is parallelized.
#[allow(clippy::too_many_arguments)]
pub fn run_u8_encoder_pass(
    team: &Team,
    layers: &[U8LayerRef<'_>],
    hidden_size: usize,
    heads: usize,
    intermediate_size: usize,
    norm: PassNorm,
    ffn_epilogue: Epilogue,
    emb_norm: Option<(&[f32], &[f32])>,
    seq_lens: &[usize],
    attn_bias: Option<&[f32]>,
    x: &mut [f32],
    bufs: &mut PassBuffers,
) {
    let pack = Packing::new(seq_lens);
    let m = pack.rows();
    assert_eq!(x.len(), m * hidden_size, "x shape mismatch");
    if m == 0 || layers.is_empty() {
        return;
    }
    assert!(heads > 0, "num_heads must be >= 1");
    if attn_bias.is_some() {
        assert_eq!(
            seq_lens.len(),
            1,
            "attn_bias is only supported for single-sequence passes"
        );
    }

    let max_attn_dim = layers
        .iter()
        .map(|l| l.query_w.n)
        .max()
        .unwrap_or(hidden_size);
    let max_head_dim = max_attn_dim / heads;
    let max_seq = seq_lens.iter().copied().max().unwrap_or(1);
    let threads = team.threads();

    let mh = m * hidden_size;
    let ma = m * max_attn_dim;
    let mi = m * intermediate_size;
    let max_kp = pad_k(hidden_size.max(max_attn_dim).max(intermediate_size));

    bufs.q.resize(ma, 0.0);
    bufs.k.resize(ma, 0.0);
    bufs.v.resize(ma, 0.0);
    bufs.ctx.resize(ma, 0.0);
    bufs.tmp.resize(mh, 0.0);
    bufs.x2.resize(mh, 0.0);
    bufs.inter.resize(mi, 0.0);
    bufs.qa.resize(m * max_kp, 0);
    bufs.row_sums.resize(m, 0);
    bufs.row_q.resize(
        m,
        QParams {
            scale: 1.0,
            zero_point: 0,
        },
    );
    bufs.row_range.resize(m, (0.0, 0.0));

    let scratch_len = if attn_bias.is_some() {
        attn::general_scratch_len(max_head_dim, max_seq)
    } else {
        attn::scratch_len(AttnShape {
            batch: 1,
            seq: max_seq,
            heads,
            head_dim: max_head_dim,
        })
    };
    bufs.attn_scratch.resize(scratch_len * threads, 0.0);

    let shared = Bufs {
        x: Shared::new(x),
        q: Shared::new(&mut bufs.q[..ma]),
        k: Shared::new(&mut bufs.k[..ma]),
        v: Shared::new(&mut bufs.v[..ma]),
        ctx: Shared::new(&mut bufs.ctx[..ma]),
        tmp: Shared::new(&mut bufs.tmp[..mh]),
        x2: Shared::new(&mut bufs.x2[..mh]),
        inter: Shared::new(&mut bufs.inter[..mi]),
        qb: QBufs {
            qa: Shared::new(&mut bufs.qa[..m * max_kp]),
            row_sums: Shared::new(&mut bufs.row_sums[..m]),
            row_q: Shared::new(&mut bufs.row_q[..m]),
            row_range: Shared::new(&mut bufs.row_range[..m]),
        },
        scratch: Shared::new(&mut bufs.attn_scratch[..scratch_len * threads]),
        scratch_len,
    };

    let last = layers.len() - 1;
    team.run(|t| {
        let (r0, r1) = t.share(m);
        let attn_items = attention_items(t, &pack, heads);

        // SAFETY: Every team member writes disjoint row/panel/head slices in
        // each step and synchronizes at `t.sync()` before any subsequent read.
        unsafe {
            if let Some((eg, eb)) = emb_norm {
                match norm {
                    PassNorm::LayerNorm { eps } => {
                        math::layer_norm(
                            shared.x.part(r0 * hidden_size, r1 * hidden_size),
                            eg,
                            eb,
                            eps,
                        );
                    }
                    PassNorm::RmsNorm { eps } => {
                        let dst = shared.x.part(r0 * hidden_size, r1 * hidden_size);
                        for row in dst.chunks_exact_mut(hidden_size) {
                            let sq: f32 = row.iter().map(|&v| v * v).sum();
                            let inv = 1.0 / (sq / hidden_size as f32 + eps).sqrt();
                            for (v, &g) in row.iter_mut().zip(eg) {
                                *v = *v * inv * g;
                            }
                        }
                    }
                }
                t.sync();
            }

            quantize_step(t, &shared.qb, &pack, &shared.x, hidden_size);

            for (li, l) in layers.iter().enumerate() {
                let attn_dim = l.query_w.n;
                let head_dim = attn_dim / heads;

                // 1. Q, K, V from one quantized copy of x.
                let qkv_jobs = [
                    Job {
                        w: l.query_w,
                        bias: l.query_b,
                        out: shared.q.ptr(),
                        epi: Epilogue::Plain,
                    },
                    Job {
                        w: l.key_w,
                        bias: l.key_b,
                        out: shared.k.ptr(),
                        epi: Epilogue::Plain,
                    },
                    Job {
                        w: l.value_w,
                        bias: l.value_b,
                        out: shared.v.ptr(),
                        epi: Epilogue::Plain,
                    },
                ];
                gemm_step(t, &shared.qb, m, hidden_size, &qkv_jobs);

                // 2. Self-attention over cost-balanced (sequence, head) items.
                let scratch = shared
                    .scratch
                    .part(t.id * shared.scratch_len, (t.id + 1) * shared.scratch_len);
                let (q_all, k_all, v_all) = (shared.q.get(), shared.k.get(), shared.v.get());
                let inv_sqrt_d = (head_dim as f32).sqrt();
                for &(seq_idx, hd) in &attn_items {
                    let (s0, len) = (pack.start[seq_idx], pack.len(seq_idx));
                    let rows = s0 * attn_dim..(s0 + len) * attn_dim;
                    let (qs, ks, vs) = (&q_all[rows.clone()], &k_all[rows.clone()], &v_all[rows]);
                    if let Some(bias_all) = attn_bias {
                        let head_bias = &bias_all[hd * len * len..(hd + 1) * len * len];
                        let head = Head {
                            q: qs,
                            q_stride: attn_dim,
                            k: ks,
                            v: vs,
                            kv_stride: attn_dim,
                            off: hd * head_dim,
                            d: head_dim,
                            nq: len,
                            nk: len,
                            div: inv_sqrt_d,
                            bias: Some(head_bias),
                            alibi: None,
                            causal: None,
                            out_stride: attn_dim,
                        };
                        attn::head_general(&head, scratch, shared.ctx.ptr().add(s0 * attn_dim));
                    } else {
                        let shape = AttnShape {
                            batch: 1,
                            seq: len,
                            heads,
                            head_dim,
                        };
                        attn::head(
                            shape,
                            0,
                            hd,
                            qs,
                            ks,
                            vs,
                            len,
                            scratch,
                            shared.ctx.ptr().add(s0 * attn_dim),
                        );
                    }
                }
                t.sync();

                // 3. Attention output projection + residual + norm.
                quantize_step(t, &shared.qb, &pack, &shared.ctx, attn_dim);
                gemm_step(
                    t,
                    &shared.qb,
                    m,
                    attn_dim,
                    &[Job {
                        w: l.attn_out_w,
                        bias: l.attn_out_b,
                        out: shared.tmp.ptr(),
                        epi: Epilogue::Plain,
                    }],
                );
                {
                    let tmp_s = &shared.tmp.get()[r0 * hidden_size..r1 * hidden_size];
                    let x_s = &shared.x.get()[r0 * hidden_size..r1 * hidden_size];
                    let x2_s = shared.x2.part(r0 * hidden_size, r1 * hidden_size);
                    match norm {
                        PassNorm::LayerNorm { eps } => {
                            math::add_layer_norm(
                                tmp_s,
                                x_s,
                                l.attn_norm_gamma,
                                l.attn_norm_beta,
                                eps,
                                x2_s,
                            );
                        }
                        PassNorm::RmsNorm { eps } => {
                            add_rms_norm_rows(tmp_s, x_s, l.attn_norm_gamma, eps, x2_s);
                        }
                    }
                    t.sync();
                }

                // 4. FFN up (with fused GELU/ReLU epilogue) + FFN down + residual + norm.
                quantize_step(t, &shared.qb, &pack, &shared.x2, hidden_size);
                gemm_step(
                    t,
                    &shared.qb,
                    m,
                    hidden_size,
                    &[Job {
                        w: l.ffn_up_w,
                        bias: l.ffn_up_b,
                        out: shared.inter.ptr(),
                        epi: ffn_epilogue,
                    }],
                );
                quantize_step(t, &shared.qb, &pack, &shared.inter, intermediate_size);
                gemm_step(
                    t,
                    &shared.qb,
                    m,
                    intermediate_size,
                    &[Job {
                        w: l.ffn_down_w,
                        bias: l.ffn_down_b,
                        out: shared.tmp.ptr(),
                        epi: Epilogue::Plain,
                    }],
                );
                {
                    let tmp_s = &shared.tmp.get()[r0 * hidden_size..r1 * hidden_size];
                    let x2_s = &shared.x2.get()[r0 * hidden_size..r1 * hidden_size];
                    let x_dst = shared.x.part(r0 * hidden_size, r1 * hidden_size);
                    match norm {
                        PassNorm::LayerNorm { eps } => {
                            math::add_layer_norm(
                                tmp_s,
                                x2_s,
                                l.ffn_norm_gamma,
                                l.ffn_norm_beta,
                                eps,
                                x_dst,
                            );
                        }
                        PassNorm::RmsNorm { eps } => {
                            add_rms_norm_rows(tmp_s, x2_s, l.ffn_norm_gamma, eps, x_dst);
                        }
                    }
                    t.sync();
                }

                if li != last {
                    quantize_step(t, &shared.qb, &pack, &shared.x, hidden_size);
                }
            }
        }
        release_tiles();
    });
}
