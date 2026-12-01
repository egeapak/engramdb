//! The uint8 model's forward pass on fused kernels and a [`Team`] of
//! threads: plain buffers, no Burn dispatch per operation, and one barrier
//! between steps instead of a pool task per step.
//!
//! Same operations in the same order as [`Bert::layer_forward`], with two
//! differences in what a batch means:
//!
//! - **No padding rows.** The sequences of a batch are packed one after the
//!   other, each at its own length, so no work is spent on padding.
//! - **Quantization ranges per sequence.** `DynamicQuantizeLinear` takes one
//!   range over the whole tensor, which in a padded batch mixes every
//!   sequence (and the padding) into every other sequence's rounding. Here
//!   each sequence gets the range of its own rows. A sequence's vector is
//!   then the same whether it is embedded alone or in any batch, and alone
//!   it is exactly the ONNX graph's computation.
//!
//! Every value is computed by exactly one thread with the same code whatever
//! the thread count (integer sums are exact, and min/max reductions are
//! order-free), so the output does not depend on the number of threads.

use super::{Bert, Linear};
use crate::kernels::attention::{self as attn, AttnShape};
use crate::kernels::math;
use crate::kernels::qgemm::{
    pad_k, qgemm_tile, release_tiles, Epilogue, PackedWeights, QuantizedRows,
};
use crate::kernels::quant::{params_from_range, QParams};
use crate::profile::stage;
use crate::team::{Member, Shared, Team};

/// Up to this many values (`m · k`), [`quantize`] has every member scan the
/// ranges it needs itself instead of sharing per-row ranges across a barrier.
const SMALL_TENSOR: usize = 32 * 1024;

/// Rows per matrix-multiply work item (two AMX tiles, eight VNNI tiles).
const ROW_BLOCK: usize = 32;

/// Profile stage indices (see [`crate::profile::STAGES`]).
const S_EMBED: usize = 0;
const S_QUANT: usize = 1;
const S_GEMM: usize = 2;
const S_ATTN: usize = 3;
const S_NORM: usize = 4;
const S_GELU: usize = 5;

/// The packed batch: sequence `b` is rows `start[b]..start[b + 1]`.
pub(super) struct Packing {
    pub start: Vec<usize>,
    /// The sequence of each row.
    pub seq_of: Vec<usize>,
}

impl Packing {
    pub fn new(lens: &[usize]) -> Self {
        let mut start = Vec::with_capacity(lens.len() + 1);
        let mut seq_of = Vec::with_capacity(lens.iter().sum());
        start.push(0);
        for (b, &l) in lens.iter().enumerate() {
            start.push(start[b] + l);
            seq_of.extend(std::iter::repeat_n(b, l));
        }
        Self { start, seq_of }
    }

    pub fn rows(&self) -> usize {
        self.seq_of.len()
    }

    pub fn len(&self, b: usize) -> usize {
        self.start[b + 1] - self.start[b]
    }
}

/// Buffers of one pass, shared by the team.
struct Bufs {
    x: Shared<f32>,
    x2: Shared<f32>,
    q: Shared<f32>,
    k: Shared<f32>,
    v: Shared<f32>,
    ctx: Shared<f32>,
    tmp: Shared<f32>,
    inter: Shared<f32>,
    qa: Shared<u8>,
    row_sums: Shared<i32>,
    row_q: Shared<QParams>,
    /// (min, max) of each row, for the per-sequence ranges.
    row_range: Shared<(f32, f32)>,
    /// One attention scratch area per member.
    scratch: Shared<f32>,
    scratch_len: usize,
}

/// One matrix multiply of a step: weights, bias, output, epilogue.
struct Job<'a> {
    w: &'a PackedWeights,
    bias: &'a [f32],
    out: *mut f32,
    epi: Epilogue,
}

impl Bert {
    /// Runs the encoder on `x`, the packed `[rows, hidden]` embeddings, in
    /// place.
    pub(super) fn forward_team(&self, team: &Team, x: &mut [f32], pack: &Packing) {
        let h = self.config.hidden_size;
        let heads = self.config.num_attention_heads;
        let inter_n = self.config.intermediate_size;
        let m = pack.rows();
        let batch = pack.start.len() - 1;
        let longest = (0..batch).map(|b| pack.len(b)).max().unwrap_or(0);
        let threads = team.threads();
        let scratch_len = attn::scratch_len(AttnShape {
            batch: 1,
            seq: longest,
            heads,
            head_dim: h / heads,
        });
        let kp_max = pad_k(inter_n.max(h));

        let mut x2 = vec![0f32; m * h];
        // One area holds Q, K, V and the attention context, then the
        // feed-forward's intermediate activations, then the multiply
        // outputs that feed each residual LayerNorm (`tmp`). Their lives do
        // not overlap: the context and the intermediate activations are dead
        // once quantized into `qa`, and Q, K and V once attention is done.
        // This halves a run's buffers (10 → 5 `[m, hidden]` f32 tensors for
        // MiniLM).
        let mut work = vec![0f32; (4 * m * h).max(m * inter_n)];
        let w = work.as_mut_ptr();
        // SAFETY: every range is inside `work`, which outlives the pass; the
        // steps that write one view and read another are separated by
        // barriers, as for any other buffer.
        let (q, k, v, ctx, inter, tmp) = unsafe {
            (
                Shared::from_raw(w, m * h),
                Shared::from_raw(w.add(m * h), m * h),
                Shared::from_raw(w.add(2 * m * h), m * h),
                Shared::from_raw(w.add(3 * m * h), m * h),
                Shared::from_raw(w, m * inter_n),
                Shared::from_raw(w, m * h),
            )
        };
        let mut qa = vec![0u8; m * kp_max];
        let mut row_sums = vec![0i32; m];
        let mut row_q = vec![
            QParams {
                scale: 1.0,
                zero_point: 0
            };
            m
        ];
        let mut row_range = vec![(0f32, 0f32); m];
        let mut scratch = vec![0f32; scratch_len * threads];
        let b = Bufs {
            x: Shared::new(x),
            x2: Shared::new(&mut x2),
            q,
            k,
            v,
            ctx,
            tmp,
            inter,
            qa: Shared::new(&mut qa),
            row_sums: Shared::new(&mut row_sums),
            row_q: Shared::new(&mut row_q),
            row_range: Shared::new(&mut row_range),
            scratch: Shared::new(&mut scratch),
            scratch_len,
        };

        team.run(|t| {
            // SAFETY (whole call): every write is to rows, heads or (panel,
            // row block) items this member owns in that step, and every read
            // of another member's data comes after a barrier.
            unsafe { self.member(t, &b, pack) };
            release_tiles();
        });
    }

    unsafe fn member(&self, t: &Member<'_>, b: &Bufs, pack: &Packing) {
        let h = self.config.hidden_size;
        let inter_n = self.config.intermediate_size;
        let heads = self.config.num_attention_heads;
        let eps = self.config.layer_norm_eps as f32;
        let m = pack.rows();
        let (r0, r1) = t.share(m);
        let timed = |i: usize, f: &mut dyn FnMut()| {
            if t.id == 0 {
                stage(i, f)
            } else {
                f()
            }
        };
        let attn_items = attention_items(t, pack, heads);

        // Embedding LayerNorm, then the first quantization.
        timed(S_EMBED, &mut || {
            math::layer_norm(
                b.x.part(r0 * h, r1 * h),
                &self.emb_norm.g,
                &self.emb_norm.b,
                eps,
            );
            t.sync();
        });
        timed(S_QUANT, &mut || quantize(t, b, pack, &b.x, h));

        let last = self.layers.len().saturating_sub(1);
        for (li, l) in self.layers.iter().enumerate() {
            // Q, K, V from one quantized copy of x.
            timed(S_GEMM, &mut || {
                let jobs = [
                    job(&l.query, &b.q, Epilogue::Plain),
                    job(&l.key, &b.k, Epilogue::Plain),
                    job(&l.value, &b.v, Epilogue::Plain),
                ];
                gemm(t, b, m, h, &jobs);
            });
            // Attention, one (sequence, head) per item.
            timed(S_ATTN, &mut || {
                let scratch = b
                    .scratch
                    .part(t.id * b.scratch_len, (t.id + 1) * b.scratch_len);
                let (q, k, v) = (b.q.get(), b.k.get(), b.v.get());
                for &(seq, hd) in &attn_items {
                    let (s0, len) = (pack.start[seq], pack.len(seq));
                    let shape = AttnShape {
                        batch: 1,
                        seq: len,
                        heads,
                        head_dim: h / heads,
                    };
                    let rows = s0 * h..(s0 + len) * h;
                    let (q, k, v) = (&q[rows.clone()], &k[rows.clone()], &v[rows]);
                    attn::head(shape, 0, hd, q, k, v, len, scratch, b.ctx.ptr().add(s0 * h));
                }
                t.sync();
            });
            timed(S_QUANT, &mut || quantize(t, b, pack, &b.ctx, h));
            // Attention output, residual and LayerNorm.
            timed(S_GEMM, &mut || {
                gemm(t, b, m, h, &[job(&l.attn_out, &b.tmp, Epilogue::Plain)])
            });
            timed(S_NORM, &mut || {
                let (tmp, x) = (&b.tmp.get()[r0 * h..r1 * h], &b.x.get()[r0 * h..r1 * h]);
                math::add_layer_norm(
                    tmp,
                    x,
                    &l.attn_norm.g,
                    &l.attn_norm.b,
                    eps,
                    b.x2.part(r0 * h, r1 * h),
                );
                t.sync();
            });
            timed(S_QUANT, &mut || quantize(t, b, pack, &b.x2, h));
            // Feed-forward: the GELU runs in the multiply's epilogue.
            timed(S_GELU, &mut || {
                gemm(t, b, m, h, &[job(&l.inter, &b.inter, Epilogue::Gelu)])
            });
            timed(S_QUANT, &mut || quantize(t, b, pack, &b.inter, inter_n));
            timed(S_GEMM, &mut || {
                gemm(t, b, m, inter_n, &[job(&l.out, &b.tmp, Epilogue::Plain)])
            });
            timed(S_NORM, &mut || {
                let (tmp, x2) = (&b.tmp.get()[r0 * h..r1 * h], &b.x2.get()[r0 * h..r1 * h]);
                math::add_layer_norm(
                    tmp,
                    x2,
                    &l.out_norm.g,
                    &l.out_norm.b,
                    eps,
                    b.x.part(r0 * h, r1 * h),
                );
                t.sync();
            });
            if li != last {
                timed(S_QUANT, &mut || quantize(t, b, pack, &b.x, h));
            }
        }
    }
}

/// This member's (sequence, head) attention items. An item costs about
/// `len²`, so the split is by cost, not by count: member `t` takes the items
/// whose cost starts in its share of the total.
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

/// Quantizes `src` (`[m, k]`) into the shared `qa`, `row_sums` and `row_q`,
/// each member its own rows, with one range per sequence.
unsafe fn quantize(t: &Member<'_>, b: &Bufs, pack: &Packing, src: &Shared<f32>, k: usize) {
    let m = pack.rows();
    let (r0, r1) = t.share(m);
    let src = &src.get()[..m * k];
    // 1. Each member: the range of each of its rows. For a small tensor
    //    every member instead scans its sequences' rows itself, which costs
    //    less than the barrier it saves (measured on the query path).
    let small = m * k <= SMALL_TENSOR;
    if !small {
        for (r, range) in (r0..r1).zip(b.row_range.part(r0, r1)) {
            *range = math::min_max(&src[r * k..(r + 1) * k]);
        }
        t.sync();
    }
    // 2. Each member: its rows, a run of rows of one sequence at a time,
    //    with that sequence's range (read from every member's rows).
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

fn job<'a>(l: &'a Linear, out: &Shared<f32>, epi: Epilogue) -> Job<'a> {
    // Without `fp32-reference`, `Quant` is the only variant.
    #[allow(irrefutable_let_patterns)]
    let Linear::Quant { w, bias } = l
    else {
        unreachable!("forward_team runs only on quantized layers");
    };
    Job {
        w,
        bias,
        out: out.ptr(),
        epi,
    }
}

/// Runs `jobs` (multiplies of the same quantized input `[m, k]`) split into
/// (job, panel, row block) items, each member a contiguous share in
/// panel-major order so a member reuses a weight panel across row blocks.
unsafe fn gemm(t: &Member<'_>, b: &Bufs, m: usize, k: usize, jobs: &[Job<'_>]) {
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
            let bias = (!j.bias.is_empty()).then_some(j.bias);
            qgemm_tile(&a, j.w, bias, j.out, p, m0, m1, j.epi);
        }
        base += items;
    }
    t.sync();
}
