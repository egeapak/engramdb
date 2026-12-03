//! The steps every uint8 encoder's forward pass is made of, run by a
//! [`Team`](crate::team::Team): per-sequence dynamic quantization, the
//! quantized matrix multiplies, and the split of attention work.
//!
//! See [`crate::bert`]'s `fast` module for the rules these follow (packed
//! batches, quantization ranges per sequence, output independent of the
//! thread count).

use crate::kernels::math;
use crate::kernels::qgemm::{pad_k, qgemm_tile, Epilogue, PackedWeights, QuantizedRows};
use crate::kernels::quant::{params_from_range, QParams};
use crate::layers::Linear;
use crate::team::{Member, Shared};

/// The quantized copy of one activation tensor, shared by the team.
pub(crate) struct QBufs {
    pub qa: Shared<u8>,
    pub row_sums: Shared<i32>,
    pub row_q: Shared<QParams>,
    /// (min, max) of each row, for the per-sequence ranges.
    pub row_range: Shared<(f32, f32)>,
}

/// Up to this many values (`m · k`), [`quantize`] has every member scan the
/// ranges it needs itself instead of sharing per-row ranges across a barrier.
const SMALL_TENSOR: usize = 32 * 1024;

/// Rows per matrix-multiply work item (two AMX tiles, eight VNNI tiles).
const ROW_BLOCK: usize = 32;

/// The packed batch: sequence `b` is rows `start[b]..start[b + 1]`.
pub(crate) struct Packing {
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

/// One matrix multiply of a step: weights, bias, output, epilogue.
pub(crate) struct Job<'a> {
    w: &'a PackedWeights,
    bias: &'a [f32],
    out: *mut f32,
    epi: Epilogue,
}

/// This member's (sequence, head) attention items. An item costs about
/// `len²`, so the split is by cost, not by count: member `t` takes the items
/// whose cost starts in its share of the total.
pub(crate) fn attention_items(t: &Member<'_>, pack: &Packing, heads: usize) -> Vec<(usize, usize)> {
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
pub(crate) unsafe fn quantize(
    t: &Member<'_>,
    b: &QBufs,
    pack: &Packing,
    src: &Shared<f32>,
    k: usize,
) {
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

pub(crate) fn job<'a>(l: &'a Linear, out: &Shared<f32>, epi: Epilogue) -> Job<'a> {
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
pub(crate) unsafe fn gemm(t: &Member<'_>, b: &QBufs, m: usize, k: usize, jobs: &[Job<'_>]) {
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
