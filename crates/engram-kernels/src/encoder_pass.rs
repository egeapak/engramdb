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

use crate::kernels::attention::{self as attn, AttnShape, Head, RelBias};
use crate::kernels::math;
use crate::kernels::qgemm::{
    pad_k, qgemm_geglu_tile, qgemm_tile, Epilogue, PackedWeights, QuantizedRows, TileGuard, PANEL,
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

/// What is added to the attention scores of [`run_u8_encoder_pass`].
#[derive(Debug, Clone, Copy)]
pub enum PassAttention<'a> {
    /// Nothing (BERT).
    Plain,
    /// A `[heads, seq, seq]` matrix; only for a pass of one sequence.
    Bias(&'a [f32]),
    /// ALiBi: `slope · |i − j|`, one slope per head (JinaBERT).
    Alibi(&'a [f32]),
    /// Disentangled attention (DeBERTa-v3).
    Relative(&'a RelativeAttention<'a>),
}

/// Zeros after the relative embedding rows in each row of
/// [`RelativeAttention::layers`], for the 32-wide tiles of
/// [`rel_bias`](attn::rel_bias).
pub const REL_PAD: usize = 32;

/// The relative position part of DeBERTa's attention: the scores of a head are
/// `q_i · (k_j / s) + q_i · pos_k[r] / s + k_j · pos_q[r] / s` with
/// `s = √(3 · head size)` and `r` the embedding row of `i − j`.
#[derive(Debug, Clone, Copy)]
pub struct RelativeAttention<'a> {
    /// For each layer the key and the query projection of the relative
    /// embeddings, transposed: `[attention width][rows + REL_PAD]`.
    pub layers: &'a [(&'a [f32], &'a [f32])],
    /// Relative embedding rows.
    pub rows: usize,
    /// The row of each `i − j`, from `−(max_len − 1)` to `max_len − 1`,
    /// nondecreasing.
    pub index: &'a [u16],
}

impl RelativeAttention<'_> {
    /// The longest sequence `index` covers.
    pub fn max_len(&self) -> usize {
        self.index.len().div_ceil(2)
    }

    /// The part of `index` for a sequence of `n` tokens (`2n − 1` entries).
    fn index(&self, n: usize) -> &[u16] {
        let max_len = self.max_len();
        &self.index[max_len - n..max_len + n - 1]
    }

    fn scratch_len(&self, longest: usize) -> usize {
        let index = self.index(longest);
        let width = usize::from(index[2 * longest - 2]) - usize::from(index[0]) + 1;
        attn::rel_bias_scratch_len(longest, width)
    }

    fn check(&self, layers: &[U8LayerRef<'_>], longest: usize) {
        assert_eq!(self.layers.len(), layers.len(), "relative layers");
        assert_eq!(self.index.len() % 2, 1, "relative index length");
        assert!(
            longest <= self.max_len(),
            "sequence of {longest} tokens, the relative positions cover {}",
            self.max_len()
        );
        assert!(
            self.index.is_sorted() && self.index.iter().all(|&r| usize::from(r) < self.rows),
            "relative index must be nondecreasing and within {} rows",
            self.rows
        );
        for ((k, q), l) in self.layers.iter().zip(layers) {
            let need = l.query_w.n * (self.rows + REL_PAD);
            assert!(
                k.len() == need && q.len() == need,
                "relative projections of {} and {} values, expected {need}",
                k.len(),
                q.len()
            );
        }
    }
}

/// The feed-forward activation of [`run_u8_encoder_pass`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassFfn {
    /// `ffn_up` has `intermediate_size` outputs, with this epilogue.
    Fused(Epilogue),
    /// `ffn_up` has `2 · intermediate_size` outputs: `GELU(first half) ·
    /// second half` (JinaBERT).
    GeGlu,
}

impl PassFfn {
    fn up_width(self, intermediate_size: usize) -> usize {
        match self {
            Self::Fused(_) => intermediate_size,
            Self::GeGlu => 2 * intermediate_size,
        }
    }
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
    /// One area for Q, K, V and the attention context, then the
    /// feed-forward's intermediate activations, then the multiply outputs
    /// that feed each residual norm (`tmp`). Their lives do not overlap (the
    /// context and the intermediate activations are dead once quantized,
    /// and Q, K and V once attention is done), so sharing the area halves a
    /// pass's working set, which is what keeps a packed batch of several
    /// sequences as fast per token as one sequence alone.
    work: Vec<f32>,
    x2: Vec<f32>,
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
    /// Both halves of the gated feed-forward (empty without one or when fused).
    gated: Shared<f32>,
    qb: QBufs,
    scratch: Shared<f32>,
    scratch_len: usize,
    /// The bias matrix at the start of each member's scratch (relative
    /// attention only).
    bias_len: usize,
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
    let cost = |b: usize| {
        let len = pack.len(b);
        len * len
    };
    let total: usize = (0..batch).map(|b| cost(b) * heads).sum();
    let (lo, hi) = t.share(total);
    let mut items = Vec::new();
    let mut at = 0;
    for b in 0..batch {
        let c = cost(b);
        if c == 0 {
            continue;
        }
        for hd in 0..heads {
            if at >= lo && at < hi {
                items.push((b, hd));
            }
            at += c;
        }
    }
    items
}

unsafe fn quantize_step(t: &Member<'_>, b: &QBufs, pack: &Packing, src: &Shared<f32>, k: usize) {
    let m = pack.rows();
    let (r0, r1) = t.share(m);
    let values = &src.get()[..m * k];
    if m * k <= SMALL_TENSOR {
        quantize_rows_step(t, b, pack, src, k, |rows| {
            math::min_max(&values[rows.start * k..rows.end * k])
        });
        return;
    }
    for (r, range) in (r0..r1).zip(b.row_range.part(r0, r1)) {
        *range = math::min_max(&values[r * k..(r + 1) * k]);
    }
    t.sync();
    quantize_step_from_ranges(t, b, pack, src, k);
}

/// Quantizes `src` using `b.row_range` that the preceding step already filled
/// before its barrier, skipping both the `min_max` scan and its barrier.
unsafe fn quantize_step_from_ranges(
    t: &Member<'_>,
    b: &QBufs,
    pack: &Packing,
    src: &Shared<f32>,
    k: usize,
) {
    quantize_rows_step(t, b, pack, src, k, |rows| {
        b.row_range.get()[rows]
            .iter()
            .fold((0f32, 0f32), |(lo, hi), &(l, h)| (lo.min(l), hi.max(h)))
    });
}

/// Quantizes this member's rows of `src`, each with the range that `range_of`
/// gives for all rows of its sequence.
unsafe fn quantize_rows_step(
    t: &Member<'_>,
    b: &QBufs,
    pack: &Packing,
    src: &Shared<f32>,
    k: usize,
    range_of: impl Fn(std::ops::Range<usize>) -> (f32, f32),
) {
    let m = pack.rows();
    let (r0, r1) = t.share(m);
    let src = &src.get()[..m * k];
    let kp = pad_k(k);
    let mut r = r0;
    while r < r1 {
        let seq = pack.seq_of[r];
        let end = r1.min(pack.start[seq + 1]);
        let (lo, hi) = range_of(pack.start[seq]..pack.start[seq + 1]);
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

/// One gated feed-forward multiply, activation included, split into (output
/// panel, row block) items.
unsafe fn geglu_gemm_step(
    t: &Member<'_>,
    b: &QBufs,
    m: usize,
    k: usize,
    w: &PackedWeights,
    bias: Option<&[f32]>,
    out: *mut f32,
) {
    let kp = pad_k(k);
    let a = QuantizedRows {
        data: &b.qa.get()[..m * kp],
        row_sums: &b.row_sums.get()[..m],
        m,
        row_q: &b.row_q.get()[..m],
    };
    let blocks = m.div_ceil(ROW_BLOCK);
    let half_panels = (w.n / 2) / PANEL;
    let total = half_panels * blocks;
    let (i0, i1) = t.share(total);
    for i in i0..i1 {
        let (p, rb) = (i / blocks, i % blocks);
        let (m0, m1) = (rb * ROW_BLOCK, ((rb + 1) * ROW_BLOCK).min(m));
        qgemm_geglu_tile(&a, w, bias, out, p, m0, m1);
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
    math::add_rms_norm(a, b, gamma, eps, out);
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
    ffn: PassFfn,
    emb_norm: Option<(&[f32], &[f32])>,
    seq_lens: &[usize],
    attention: PassAttention<'_>,
    x: &mut [f32],
    bufs: &mut PassBuffers,
) {
    let pack = Packing::new(seq_lens);
    let m = pack.rows();
    assert!(hidden_size > 0, "hidden_size must be >= 1");
    assert_eq!(x.len(), m * hidden_size, "x shape mismatch");
    if let Some((eg, eb)) = emb_norm {
        assert_eq!(eg.len(), hidden_size, "emb_norm gamma len mismatch");
        if matches!(norm, PassNorm::LayerNorm { .. }) {
            assert_eq!(eb.len(), hidden_size, "emb_norm beta len mismatch");
        }
    }
    if m == 0 {
        return;
    }
    if layers.is_empty() {
        if let Some((eg, eb)) = emb_norm {
            match norm {
                PassNorm::LayerNorm { eps } => math::layer_norm(x, eg, eb, eps),
                PassNorm::RmsNorm { eps } => {
                    for row in x.chunks_exact_mut(hidden_size) {
                        let sq: f32 = row.iter().map(|&v| v * v).sum();
                        let inv = 1.0 / (sq / hidden_size as f32 + eps).sqrt();
                        for (v, &g) in row.iter_mut().zip(eg) {
                            *v = *v * inv * g;
                        }
                    }
                }
            }
        }
        return;
    }
    assert!(heads > 0, "num_heads must be >= 1");
    assert!(intermediate_size > 0, "intermediate_size must be >= 1");
    if let PassAttention::Alibi(slopes) = attention {
        assert_eq!(slopes.len(), heads, "one ALiBi slope per head");
    }
    if let PassAttention::Bias(bias) = attention {
        assert_eq!(
            seq_lens.len(),
            1,
            "attn_bias is only supported for single-sequence passes"
        );
        let need = heads
            .checked_mul(seq_lens[0])
            .and_then(|v| v.checked_mul(seq_lens[0]))
            .expect("attn_bias size overflow");
        assert!(
            bias.len() >= need,
            "attn_bias len {} < required {need}",
            bias.len()
        );
    }

    let up_width = ffn.up_width(intermediate_size);
    for (li, l) in layers.iter().enumerate() {
        let attn_dim = l.query_w.n;
        assert!(
            attn_dim > 0 && attn_dim.is_multiple_of(heads),
            "layer {li}: attn_dim {attn_dim} must be > 0 and divisible by heads {heads}"
        );
        assert_eq!(l.query_w.k, hidden_size, "layer {li}: query_w.k mismatch");
        assert_eq!(l.key_w.k, hidden_size, "layer {li}: key_w.k mismatch");
        assert_eq!(l.key_w.n, attn_dim, "layer {li}: key_w.n mismatch");
        assert_eq!(l.value_w.k, hidden_size, "layer {li}: value_w.k mismatch");
        assert_eq!(l.value_w.n, attn_dim, "layer {li}: value_w.n mismatch");
        assert_eq!(
            l.attn_out_w.k, attn_dim,
            "layer {li}: attn_out_w.k mismatch"
        );
        assert_eq!(
            l.attn_out_w.n, hidden_size,
            "layer {li}: attn_out_w.n mismatch"
        );
        assert_eq!(l.ffn_up_w.k, hidden_size, "layer {li}: ffn_up_w.k mismatch");
        assert_eq!(l.ffn_up_w.n, up_width, "layer {li}: ffn_up_w.n mismatch");
        assert_eq!(
            l.ffn_down_w.k, intermediate_size,
            "layer {li}: ffn_down_w.k mismatch"
        );
        assert_eq!(
            l.ffn_down_w.n, hidden_size,
            "layer {li}: ffn_down_w.n mismatch"
        );
        for (name, b, expected) in [
            ("query_b", l.query_b, attn_dim),
            ("key_b", l.key_b, attn_dim),
            ("value_b", l.value_b, attn_dim),
            ("attn_out_b", l.attn_out_b, hidden_size),
            ("ffn_up_b", l.ffn_up_b, up_width),
            ("ffn_down_b", l.ffn_down_b, hidden_size),
        ] {
            if let Some(bv) = b {
                assert_eq!(bv.len(), expected, "layer {li}: {name} len mismatch");
            }
        }
        assert_eq!(
            l.attn_norm_gamma.len(),
            hidden_size,
            "layer {li}: attn_norm_gamma len mismatch"
        );
        assert_eq!(
            l.ffn_norm_gamma.len(),
            hidden_size,
            "layer {li}: ffn_norm_gamma len mismatch"
        );
        if matches!(norm, PassNorm::LayerNorm { .. }) {
            assert_eq!(
                l.attn_norm_beta.len(),
                hidden_size,
                "layer {li}: attn_norm_beta len mismatch"
            );
            assert_eq!(
                l.ffn_norm_beta.len(),
                hidden_size,
                "layer {li}: ffn_norm_beta len mismatch"
            );
        }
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

    let fused_geglu = ffn == PassFfn::GeGlu && intermediate_size.is_multiple_of(PANEL);
    let mg = match ffn {
        PassFfn::Fused(_) => 0,
        PassFfn::GeGlu if fused_geglu => 0,
        PassFfn::GeGlu => m * up_width,
    };

    if let PassAttention::Relative(rel) = attention {
        rel.check(layers, max_seq);
    }

    // Q, K, V, ctx at offsets 0, ma, 2ma, 3ma; `inter` and `tmp` at 0,
    // `gated` behind `inter` (empty when GeGLU is fused into the GEMM).
    let work_len = (4 * ma).max(mi + mg).max(mh);
    bufs.work.resize(work_len, 0.0);
    bufs.x2.resize(mh, 0.0);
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

    let bias_len = match attention {
        PassAttention::Relative(_) => max_seq * max_seq,
        _ => 0,
    };
    let scratch_len = match attention {
        PassAttention::Relative(rel) => {
            bias_len
                + attn::general_scratch_len(max_head_dim, max_seq).max(rel.scratch_len(max_seq))
        }
        PassAttention::Bias(_) | PassAttention::Alibi(_) => {
            attn::general_scratch_len(max_head_dim, max_seq)
        }
        PassAttention::Plain => attn::scratch_len(AttnShape {
            batch: 1,
            seq: max_seq,
            heads,
            head_dim: max_head_dim,
        }),
    };
    bufs.attn_scratch.resize(scratch_len * threads, 0.0);

    let w = bufs.work.as_mut_ptr();
    // SAFETY: every view lies inside `work` (`work_len` covers `4 * ma`,
    // `mi + mg` and `mh`), which outlives the pass. Views that alias are never
    // live at once: a step writes one view only after the barrier that ends
    // the last read of the views it overlaps (see `PassBuffers::work`).
    let (q, k, v, ctx, inter, tmp, gated) = unsafe {
        (
            Shared::from_raw(w, ma),
            Shared::from_raw(w.add(ma), ma),
            Shared::from_raw(w.add(2 * ma), ma),
            Shared::from_raw(w.add(3 * ma), ma),
            Shared::from_raw(w, mi),
            Shared::from_raw(w, mh),
            Shared::from_raw(w.add(mi), mg),
        )
    };
    let shared = Bufs {
        x: Shared::new(x),
        q,
        k,
        v,
        ctx,
        tmp,
        x2: Shared::new(&mut bufs.x2[..mh]),
        inter,
        gated,
        qb: QBufs {
            qa: Shared::new(&mut bufs.qa[..m * max_kp]),
            row_sums: Shared::new(&mut bufs.row_sums[..m]),
            row_q: Shared::new(&mut bufs.row_q[..m]),
            row_range: Shared::new(&mut bufs.row_range[..m]),
        },
        scratch: Shared::new(&mut bufs.attn_scratch[..scratch_len * threads]),
        scratch_len,
        bias_len,
    };

    let last = layers.len() - 1;
    team.run(|t| {
        let _tile_guard = TileGuard;
        let (r0, r1) = t.share(m);
        let attn_items = attention_items(t, &pack, heads);

        // SAFETY: Every team member writes disjoint row/panel/head slices in
        // each step and synchronizes at `t.sync()` before any subsequent read.
        unsafe {
            let mut have_x_ranges = false;
            if let Some((eg, eb)) = emb_norm {
                match norm {
                    PassNorm::LayerNorm { eps } => {
                        math::layer_norm_ranges(
                            shared.x.part(r0 * hidden_size, r1 * hidden_size),
                            eg,
                            eb,
                            eps,
                            shared.qb.row_range.part(r0, r1),
                        );
                        have_x_ranges = true;
                    }
                    PassNorm::RmsNorm { eps } => {
                        let dst = shared.x.part(r0 * hidden_size, r1 * hidden_size);
                        for (row, range) in dst
                            .chunks_exact_mut(hidden_size)
                            .zip(shared.qb.row_range.part(r0, r1))
                        {
                            let sq: f32 = row.iter().map(|&v| v * v).sum();
                            let inv = 1.0 / (sq / hidden_size as f32 + eps).sqrt();
                            let (mut lo, mut hi) = (0f32, 0f32);
                            for (v, &g) in row.iter_mut().zip(eg) {
                                let val = *v * inv * g;
                                *v = val;
                                lo = lo.min(val);
                                hi = hi.max(val);
                            }
                            *range = (lo, hi);
                        }
                        have_x_ranges = true;
                    }
                }
                t.sync();
            }

            if have_x_ranges {
                quantize_step_from_ranges(t, &shared.qb, &pack, &shared.x, hidden_size);
            } else {
                quantize_step(t, &shared.qb, &pack, &shared.x, hidden_size);
            }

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

                let rel_scale = (head_dim as f32 * 3.0).sqrt();

                // 2. Self-attention over cost-balanced (sequence, head) items.
                let scratch = shared
                    .scratch
                    .part(t.id * shared.scratch_len, (t.id + 1) * shared.scratch_len);
                let (rel_bias, scratch) = scratch.split_at_mut(shared.bias_len);
                let (q_all, k_all, v_all) = (shared.q.get(), shared.k.get(), shared.v.get());
                let (div, k_div) = match attention {
                    PassAttention::Relative(_) => (1.0, rel_scale),
                    _ => ((head_dim as f32).sqrt(), 1.0),
                };
                for &(seq_idx, hd) in &attn_items {
                    let (s0, len) = (pack.start[seq_idx], pack.len(seq_idx));
                    let rows = s0 * attn_dim..(s0 + len) * attn_dim;
                    let (qs, ks, vs) = (&q_all[rows.clone()], &k_all[rows.clone()], &v_all[rows]);
                    let (bias, alibi) = match attention {
                        PassAttention::Plain => (None, None),
                        PassAttention::Bias(all) => {
                            (Some(&all[hd * len * len..(hd + 1) * len * len]), None)
                        }
                        PassAttention::Alibi(slopes) => (None, Some(slopes[hd])),
                        PassAttention::Relative(rel) => {
                            let bias = &mut rel_bias[..len * len];
                            let stride = rel.rows + REL_PAD;
                            let head = hd * head_dim * stride..(hd + 1) * head_dim * stride;
                            let (pos_k, pos_q) = rel.layers[li];
                            attn::rel_bias(
                                &RelBias {
                                    q: qs,
                                    k: ks,
                                    stride: attn_dim,
                                    off: hd * head_dim,
                                    d: head_dim,
                                    n: len,
                                    pos_k_t: &pos_k[head.clone()],
                                    pos_q_t: &pos_q[head],
                                    rows: stride,
                                    index: rel.index(len),
                                    scale: rel_scale,
                                },
                                scratch,
                                bias,
                            );
                            (Some(&*bias), None)
                        }
                    };
                    if bias.is_some() || alibi.is_some() {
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
                            div,
                            bias,
                            alibi,
                            causal: None,
                            out_stride: attn_dim,
                        };
                        attn::head_general_kdiv(
                            &head,
                            k_div,
                            scratch,
                            shared.ctx.ptr().add(s0 * attn_dim),
                        );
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
                    let ranges = shared.qb.row_range.part(r0, r1);
                    match norm {
                        PassNorm::LayerNorm { eps } => {
                            math::add_layer_norm_ranges(
                                tmp_s,
                                x_s,
                                l.attn_norm_gamma,
                                l.attn_norm_beta,
                                eps,
                                x2_s,
                                ranges,
                            );
                        }
                        PassNorm::RmsNorm { eps } => {
                            math::add_rms_norm_ranges(
                                tmp_s,
                                x_s,
                                l.attn_norm_gamma,
                                eps,
                                x2_s,
                                ranges,
                            );
                        }
                    }
                    t.sync();
                }

                // 4. FFN up + activation + FFN down + residual + norm.
                quantize_step_from_ranges(t, &shared.qb, &pack, &shared.x2, hidden_size);
                if fused_geglu {
                    geglu_gemm_step(
                        t,
                        &shared.qb,
                        m,
                        hidden_size,
                        l.ffn_up_w,
                        l.ffn_up_b,
                        shared.inter.ptr(),
                    );
                } else {
                    let (up_out, epi) = match ffn {
                        PassFfn::Fused(epi) => (shared.inter.ptr(), epi),
                        PassFfn::GeGlu => (shared.gated.ptr(), Epilogue::Plain),
                    };
                    gemm_step(
                        t,
                        &shared.qb,
                        m,
                        hidden_size,
                        &[Job {
                            w: l.ffn_up_w,
                            bias: l.ffn_up_b,
                            out: up_out,
                            epi,
                        }],
                    );
                    if ffn == PassFfn::GeGlu {
                        math::geglu(
                            &shared.gated.get()[r0 * up_width..r1 * up_width],
                            intermediate_size,
                            shared
                                .inter
                                .part(r0 * intermediate_size, r1 * intermediate_size),
                        );
                        t.sync();
                    }
                }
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
                    if li != last {
                        let ranges = shared.qb.row_range.part(r0, r1);
                        match norm {
                            PassNorm::LayerNorm { eps } => {
                                math::add_layer_norm_ranges(
                                    tmp_s,
                                    x2_s,
                                    l.ffn_norm_gamma,
                                    l.ffn_norm_beta,
                                    eps,
                                    x_dst,
                                    ranges,
                                );
                            }
                            PassNorm::RmsNorm { eps } => {
                                math::add_rms_norm_ranges(
                                    tmp_s,
                                    x2_s,
                                    l.ffn_norm_gamma,
                                    eps,
                                    x_dst,
                                    ranges,
                                );
                            }
                        }
                        t.sync();
                        quantize_step_from_ranges(t, &shared.qb, &pack, &shared.x, hidden_size);
                    } else {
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
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::qgemm::Isa;

    fn mk_weight(k: usize, n: usize, seed: usize) -> PackedWeights {
        let raw: Vec<u8> = (0..n * k)
            .map(|i| (((i * 31 + seed * 17) % 200) + 28) as u8)
            .collect();
        PackedWeights::pack_nt(
            &raw,
            k,
            n,
            QParams {
                scale: 0.01,
                zero_point: 128,
            },
            Isa::detect(),
        )
    }

    #[test]
    fn encoder_pass_handles_empty_seqs_trimmed_attn_rmsnorm_and_threads() {
        let h = 48;
        let attn_dim = 40; // head-trimmed: 5 heads * 8 != 48
        let heads = 5;
        let inter = 64;
        let q = mk_weight(h, attn_dim, 1);
        let k = mk_weight(h, attn_dim, 2);
        let v = mk_weight(h, attn_dim, 3);
        let ao = mk_weight(attn_dim, h, 4);
        let up = mk_weight(h, inter, 5);
        let dn = mk_weight(inter, h, 6);
        let gamma = vec![1.0f32; h];
        let beta = vec![0.0f32; h];
        let layer = U8LayerRef {
            query_w: &q,
            query_b: None,
            key_w: &k,
            key_b: None,
            value_w: &v,
            value_b: None,
            attn_out_w: &ao,
            attn_out_b: None,
            attn_norm_gamma: &gamma,
            attn_norm_beta: &beta,
            ffn_up_w: &up,
            ffn_up_b: None,
            ffn_down_w: &dn,
            ffn_down_b: None,
            ffn_norm_gamma: &gamma,
            ffn_norm_beta: &beta,
        };

        // Mixed empty and non-empty sequences in one packed batch.
        let seq_lens = [0usize, 5, 0, 7];
        let total: usize = seq_lens.iter().sum();
        let x0: Vec<f32> = (0..total * h)
            .map(|i| ((i % 37) as f32 - 18.0) / 10.0)
            .collect();

        let mut x1 = x0.clone();
        let mut x2 = x0.clone();
        let mut b1 = PassBuffers::default();
        let mut b2 = PassBuffers::default();
        let t1 = Team::new(1);
        let t2 = Team::new(2);

        run_u8_encoder_pass(
            &t1,
            &[layer],
            h,
            heads,
            inter,
            PassNorm::RmsNorm { eps: 1e-6 },
            PassFfn::Fused(Epilogue::Relu),
            Some((&gamma, &[])),
            &seq_lens,
            PassAttention::Plain,
            &mut x1,
            &mut b1,
        );
        // Recreate layer ref (all fields are Copy references).
        let layer2 = U8LayerRef {
            query_w: &q,
            query_b: None,
            key_w: &k,
            key_b: None,
            value_w: &v,
            value_b: None,
            attn_out_w: &ao,
            attn_out_b: None,
            attn_norm_gamma: &gamma,
            attn_norm_beta: &beta,
            ffn_up_w: &up,
            ffn_up_b: None,
            ffn_down_w: &dn,
            ffn_down_b: None,
            ffn_norm_gamma: &gamma,
            ffn_norm_beta: &beta,
        };
        run_u8_encoder_pass(
            &t2,
            &[layer2],
            h,
            heads,
            inter,
            PassNorm::RmsNorm { eps: 1e-6 },
            PassFfn::Fused(Epilogue::Relu),
            Some((&gamma, &[])),
            &seq_lens,
            PassAttention::Plain,
            &mut x2,
            &mut b2,
        );
        assert_eq!(x1, x2, "1T and 2T outputs must be bit-identical");
        assert!(x1.iter().all(|v| v.is_finite()));
    }

    /// ALiBi and the gated feed-forward: the same rows alone, in a batch and
    /// on any number of threads, and the ALiBi slopes give what the matrix
    /// they stand for gives.
    #[test]
    fn alibi_and_geglu_do_not_depend_on_batch_or_threads() {
        // 40: gated in a step of its own. 64: fused into the multiply.
        for inter in [40, 64] {
            alibi_and_geglu(inter);
        }
    }

    fn alibi_and_geglu(inter: usize) {
        let (h, heads) = (48, 4);
        let (q, k, v) = (mk_weight(h, h, 1), mk_weight(h, h, 2), mk_weight(h, h, 3));
        let (ao, up, dn) = (
            mk_weight(h, h, 4),
            mk_weight(h, 2 * inter, 5),
            mk_weight(inter, h, 6),
        );
        let (gamma, beta) = (vec![1.0f32; h], vec![0.1f32; h]);
        let slopes = [-0.5f32, -0.25, -0.125, -0.0625];
        let run = |threads: usize, lens: &[usize], x0: &[f32], attention: PassAttention<'_>| {
            let layer = || U8LayerRef {
                query_w: &q,
                query_b: None,
                key_w: &k,
                key_b: None,
                value_w: &v,
                value_b: None,
                attn_out_w: &ao,
                attn_out_b: None,
                attn_norm_gamma: &gamma,
                attn_norm_beta: &beta,
                ffn_up_w: &up,
                ffn_up_b: None,
                ffn_down_w: &dn,
                ffn_down_b: None,
                ffn_norm_gamma: &gamma,
                ffn_norm_beta: &beta,
            };
            let mut x = x0.to_vec();
            run_u8_encoder_pass(
                &Team::new(threads),
                &[layer(), layer()],
                h,
                heads,
                inter,
                PassNorm::LayerNorm { eps: 1e-12 },
                PassFfn::GeGlu,
                Some((&gamma, &beta)),
                lens,
                attention,
                &mut x,
                &mut PassBuffers::default(),
            );
            x
        };
        let lens = [5usize, 33, 1];
        let total: usize = lens.iter().sum();
        let x0: Vec<f32> = (0..total * h)
            .map(|i| ((i * 7 % 41) as f32 - 20.0) / 9.0)
            .collect();
        let alibi = PassAttention::Alibi(&slopes);
        let batch = run(1, &lens, &x0, alibi);
        assert!(batch.iter().all(|v| v.is_finite()));
        assert_eq!(batch, run(3, &lens, &x0, alibi), "threads");

        let mut at = 0;
        for len in lens {
            let rows = at * h..(at + len) * h;
            let alone = run(2, &[len], &x0[rows.clone()], alibi);
            assert_eq!(batch[rows.clone()], alone, "alone, {len} rows");
            let matrix: Vec<f32> = slopes
                .iter()
                .flat_map(|s| (0..len * len).map(move |c| s * (c / len).abs_diff(c % len) as f32))
                .collect();
            let biased = run(2, &[len], &x0[rows.clone()], PassAttention::Bias(&matrix));
            assert_eq!(alone, biased, "matrix, {len} rows");
            let plain = run(2, &[len], &x0[rows], PassAttention::Plain);
            assert_eq!(alone == plain, len == 1, "the slopes must matter");
            at += len;
        }
    }

    /// Relative attention: the same rows alone, in a batch and on any number
    /// of threads, and the distance between two tokens matters.
    #[test]
    fn relative_attention_does_not_depend_on_batch_or_threads() {
        let (h, heads, inter, rows, max_len) = (48, 4, 40, 8, 40);
        let (q, k, v) = (mk_weight(h, h, 1), mk_weight(h, h, 2), mk_weight(h, h, 3));
        let (ao, up, dn) = (
            mk_weight(h, h, 4),
            mk_weight(h, inter, 5),
            mk_weight(inter, h, 6),
        );
        let (gamma, beta) = (vec![1.0f32; h], vec![0.1f32; h]);
        let stride = rows + REL_PAD;
        let table = |seed: usize| -> Vec<f32> {
            (0..h * stride)
                .map(|i| match i % stride {
                    r if r < rows => (((i * 13 + seed) % 29) as f32 - 14.0) / 20.0,
                    _ => 0.0,
                })
                .collect()
        };
        let tables = [table(1), table(2), table(3), table(4)];
        let index: Vec<u16> = (0..2 * max_len - 1)
            .map(|i| (i as i64 - max_len as i64 + 1 + 4).clamp(0, rows as i64 - 1) as u16)
            .collect();
        let layers = [
            (&tables[0][..], &tables[1][..]),
            (&tables[2][..], &tables[3][..]),
        ];
        let rel = RelativeAttention {
            layers: &layers,
            rows,
            index: &index,
        };
        let run = |threads: usize, lens: &[usize], x0: &[f32], attention: PassAttention<'_>| {
            let layer = || U8LayerRef {
                query_w: &q,
                query_b: None,
                key_w: &k,
                key_b: None,
                value_w: &v,
                value_b: None,
                attn_out_w: &ao,
                attn_out_b: None,
                attn_norm_gamma: &gamma,
                attn_norm_beta: &beta,
                ffn_up_w: &up,
                ffn_up_b: None,
                ffn_down_w: &dn,
                ffn_down_b: None,
                ffn_norm_gamma: &gamma,
                ffn_norm_beta: &beta,
            };
            let mut x = x0.to_vec();
            run_u8_encoder_pass(
                &Team::new(threads),
                &[layer(), layer()],
                h,
                heads,
                inter,
                PassNorm::LayerNorm { eps: 1e-7 },
                PassFfn::Fused(Epilogue::Gelu),
                Some((&gamma, &beta)),
                lens,
                attention,
                &mut x,
                &mut PassBuffers::default(),
            );
            x
        };
        let lens = [5usize, max_len, 0, 1];
        let total: usize = lens.iter().sum();
        let x0: Vec<f32> = (0..total * h)
            .map(|i| ((i * 7 % 41) as f32 - 20.0) / 9.0)
            .collect();
        let relative = PassAttention::Relative(&rel);
        let batch = run(1, &lens, &x0, relative);
        assert!(batch.iter().all(|v| v.is_finite()));
        assert_eq!(batch, run(3, &lens, &x0, relative), "threads");
        let mut at = 0;
        for len in lens {
            let rows = at * h..(at + len) * h;
            let alone = run(2, &[len], &x0[rows.clone()], relative);
            assert_eq!(batch[rows], alone, "alone, {len} rows");
            at += len;
        }
        let flat = vec![4u16; index.len()];
        let no_distance = RelativeAttention {
            index: &flat,
            ..rel
        };
        assert_ne!(
            batch,
            run(1, &lens, &x0, PassAttention::Relative(&no_distance))
        );
    }
}
