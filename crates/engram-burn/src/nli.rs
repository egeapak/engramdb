//! The NLI cross-encoder (`nli-deberta-v3-xsmall`, uint8): DeBERTa-v3 with
//! disentangled attention, scoring a (premise, hypothesis) pair with one
//! logit per label.
//!
//! Read from the same ONNX file ONNX Runtime ran, and computed with the
//! graph's order of operations:
//!
//! - Embeddings: word only (no position, no token type), then LayerNorm.
//! - Attention scores: `q · (k / s) + (c2p / s + p2c / s)` with
//!   `s = √(3 · head size)`, where for the relative position bucket `r` of
//!   query `i` and key `j`, `c2p = q_i · pos_k[r]` and `p2c = k_j · pos_q[r]`.
//!   `pos_k` and `pos_q` are the key and query projections (fp32 weights in
//!   the graph) of the layer-normed relative embeddings. They do not depend
//!   on the input, so they are computed once at load; the graph recomputes
//!   them on every call.
//! - Feed-forward: GELU, as BERT. Head: the first token's row → dense +
//!   GELU (pooler) → one logit per label.
//!
//! As in [`crate::bert`], a batch is packed (no padding rows) and every pair
//! gets its own quantization ranges.

use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;
use tokenizers::Tokenizer;

use crate::kernels::attention::{
    general_scratch_len, head_general, rel_bias, rel_bias_scratch_len, Head, RelBias,
};
use crate::kernels::math;
use crate::kernels::qgemm::{pad_k, release_tiles, Epilogue, Isa};
use crate::kernels::quant::QParams;
use crate::layers::{LayerNorm, Linear, Table};
use crate::onnx::OnnxGraph;
use crate::steps::{attention_items, gemm, job, quantize, Packing, QBufs};
use crate::team::{Member, Shared, Team};

/// The fields of the model's `config.json` the forward pass needs.
#[derive(Debug, Clone, Deserialize)]
pub struct NliConfig {
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    #[serde(default = "default_eps")]
    pub layer_norm_eps: f64,
    pub position_buckets: i64,
    pub max_position_embeddings: i64,
    #[serde(default = "default_max_relative")]
    pub max_relative_positions: i64,
}

fn default_eps() -> f64 {
    1e-7
}

fn default_max_relative() -> i64 {
    -1
}

/// Most tokens in one pair (the model's training length).
pub const MAX_PAIR_TOKENS: usize = 512;

/// Most tokens classified in one forward pass, to bound the working memory.
pub const MAX_TOKENS_PER_RUN: usize = 2048;

struct Layer {
    query: Linear,
    key: Linear,
    value: Linear,
    attn_out: Linear,
    attn_norm: LayerNorm,
    inter: Linear,
    out: Linear,
    out_norm: LayerNorm,
    /// The key and query projections of the normed relative embeddings,
    /// per head and transposed: `[heads][head size][2 · span + POS_PAD]`.
    pos_k_t: Vec<f32>,
    pos_q_t: Vec<f32>,
}

/// A loaded NLI cross-encoder.
pub struct NliModel {
    config: NliConfig,
    word: Table,
    emb_norm: LayerNorm,
    layers: Vec<Layer>,
    pooler: Linear,
    classifier: Linear,
    /// Rows of the relative embeddings (`2 · position_buckets`).
    rel_rows: usize,
    /// The longest input (`max_position`).
    max_len: usize,
    /// The relative embedding row of each `i − j` from `−(max_len − 1)` to
    /// `max_len − 1`, at `i − j + max_len − 1`: the log bucket, shifted by
    /// the span and clipped to the table.
    rel_index: Vec<u16>,
    tokenizer: Tokenizer,
    team: Team,
}

/// The files of one NLI model directory.
pub struct NliFiles<'a> {
    pub onnx: &'a Path,
    pub config: &'a Path,
    pub tokenizer: &'a Path,
}

impl NliModel {
    pub fn load(files: &NliFiles<'_>) -> Result<Self> {
        let config: NliConfig = serde_json::from_str(
            &std::fs::read_to_string(files.config)
                .with_context(|| format!("read {}", files.config.display()))?,
        )
        .context("parse config.json")?;
        let mut tokenizer =
            Tokenizer::from_file(files.tokenizer).map_err(|e| anyhow!("load tokenizer: {e}"))?;
        // The repository's tokenizer.json has no truncation; cap pairs at
        // the training length, the longer side first (as the ONNX Runtime
        // provider did).
        tokenizer
            .with_truncation(Some(tokenizers::TruncationParams {
                max_length: MAX_PAIR_TOKENS,
                strategy: tokenizers::TruncationStrategy::LongestFirst,
                ..Default::default()
            }))
            .map_err(|e| anyhow!("tokenizer truncation: {e}"))?;
        let g = OnnxGraph::from_file(files.onnx)?;
        Self::from_graph(&g, config, tokenizer, Isa::detect())
    }

    fn from_graph(
        g: &OnnxGraph,
        config: NliConfig,
        tokenizer: Tokenizer,
        isa: Isa,
    ) -> Result<Self> {
        let (h, heads, ff) = (
            config.hidden_size,
            config.num_attention_heads,
            config.intermediate_size,
        );
        if heads == 0 || !h.is_multiple_of(heads) {
            bail!("hidden size {h} not divisible by {heads} heads");
        }
        if config.position_buckets <= 0 {
            bail!("only log-bucketed relative positions are supported");
        }
        let span = config.position_buckets;
        let max_position = if config.max_relative_positions < 1 {
            config.max_position_embeddings
        } else {
            config.max_relative_positions
        };
        let max_len = usize::try_from(max_position)
            .ok()
            .filter(|&n| n > 0)
            .context("max_position_embeddings must be positive")?;
        let rel_index: Vec<u16> = (-(max_position - 1)..max_position)
            .map(|rel| (log_bucket(rel, span, max_position) + span).clamp(0, 2 * span - 1) as u16)
            .collect();
        let eps = config.layer_norm_eps as f32;
        let word = Table::load(g, "deberta.embeddings.word_embeddings.weight")?;
        let emb_norm = LayerNorm::load(g, "deberta.embeddings.LayerNorm")?;

        // The relative embeddings, layer-normed once (rows `0..2 · span`).
        let rel = g.get("deberta.encoder.rel_embeddings.weight")?;
        let rel_rows = 2 * span as usize;
        if rel.dims.len() != 2 || rel.dims[1] != h || rel.dims[0] < rel_rows {
            bail!("relative embeddings {:?} for span {span}", rel.dims);
        }
        let mut rel = rel.to_f32()?;
        rel.truncate(rel_rows * h);
        let rel_norm = LayerNorm::load(g, "deberta.encoder.LayerNorm")?;
        math::layer_norm(&mut rel, &rel_norm.g, &rel_norm.b, eps);

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let p = format!("/deberta/encoder/layer.{i}/");
            let n = format!("deberta.encoder.layer.{i}.");
            let lin = |path: &str, bias: &str| {
                Linear::load_opt(g, &format!("{p}{path}/"), Some(&format!("{n}{bias}")), isa)
            };
            let pos = |proj: &str| -> Result<Vec<f32>> {
                let w = fp32_weight(g, &format!("{p}attention/self/{proj}_1/"))?;
                let b = g.get(&format!("{n}attention.self.{proj}.bias"))?.to_f32()?;
                if w.len() != h * h || b.len() != h {
                    bail!("layer {i} {proj}: fp32 weight of the wrong size");
                }
                Ok(per_head_transposed(&project(&rel, &w, &b, h), h))
            };
            layers.push(Layer {
                query: lin(
                    "attention/self/query_proj",
                    "attention.self.query_proj.bias",
                )?,
                key: lin("attention/self/key_proj", "attention.self.key_proj.bias")?,
                value: lin(
                    "attention/self/value_proj",
                    "attention.self.value_proj.bias",
                )?,
                attn_out: lin("attention/output/dense", "attention.output.dense.bias")?,
                attn_norm: LayerNorm::load(g, &format!("{n}attention.output.LayerNorm"))?,
                inter: lin("intermediate/dense", "intermediate.dense.bias")?,
                out: lin("output/dense", "output.dense.bias")?,
                out_norm: LayerNorm::load(g, &format!("{n}output.LayerNorm"))?,
                pos_k_t: pos("key_proj")?,
                pos_q_t: pos("query_proj")?,
            });
        }
        let pooler = Linear::load_opt(g, "/pooler/dense/", Some("pooler.dense.bias"), isa)?;
        let classifier = Linear::load_opt(g, "/classifier/", Some("classifier.bias"), isa)?;

        for (i, l) in layers.iter().enumerate() {
            for (lin, want, what) in [
                (&l.query, (h, h), "query"),
                (&l.key, (h, h), "key"),
                (&l.value, (h, h), "value"),
                (&l.attn_out, (h, h), "attention output"),
                (&l.inter, (h, ff), "intermediate"),
                (&l.out, (ff, h), "output"),
            ] {
                if !lin.is_quant() || lin.shape() != want {
                    bail!(
                        "layer {i} {what}: weight {:?}, expected uint8 {want:?}",
                        lin.shape()
                    );
                }
            }
            for n in [&l.attn_norm, &l.out_norm] {
                if n.g.len() != h || n.b.len() != h {
                    bail!("layer {i}: LayerNorm of the wrong width");
                }
            }
        }
        if emb_norm.g.len() != h || emb_norm.b.len() != h {
            bail!("embedding LayerNorm of the wrong width");
        }
        if word.dim() != h || word.rows() == 0 {
            bail!(
                "embedding table of width {} for hidden size {h}",
                word.dim()
            );
        }
        if !pooler.is_quant() || pooler.shape() != (h, h) {
            bail!("pooler weight {:?}", pooler.shape());
        }
        if !classifier.is_quant() || classifier.shape().0 != h || classifier.shape().1 == 0 {
            bail!("classifier weight {:?}", classifier.shape());
        }
        Ok(Self {
            config,
            word,
            emb_norm,
            layers,
            pooler,
            classifier,
            rel_rows,
            max_len,
            rel_index,
            tokenizer,
            team: Team::new(Team::default_threads()),
        })
    }

    /// Sets the number of threads one call uses.
    pub fn set_threads(&mut self, threads: usize) {
        self.team = Team::new(threads);
    }

    /// Logits per label.
    pub fn labels(&self) -> usize {
        self.classifier.shape().1
    }

    /// The token ids of each (premise, hypothesis) pair.
    pub fn tokenize(&self, pairs: &[(&str, &str)]) -> Result<Vec<Vec<u32>>> {
        pairs
            .iter()
            .map(|&(p, h)| {
                self.tokenizer
                    .encode((p, h), true)
                    .map(|e| e.get_ids().to_vec())
                    .map_err(|e| anyhow!("tokenize: {e}"))
            })
            .collect()
    }

    /// The logits of each pair, in the order of `pairs`
    /// ([`labels`](Self::labels) values each, the model's label order).
    pub fn classify(&self, pairs: &[(&str, &str)]) -> Result<Vec<Vec<f32>>> {
        let enc = self.tokenize(pairs)?;
        let mut out = Vec::with_capacity(enc.len());
        let mut i = 0;
        while i < enc.len() {
            let mut j = i + 1;
            let mut tokens = enc[i].len();
            while j < enc.len() && tokens + enc[j].len() <= MAX_TOKENS_PER_RUN {
                tokens += enc[j].len();
                j += 1;
            }
            let ids: Vec<&[u32]> = enc[i..j].iter().map(Vec::as_slice).collect();
            out.extend(self.forward(&ids)?);
            i = j;
        }
        Ok(out)
    }

    /// Classifies already tokenized pairs (each `[CLS] p [SEP] h [SEP]`).
    pub fn forward(&self, pairs: &[&[u32]]) -> Result<Vec<Vec<f32>>> {
        let h = self.config.hidden_size;
        let lens: Vec<usize> = pairs.iter().map(|p| p.len()).collect();
        if lens.contains(&0) {
            bail!("empty input");
        }
        if let Some(&n) = lens.iter().find(|&&n| n > self.max_len) {
            bail!("{n} tokens, more than the model's {}", self.max_len);
        }
        let pack = Packing::new(&lens);
        let m = pack.rows();
        let mut x = vec![0f32; m * h];
        for (r, &id) in pairs.iter().flat_map(|p| p.iter()).enumerate() {
            let id = id as usize;
            if id >= self.word.rows() {
                bail!("token id {id} out of range");
            }
            self.word.write_row(id, &mut x[r * h..(r + 1) * h]);
        }
        let classes = self.labels();
        let mut logits = vec![0f32; pairs.len() * classes];
        self.run(&mut x, &pack, &mut logits);
        Ok(logits.chunks_exact(classes).map(<[f32]>::to_vec).collect())
    }

    /// The relative row index of a sequence of `n` tokens (`2n − 1`
    /// entries, `i − j + n − 1`).
    fn index(&self, n: usize) -> &[u16] {
        &self.rel_index[self.max_len - n..self.max_len + n - 1]
    }

    /// The relative embedding rows a sequence of `n` tokens uses.
    fn rel_width(&self, n: usize) -> usize {
        let idx = self.index(n);
        usize::from(idx[2 * n - 2]) - usize::from(idx[0]) + 1
    }

    fn run(&self, x: &mut [f32], pack: &Packing, logits: &mut [f32]) {
        let h = self.config.hidden_size;
        let ff = self.config.intermediate_size;
        let heads = self.config.num_attention_heads;
        let m = pack.rows();
        let batch = pack.start.len() - 1;
        let longest = (0..batch).map(|b| pack.len(b)).max().unwrap_or(0);
        let threads = self.team.threads();
        let scratch_len = general_scratch_len(h / heads, longest).max(rel_bias_scratch_len(
            longest,
            self.rel_width(longest.max(1)),
        )) + longest * longest;

        let mut x2 = vec![0f32; m * h];
        let mut q = vec![0f32; m * h];
        let mut k = vec![0f32; m * h];
        let mut ks = vec![0f32; m * h];
        let mut v = vec![0f32; m * h];
        let mut ctx = vec![0f32; m * h];
        let mut inter = vec![0f32; m * ff];
        let kp_max = pad_k(ff.max(h));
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
        let mut cls = vec![0f32; batch * h];
        let mut pooled = vec![0f32; batch * h];
        let cls_pack = Packing::new(&vec![1; batch]);
        let b = Bufs {
            x: Shared::new(x),
            x2: Shared::new(&mut x2),
            q: Shared::new(&mut q),
            k: Shared::new(&mut k),
            ks: Shared::new(&mut ks),
            v: Shared::new(&mut v),
            ctx: Shared::new(&mut ctx),
            inter: Shared::new(&mut inter),
            qb: QBufs {
                qa: Shared::new(&mut qa),
                row_sums: Shared::new(&mut row_sums),
                row_q: Shared::new(&mut row_q),
                row_range: Shared::new(&mut row_range),
            },
            scratch: Shared::new(&mut scratch),
            scratch_len,
            bias_len: longest * longest,
            cls: Shared::new(&mut cls),
            pooled: Shared::new(&mut pooled),
            logits: Shared::new(logits),
        };
        self.team.run(|t| {
            // SAFETY: as in `bert::fast`: each member writes only its own
            // rows, (sequence, head) items or (panel, row block) items in a
            // step, and reads other members' data only after a barrier.
            unsafe { self.member(t, &b, pack, &cls_pack) };
            release_tiles();
        });
    }

    unsafe fn member(&self, t: &Member<'_>, b: &Bufs, pack: &Packing, cls_pack: &Packing) {
        let h = self.config.hidden_size;
        let ff = self.config.intermediate_size;
        let heads = self.config.num_attention_heads;
        let d = h / heads;
        let eps = self.config.layer_norm_eps as f32;
        let m = pack.rows();
        let (r0, r1) = t.share(m);
        let attn_items = attention_items(t, pack, heads);
        // The graph's `√(head size · 3)`, in f32.
        let scale = (d as f32 * 3.0).sqrt();

        math::layer_norm(
            b.x.part(r0 * h, r1 * h),
            &self.emb_norm.g,
            &self.emb_norm.b,
            eps,
        );
        t.sync();
        quantize(t, &b.qb, pack, &b.x, h);

        for l in &self.layers {
            gemm(
                t,
                &b.qb,
                m,
                h,
                &[
                    job(&l.query, &b.q, Epilogue::Plain),
                    job(&l.key, &b.k, Epilogue::Plain),
                    job(&l.value, &b.v, Epilogue::Plain),
                ],
            );
            // The graph divides the keys by the scale before the content
            // scores; p2c uses them undivided.
            {
                let k = &b.k.get()[r0 * h..r1 * h];
                for (o, &x) in b.ks.part(r0 * h, r1 * h).iter_mut().zip(k) {
                    *o = x / scale;
                }
                t.sync();
            }
            {
                let scratch = b
                    .scratch
                    .part(t.id * b.scratch_len, (t.id + 1) * b.scratch_len);
                let (bias, scratch) = scratch.split_at_mut(b.bias_len);
                let (q, k, ks, v) = (b.q.get(), b.k.get(), b.ks.get(), b.v.get());
                for &(seq, hd) in &attn_items {
                    let (s0, len) = (pack.start[seq], pack.len(seq));
                    let off = hd * d;
                    let bias = &mut bias[..len * len];
                    let stride = self.rel_rows + POS_PAD;
                    let heads_rows = d * stride;
                    crate::profile::stage(6, || {
                        rel_bias(
                            &RelBias {
                                q: &q[s0 * h..(s0 + len) * h],
                                k: &k[s0 * h..(s0 + len) * h],
                                stride: h,
                                off,
                                d,
                                n: len,
                                pos_k_t: &l.pos_k_t[hd * heads_rows..(hd + 1) * heads_rows],
                                pos_q_t: &l.pos_q_t[hd * heads_rows..(hd + 1) * heads_rows],
                                rows: stride,
                                index: self.index(len),
                                scale,
                            },
                            scratch,
                            bias,
                        )
                    });
                    let rows = s0 * h..(s0 + len) * h;
                    let a = Head {
                        q: &q[rows.clone()],
                        q_stride: h,
                        k: &ks[rows.clone()],
                        v: &v[rows],
                        kv_stride: h,
                        off,
                        d,
                        nq: len,
                        nk: len,
                        div: 1.0,
                        bias: Some(bias),
                        alibi: None,
                        causal: None,
                        out_stride: h,
                    };
                    crate::profile::stage(3, || head_general(&a, scratch, b.ctx.ptr().add(s0 * h)));
                }
                t.sync();
            }
            quantize(t, &b.qb, pack, &b.ctx, h);
            gemm(t, &b.qb, m, h, &[job(&l.attn_out, &b.q, Epilogue::Plain)]);
            math::add_layer_norm(
                &b.q.get()[r0 * h..r1 * h],
                &b.x.get()[r0 * h..r1 * h],
                &l.attn_norm.g,
                &l.attn_norm.b,
                eps,
                b.x2.part(r0 * h, r1 * h),
            );
            t.sync();
            quantize(t, &b.qb, pack, &b.x2, h);
            gemm(t, &b.qb, m, h, &[job(&l.inter, &b.inter, Epilogue::Gelu)]);
            quantize(t, &b.qb, pack, &b.inter, ff);
            gemm(t, &b.qb, m, ff, &[job(&l.out, &b.q, Epilogue::Plain)]);
            math::add_layer_norm(
                &b.q.get()[r0 * h..r1 * h],
                &b.x2.get()[r0 * h..r1 * h],
                &l.out_norm.g,
                &l.out_norm.b,
                eps,
                b.x.part(r0 * h, r1 * h),
            );
            t.sync();
            quantize(t, &b.qb, pack, &b.x, h);
        }

        // Head: the first token of each pair → pooler (GELU) → classifier.
        let batch = cls_pack.rows();
        let (c0, c1) = t.share(batch);
        let x = b.x.get();
        for (s, &first) in pack.start[c0..c1].iter().enumerate() {
            let s = c0 + s;
            b.cls
                .part(s * h, (s + 1) * h)
                .copy_from_slice(&x[first * h..(first + 1) * h]);
        }
        t.sync();
        quantize(t, &b.qb, cls_pack, &b.cls, h);
        gemm(
            t,
            &b.qb,
            batch,
            h,
            &[job(&self.pooler, &b.pooled, Epilogue::Gelu)],
        );
        quantize(t, &b.qb, cls_pack, &b.pooled, h);
        gemm(
            t,
            &b.qb,
            batch,
            h,
            &[job(&self.classifier, &b.logits, Epilogue::Plain)],
        );
    }
}

struct Bufs {
    x: Shared<f32>,
    x2: Shared<f32>,
    q: Shared<f32>,
    k: Shared<f32>,
    /// `k` divided by the attention scale.
    ks: Shared<f32>,
    v: Shared<f32>,
    ctx: Shared<f32>,
    inter: Shared<f32>,
    qb: QBufs,
    scratch: Shared<f32>,
    scratch_len: usize,
    /// The attention bias part at the start of each member's scratch.
    bias_len: usize,
    cls: Shared<f32>,
    pooled: Shared<f32>,
    logits: Shared<f32>,
}

/// DeBERTa's log-bucketed relative position (`make_log_bucket_position`),
/// with the graph's f32 arithmetic: exact within `±span/2`, logarithmic
/// beyond, up to `max_position`.
pub fn log_bucket(rel: i64, span: i64, max_position: i64) -> i64 {
    let mid = span / 2;
    let abs = if rel < mid && rel > -mid {
        mid - 1
    } else {
        rel.abs()
    };
    if abs <= mid {
        return rel;
    }
    // ln((max_position − 1) / mid), rounded once to f32 as the exporter
    // stored it.
    let log_ratio = (((max_position - 1) as f64) / mid as f64).ln() as f32;
    let log_pos =
        ((abs as f32 / mid as f32).ln() / log_ratio * (mid - 1) as f32).ceil() + mid as f32;
    (log_pos * rel.signum() as f32) as i64
}

/// The fp32 weight of the `MatMul` whose name starts with `prefix`, through
/// an `Identity` node if the graph has one in between.
fn fp32_weight(g: &OnnxGraph, prefix: &str) -> Result<Vec<f32>> {
    let node = g
        .nodes
        .iter()
        .find(|n| n.op_type == "MatMul" && n.name.starts_with(prefix))
        .with_context(|| format!("no MatMul under {prefix}"))?;
    let mut name = node.inputs.get(1).context("MatMul without weight")?.clone();
    if let Some(id) = g
        .nodes
        .iter()
        .find(|n| n.op_type == "Identity" && n.outputs.first() == Some(&name))
    {
        name = id.inputs.first().context("Identity without input")?.clone();
    }
    g.get(&name)?.to_f32()
}

/// `x · w + b` for the rows of `x` (`[rows, k]`, `w` `[k, n]`, `n = b.len()`).
fn project(x: &[f32], w: &[f32], b: &[f32], k: usize) -> Vec<f32> {
    let n = b.len();
    let mut out = vec![0f32; x.len() / k * n];
    math::matmul_acc(x, k, w, n, &mut out);
    // The graph adds the bias after the multiply.
    for or in out.chunks_exact_mut(n) {
        for (o, &bv) in or.iter_mut().zip(b) {
            *o += bv;
        }
    }
    out
}

/// Zeros after the relative embedding rows in each transposed row, for
/// [`rel_bias`]'s 32-wide tiles.
const POS_PAD: usize = 32;

/// `[rows, hidden]` → `[heads][head size][rows + POS_PAD]`.
fn per_head_transposed(x: &[f32], h: usize) -> Vec<f32> {
    let rows = x.len() / h;
    let stride = rows + POS_PAD;
    let mut out = vec![0f32; h * stride];
    for (r, row) in x.chunks_exact(h).enumerate() {
        // Column `c` of the hidden state is (head c / d, column c % d),
        // whose transposed row is `c` again.
        for (c, &v) in row.iter().enumerate() {
            out[c * stride + r] = v;
        }
    }
    out
}

/// Loads an NLI model from a model directory in the HuggingFace layout.
pub fn load_dir(dir: &Path, onnx_file: &str) -> Result<NliModel> {
    NliModel::load(&NliFiles {
        onnx: &dir.join(onnx_file),
        config: &dir.join("config.json"),
        tokenizer: &dir.join("tokenizer.json"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_buckets_are_exact_near_and_logarithmic_far() {
        let b = |r| log_bucket(r, 256, 512);
        for r in -128..=128 {
            assert_eq!(b(r), r);
        }
        assert_eq!(b(129), 129);
        assert_eq!(b(-129), -129);
        assert_eq!(b(511), 255);
        assert_eq!(b(-511), -255);
        for r in 1..512 {
            assert_eq!(b(-r), -b(r), "odd symmetry at {r}");
            assert!(b(r) >= b(r - 1), "monotone at {r}");
        }
    }
}
