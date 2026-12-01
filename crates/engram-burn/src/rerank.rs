//! The cross-encoder reranker (`jina-reranker-v1-turbo-en`, uint8): a BERT
//! variant with ALiBi attention biases instead of position embeddings and a
//! gated GELU feed-forward, scoring a (query, document) pair with one logit.
//!
//! Read from the same ONNX file ONNX Runtime ran, and computed with the
//! graph's order of operations:
//!
//! - Embeddings: word + token type 0 (the graph has no `token_type_ids`
//!   input and uses zeros), then LayerNorm. No position embedding.
//! - Attention scores: `q · k / √d + slope_h · |i − j|` (ALiBi; the slopes
//!   are negative), softmax over the pair's tokens.
//! - Feed-forward: one multiply to `2 · intermediate` columns, then
//!   `GELU(first half) · second half`, then the output multiply.
//! - Weights are quantized per output column.
//! - Head: the first token's row → dense + tanh (pooler) → one logit.
//!
//! As in [`crate::bert`], a batch is packed (no padding rows) and every pair
//! gets its own quantization ranges, so a pair's score does not depend on
//! the other pairs of the call.

use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;
use tokenizers::Tokenizer;

use crate::embed::{load_tokenizer, ModelFiles};
use crate::kernels::attention::{general_scratch_len, head_general, Head};
use crate::kernels::math;
use crate::kernels::qgemm::{pad_k, release_tiles, Epilogue, Isa};
use crate::kernels::quant::QParams;
use crate::layers::{LayerNorm, Linear, Table};
use crate::onnx::OnnxGraph;
use crate::steps::{attention_items, gemm, job, quantize, Packing, QBufs};
use crate::team::{Member, Shared, Team};

/// The fields of the reranker's `config.json` the forward pass needs.
#[derive(Debug, Clone, Deserialize)]
pub struct RerankConfig {
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    #[serde(default = "default_eps")]
    pub layer_norm_eps: f64,
}

fn default_eps() -> f64 {
    1e-12
}

/// Most tokens in one pair (fastembed's reranker default).
pub const MAX_PAIR_TOKENS: usize = 512;

/// Most tokens scored in one forward pass (as the embedder's
/// `MAX_TOKENS_PER_RUN`, to bound the working memory).
pub const MAX_TOKENS_PER_RUN: usize = 2048;

struct Layer {
    query: Linear,
    key: Linear,
    value: Linear,
    attn_out: Linear,
    attn_norm: LayerNorm,
    /// `[hidden, 2 · intermediate]`: GELU half, then gate half.
    gated: Linear,
    out: Linear,
    out_norm: LayerNorm,
}

/// A loaded cross-encoder.
pub struct CrossEncoder {
    config: RerankConfig,
    word: Table,
    token_type: Table,
    emb_norm: LayerNorm,
    layers: Vec<Layer>,
    pooler: Linear,
    classifier: Linear,
    /// ALiBi slope of each head (negative).
    slopes: Vec<f32>,
    tokenizer: Tokenizer,
    team: Team,
}

impl CrossEncoder {
    pub fn load(files: &ModelFiles<'_>) -> Result<Self> {
        let config: RerankConfig = serde_json::from_str(
            &std::fs::read_to_string(files.config)
                .with_context(|| format!("read {}", files.config.display()))?,
        )
        .context("parse config.json")?;
        let tokenizer = load_tokenizer(files, MAX_PAIR_TOKENS)?;
        let g = OnnxGraph::from_file(files.onnx)?;
        Self::from_graph(&g, config, tokenizer, Isa::detect())
    }

    fn from_graph(
        g: &OnnxGraph,
        config: RerankConfig,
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
        let word = Table::load(g, "bert.embeddings.word_embeddings.weight")?;
        let token_type = Table::load(g, "bert.embeddings.token_type_embeddings.weight")?;
        let emb_norm = LayerNorm::load(g, "bert.embeddings.LayerNorm")?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let p = format!("/bert/encoder/layer.{i}/");
            let n = format!("bert.encoder.layer.{i}.");
            let lin = |path: &str, bias: Option<&str>| {
                Linear::load_opt(
                    g,
                    &format!("{p}{path}/"),
                    bias.map(|b| format!("{n}{b}")).as_deref(),
                    isa,
                )
            };
            layers.push(Layer {
                query: lin("attention/self/query", Some("attention.self.query.bias"))?,
                key: lin("attention/self/key", Some("attention.self.key.bias"))?,
                value: lin("attention/self/value", Some("attention.self.value.bias"))?,
                attn_out: lin(
                    "attention/output/dense",
                    Some("attention.output.dense.bias"),
                )?,
                attn_norm: LayerNorm::load(g, &format!("{n}attention.output.LayerNorm"))?,
                gated: lin("mlp/gated_layers", None)?,
                out: lin("mlp/wo", Some("mlp.wo.bias"))?,
                out_norm: LayerNorm::load(g, &format!("{n}mlp.layernorm"))?,
            });
        }
        let pooler = Linear::load_opt(
            g,
            "/bert/pooler/dense/",
            Some("bert.pooler.dense.bias"),
            isa,
        )?;
        let classifier = Linear::load_opt(g, "/classifier/", Some("classifier.bias"), isa)?;

        // Shapes the forward pass sizes its buffers from.
        if layers.len() != config.num_hidden_layers {
            bail!("layer count disagrees with config.json");
        }
        for (i, l) in layers.iter().enumerate() {
            for (lin, want, what) in [
                (&l.query, (h, h), "query"),
                (&l.key, (h, h), "key"),
                (&l.value, (h, h), "value"),
                (&l.attn_out, (h, h), "attention output"),
                (&l.gated, (h, 2 * ff), "gated"),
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
        for t in [&word, &token_type] {
            if t.dim() != h || t.rows() == 0 {
                bail!("embedding table of width {} for hidden size {h}", t.dim());
            }
        }
        if !pooler.is_quant() || pooler.shape() != (h, h) {
            bail!("pooler weight {:?}", pooler.shape());
        }
        if !classifier.is_quant() || classifier.shape().0 != h || classifier.shape().1 == 0 {
            bail!("classifier weight {:?}", classifier.shape());
        }
        // The ALiBi slopes: the constant the graph multiplies `|i - j|` by
        // (`[heads, 1, 1]`, already negative).
        let slopes = g
            .nodes
            .iter()
            .find(|n| n.op_type == "Mul" && n.name == "/bert/encoder/Mul_1")
            .and_then(|n| n.inputs.first())
            .context("no ALiBi slope multiply in the graph")
            .and_then(|c| g.constant(c))?
            .to_f32()?;
        if slopes.len() != heads {
            bail!("{} ALiBi slopes for {heads} heads", slopes.len());
        }
        Ok(Self {
            slopes,
            config,
            word,
            token_type,
            emb_norm,
            layers,
            pooler,
            classifier,
            tokenizer,
            team: Team::new(Team::default_threads()),
        })
    }

    /// Sets the number of threads one call uses.
    pub fn set_threads(&mut self, threads: usize) {
        self.team = Team::new(threads);
    }

    /// The token ids of each (query, document) pair.
    pub fn tokenize(&self, query: &str, documents: &[&str]) -> Result<Vec<Vec<u32>>> {
        documents
            .iter()
            .map(|d| {
                self.tokenizer
                    .encode((query, *d), true)
                    .map(|e| e.get_ids().to_vec())
                    .map_err(|e| anyhow!("tokenize: {e}"))
            })
            .collect()
    }

    /// One relevance logit per document for `query` (unbounded; higher is
    /// more relevant), in the order of `documents`.
    pub fn score(&self, query: &str, documents: &[&str]) -> Result<Vec<f32>> {
        let enc = self.tokenize(query, documents)?;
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

    /// Scores already tokenized pairs (each `[CLS] query [SEP] doc [SEP]`).
    pub fn forward(&self, pairs: &[&[u32]]) -> Result<Vec<f32>> {
        let h = self.config.hidden_size;
        let lens: Vec<usize> = pairs.iter().map(|p| p.len()).collect();
        if lens.contains(&0) {
            bail!("empty input");
        }
        let pack = Packing::new(&lens);
        let m = pack.rows();
        // Embeddings: word + token type 0, packed.
        let mut x = vec![0f32; m * h];
        for (r, &id) in pairs.iter().flat_map(|p| p.iter()).enumerate() {
            let id = id as usize;
            if id >= self.word.rows() {
                bail!("token id {id} out of range");
            }
            let row = &mut x[r * h..(r + 1) * h];
            self.word.write_row(id, row);
            self.token_type.add_row(0, row);
        }
        let classes = self.classifier.shape().1;
        let mut logits = vec![0f32; pairs.len() * classes];
        self.run(&mut x, &pack, &mut logits);
        Ok(logits.chunks_exact(classes).map(|c| c[0]).collect())
    }

    fn run(&self, x: &mut [f32], pack: &Packing, logits: &mut [f32]) {
        let h = self.config.hidden_size;
        let ff = self.config.intermediate_size;
        let heads = self.config.num_attention_heads;
        let m = pack.rows();
        let batch = pack.start.len() - 1;
        let longest = (0..batch).map(|b| pack.len(b)).max().unwrap_or(0);
        let threads = self.team.threads();
        let scratch_len = general_scratch_len(h / heads, longest) + longest * longest;

        let mut x2 = vec![0f32; m * h];
        let mut q = vec![0f32; m * h];
        let mut k = vec![0f32; m * h];
        let mut v = vec![0f32; m * h];
        let mut ctx = vec![0f32; m * h];
        let mut gated = vec![0f32; m * 2 * ff];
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
            v: Shared::new(&mut v),
            ctx: Shared::new(&mut ctx),
            gated: Shared::new(&mut gated),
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
            // rows, heads or (panel, row block) items in a step, and reads
            // other members' data only after a barrier.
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

        math::layer_norm(
            b.x.part(r0 * h, r1 * h),
            &self.emb_norm.g,
            &self.emb_norm.b,
            eps,
        );
        t.sync();
        quantize(t, &b.qb, pack, &b.x, h);

        let div = (d as f32).sqrt();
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
            {
                let scratch = b
                    .scratch
                    .part(t.id * b.scratch_len, (t.id + 1) * b.scratch_len);
                let (bias, scratch) = scratch.split_at_mut(b.bias_len);
                let (q, k, v) = (b.q.get(), b.k.get(), b.v.get());
                for &(seq, hd) in &attn_items {
                    let (s0, len) = (pack.start[seq], pack.len(seq));
                    let slope = self.slopes[hd];
                    let bias = &mut bias[..len * len];
                    for i in 0..len {
                        for j in 0..len {
                            bias[i * len + j] = slope * i.abs_diff(j) as f32;
                        }
                    }
                    let rows = s0 * h..(s0 + len) * h;
                    let a = Head {
                        q: &q[rows.clone()],
                        q_stride: h,
                        k: &k[rows.clone()],
                        v: &v[rows],
                        kv_stride: h,
                        off: hd * d,
                        d,
                        nq: len,
                        nk: len,
                        div,
                        bias: Some(bias),
                        causal: None,
                        out_stride: h,
                    };
                    head_general(&a, scratch, b.ctx.ptr().add(s0 * h));
                }
                t.sync();
            }
            quantize(t, &b.qb, pack, &b.ctx, h);
            // Attention output into `q` (free now), residual, LayerNorm.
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
            gemm(t, &b.qb, m, h, &[job(&l.gated, &b.gated, Epilogue::Plain)]);
            {
                let g = &b.gated.get()[r0 * 2 * ff..r1 * 2 * ff];
                let inter = b.inter.part(r0 * ff, r1 * ff);
                for (row, out) in g.chunks_exact(2 * ff).zip(inter.chunks_exact_mut(ff)) {
                    out.copy_from_slice(&row[..ff]);
                    math::gelu(out);
                    for (o, &gate) in out.iter_mut().zip(&row[ff..]) {
                        *o *= gate;
                    }
                }
                t.sync();
            }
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

        // Head: the first token of each pair → pooler (tanh) → classifier.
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
            &[job(&self.pooler, &b.pooled, Epilogue::Plain)],
        );
        for v in b.pooled.part(c0 * h, c1 * h) {
            *v = v.tanh();
        }
        t.sync();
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
    v: Shared<f32>,
    ctx: Shared<f32>,
    gated: Shared<f32>,
    inter: Shared<f32>,
    qb: QBufs,
    scratch: Shared<f32>,
    scratch_len: usize,
    /// The ALiBi bias part at the start of each member's scratch.
    bias_len: usize,
    cls: Shared<f32>,
    pooled: Shared<f32>,
    logits: Shared<f32>,
}

/// Loads a reranker from a model directory in the HuggingFace layout.
pub fn load_dir(dir: &Path, onnx_file: &str) -> Result<CrossEncoder> {
    let onnx = dir.join(onnx_file);
    CrossEncoder::load(&ModelFiles {
        onnx: &onnx,
        config: &dir.join("config.json"),
        tokenizer: &dir.join("tokenizer.json"),
        tokenizer_config: &dir.join("tokenizer_config.json"),
        special_tokens_map: &dir.join("special_tokens_map.json"),
    })
}
