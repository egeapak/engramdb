//! The T5 text-to-text model (`t5-small`, uint8), used for memory titles:
//! an encoder, a decoder with cross-attention, and greedy generation.
//!
//! Read from the same two ONNX files ONNX Runtime ran (encoder and decoder
//! without a key/value cache), and computed with the graphs' order of
//! operations:
//!
//! - Norms are RMS norms without a bias: `w · (x / √(mean(x²) + ε))`.
//! - Attention has no `1/√d` scale; a learned bias per (bucket, head) is
//!   added to the scores, read from the first block's table and shared by
//!   every block. Encoder buckets are bidirectional, decoder buckets causal.
//!   Cross-attention has no position bias.
//! - The feed-forward is `wo(ReLU(wi(x)))`.
//! - The output layer is the decoder's embedding table (`shared`), applied
//!   in fp32 to the final norm's output times `d_model^-0.5`.
//! - The decoder graph has no cache, so every step runs it over all tokens
//!   so far. This engine does the same: the decoder's dynamic quantization
//!   ranges cover the whole token sequence, so a cache (quantizing only the
//!   new token) would change the numbers. Cross-attention keys and values
//!   depend only on the encoder output and are computed once.
//!
//! One text at a time, so per-tensor quantization (ONNX Runtime's) and
//! per-sequence quantization (this crate's) are the same thing here.

use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;
use tokenizers::Tokenizer;

use crate::kernels::attention::{general_scratch_len, head_general, Head};
use crate::kernels::qgemm::{pad_k, release_tiles, Epilogue, Isa};
use crate::kernels::quant::QParams;
use crate::layers::{Linear, Table};
use crate::onnx::OnnxGraph;
use crate::steps::{attention_items, gemm, job, quantize, Job, Packing, QBufs};
use crate::team::{Member, Shared, Team};
use std::sync::Arc;

/// The fields of T5's `config.json` the forward pass needs.
#[derive(Debug, Clone, Deserialize)]
pub struct T5Config {
    pub d_model: usize,
    pub d_ff: usize,
    pub d_kv: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    #[serde(default)]
    pub num_decoder_layers: Option<usize>,
    pub relative_attention_num_buckets: usize,
    #[serde(default = "default_max_distance")]
    pub relative_attention_max_distance: usize,
    #[serde(default = "default_eps")]
    pub layer_norm_epsilon: f64,
    #[serde(default)]
    pub decoder_start_token_id: u32,
    #[serde(default = "default_eos")]
    pub eos_token_id: u32,
}

fn default_max_distance() -> usize {
    128
}

fn default_eps() -> f64 {
    1e-6
}

fn default_eos() -> u32 {
    1
}

impl T5Config {
    fn inner(&self) -> usize {
        self.num_heads * self.d_kv
    }

    fn decoder_layers(&self) -> usize {
        self.num_decoder_layers.unwrap_or(self.num_layers)
    }
}

/// q, k, v and output projections of one attention block (no biases).
struct Attn {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
}

struct EncLayer {
    attn_norm: Vec<f32>,
    attn: Attn,
    ff_norm: Vec<f32>,
    wi: Linear,
    wo: Linear,
}

struct DecLayer {
    self_norm: Vec<f32>,
    self_attn: Attn,
    cross_norm: Vec<f32>,
    cross: Attn,
    ff_norm: Vec<f32>,
    wi: Linear,
    wo: Linear,
}

/// A loaded T5 model.
///
/// The weights and the tokenizer are behind `Arc`s so that [`T5::share`] can
/// give a pool member its own thread team over the same model.
pub struct T5 {
    config: T5Config,
    enc_embed: Arc<Table>,
    /// The decoder's embedding table, also its output layer.
    shared: Arc<Table>,
    /// `[buckets, heads]`.
    enc_rel: Arc<Table>,
    dec_rel: Arc<Table>,
    enc: Arc<Vec<EncLayer>>,
    enc_final: Arc<Vec<f32>>,
    dec: Arc<Vec<DecLayer>>,
    dec_final: Arc<Vec<f32>>,
    /// What the decoder's final norm output is multiplied by before the
    /// output layer (`d_model^-0.5` for tied embeddings).
    lm_scale: f32,
    tokenizer: Arc<Tokenizer>,
    team: Team,
}

/// The files of one T5 model directory.
pub struct T5Files<'a> {
    pub encoder: &'a Path,
    pub decoder: &'a Path,
    pub config: &'a Path,
    pub tokenizer: &'a Path,
}

/// The encoder output as the decoder needs it: each decoder layer's
/// cross-attention keys and values (`[tokens, inner]` each).
pub struct Encoded {
    len: usize,
    /// Layer `l`: keys at `kv[2 l]`, values at `kv[2 l + 1]`.
    kv: Vec<Vec<f32>>,
}

impl T5 {
    pub fn load(files: &T5Files<'_>) -> Result<Self> {
        let config: T5Config = serde_json::from_str(
            &std::fs::read_to_string(files.config)
                .with_context(|| format!("read {}", files.config.display()))?,
        )
        .context("parse config.json")?;
        let tokenizer =
            Tokenizer::from_file(files.tokenizer).map_err(|e| anyhow!("load tokenizer: {e}"))?;
        let isa = Isa::detect();
        let (enc_embed, enc_rel, enc, enc_final) = {
            let g = OnnxGraph::from_file(files.encoder)?;
            load_encoder(&g, &config, isa)?
        };
        let g = OnnxGraph::from_file(files.decoder)?;
        let (shared, dec_rel, dec, dec_final, lm_scale) = load_decoder(&g, &config, isa)?;
        let (d, heads) = (config.d_model, config.num_heads);
        for t in [&enc_embed, &shared] {
            if t.dim() != d || t.rows() == 0 {
                bail!("embedding table of width {} for d_model {d}", t.dim());
            }
        }
        for t in [&enc_rel, &dec_rel] {
            if t.dim() != heads || t.rows() != config.relative_attention_num_buckets {
                bail!(
                    "relative attention table {}x{}, expected {}x{heads}",
                    t.rows(),
                    t.dim(),
                    config.relative_attention_num_buckets
                );
            }
        }
        Ok(Self {
            config,
            enc_embed: Arc::new(enc_embed),
            shared: Arc::new(shared),
            enc_rel: Arc::new(enc_rel),
            dec_rel: Arc::new(dec_rel),
            enc: Arc::new(enc),
            enc_final: Arc::new(enc_final),
            dec: Arc::new(dec),
            dec_final: Arc::new(dec_final),
            lm_scale,
            tokenizer: Arc::new(tokenizer),
            team: Team::new(Team::default_threads()),
        })
    }

    /// Sets the number of threads one call uses.
    pub fn set_threads(&mut self, threads: usize) {
        self.team = Team::new(threads);
    }

    /// Another model over the same weights and tokenizer, with its own team
    /// of as many threads as this one's: a title pool member without a
    /// second copy of the model (~66 MB of weights and a ~43 MB tokenizer).
    /// The weights are only read, so the two run at once, and their output
    /// is the same.
    pub fn share(&self) -> Self {
        Self {
            config: self.config.clone(),
            enc_embed: Arc::clone(&self.enc_embed),
            shared: Arc::clone(&self.shared),
            enc_rel: Arc::clone(&self.enc_rel),
            dec_rel: Arc::clone(&self.dec_rel),
            enc: Arc::clone(&self.enc),
            enc_final: Arc::clone(&self.enc_final),
            dec: Arc::clone(&self.dec),
            dec_final: Arc::clone(&self.dec_final),
            lm_scale: self.lm_scale,
            tokenizer: Arc::clone(&self.tokenizer),
            team: Team::new(self.team.threads()),
        }
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn config(&self) -> &T5Config {
        &self.config
    }

    /// Greedy generation from `input` token ids: at most `max_new` tokens,
    /// stopping before the end-of-sequence token. The start token is not
    /// part of the result. Ties in the argmax go to the higher token id
    /// (`Iterator::max_by`), as the ONNX Runtime path did.
    pub fn generate(&self, input: &[u32], max_new: usize) -> Result<Vec<u32>> {
        let enc = self.encode(input)?;
        let mut tokens = vec![self.config.decoder_start_token_id];
        for _ in 0..max_new {
            let logits = self.decode(&enc, &tokens)?;
            let next = logits
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                .map_or(self.config.eos_token_id, |(i, _)| i as u32);
            if next == self.config.eos_token_id {
                break;
            }
            tokens.push(next);
        }
        tokens.remove(0);
        Ok(tokens)
    }

    /// Runs the encoder over `input` and computes every decoder layer's
    /// cross-attention keys and values.
    pub fn encode(&self, input: &[u32]) -> Result<Encoded> {
        let s = input.len();
        if s == 0 {
            bail!("empty input");
        }
        let (d, inner) = (self.config.d_model, self.config.inner());
        let mut x = vec![0f32; s * d];
        for (row, &id) in x.chunks_exact_mut(d).zip(input) {
            let id = id as usize;
            if id >= self.enc_embed.rows() {
                bail!("token id {id} out of range");
            }
            self.enc_embed.write_row(id, row);
        }
        let bias = self.position_bias(&self.enc_rel, s, true);
        let mut kv = vec![vec![0f32; s * inner]; 2 * self.dec.len()];
        let pack = Packing::new(&[s]);
        let mut bufs = RunBufs::new(&self.config, s, s, self.team.threads());
        let kv_shared: Vec<Shared<f32>> = kv.iter_mut().map(|v| Shared::new(v)).collect();
        let b = bufs.shared(&mut x, &bias, &mut []);
        self.team.run(|t| {
            // SAFETY: as in `bert::fast`: each member writes only its own
            // rows, heads or (panel, row block) items in a step, and reads
            // other members' data only after a barrier.
            unsafe { self.encoder_member(t, &b, &pack, &kv_shared) };
            release_tiles();
        });
        drop(kv_shared);
        Ok(Encoded { len: s, kv })
    }

    /// The next-token logits after `tokens` (the start token first).
    pub fn decode(&self, enc: &Encoded, tokens: &[u32]) -> Result<Vec<f32>> {
        let n = tokens.len();
        if n == 0 {
            bail!("no decoder tokens");
        }
        if enc.kv.len() != 2 * self.dec.len() {
            bail!("encoder output of another model");
        }
        let d = self.config.d_model;
        let mut x = vec![0f32; n * d];
        for (row, &id) in x.chunks_exact_mut(d).zip(tokens) {
            let id = id as usize;
            if id >= self.shared.rows() {
                bail!("token id {id} out of range");
            }
            self.shared.write_row(id, row);
        }
        let bias = self.position_bias(&self.dec_rel, n, false);
        let pack = Packing::new(&[n]);
        let mut bufs = RunBufs::new(&self.config, n, enc.len, self.team.threads());
        let mut logits = vec![0f32; self.shared.rows()];
        let b = bufs.shared(&mut x, &bias, &mut logits);
        let kv: Vec<&[f32]> = enc.kv.iter().map(Vec::as_slice).collect();
        self.team.run(|t| {
            // SAFETY: as in `encode`.
            unsafe { self.decoder_member(t, &b, &pack, &kv, enc.len) };
            release_tiles();
        });
        Ok(logits)
    }

    /// The relative position bias, `[heads, n, n]`, as the graphs compute it
    /// (`relative_position = key − query`).
    fn position_bias(&self, table: &Table, n: usize, bidirectional: bool) -> Vec<f32> {
        let heads = self.config.num_heads;
        let mut row = vec![0f32; heads];
        let mut bias = vec![0f32; heads * n * n];
        for i in 0..n {
            for j in 0..n {
                let bucket = relative_bucket(
                    j as i64 - i as i64,
                    bidirectional,
                    self.config.relative_attention_num_buckets,
                    self.config.relative_attention_max_distance,
                );
                table.write_row(bucket, &mut row);
                for (h, &v) in row.iter().enumerate() {
                    bias[h * n * n + i * n + j] = v;
                }
            }
        }
        bias
    }

    unsafe fn encoder_member(&self, t: &Member<'_>, b: &Bufs, pack: &Packing, kv: &[Shared<f32>]) {
        let c = &self.config;
        let (d, ff) = (c.d_model, c.d_ff);
        let eps = c.layer_norm_epsilon as f32;
        let m = pack.rows();
        let (r0, r1) = t.share(m);
        for l in self.enc.iter() {
            rms_rows(b, r0, r1, d, &l.attn_norm, eps, 1.0);
            t.sync();
            self.self_attention(t, b, pack, &l.attn, None);
            add_rows(b, r0, r1, d);
            self.feed_forward(t, b, pack, &l.ff_norm, &l.wi, &l.wo, r0, r1, ff, eps);
        }
        rms_rows(b, r0, r1, d, &self.enc_final, eps, 1.0);
        t.sync();
        // The decoder quantizes the encoder output once and runs every
        // layer's cross-attention keys and values from it.
        quantize(t, &b.qb, pack, &b.h, d);
        let jobs: Vec<Job<'_>> = self
            .dec
            .iter()
            .enumerate()
            .flat_map(|(i, l)| {
                [
                    job(&l.cross.k, &kv[2 * i], Epilogue::Plain),
                    job(&l.cross.v, &kv[2 * i + 1], Epilogue::Plain),
                ]
            })
            .collect();
        gemm(t, &b.qb, m, d, &jobs);
    }

    unsafe fn decoder_member(
        &self,
        t: &Member<'_>,
        b: &Bufs,
        pack: &Packing,
        kv: &[&[f32]],
        enc_len: usize,
    ) {
        let c = &self.config;
        let (d, ff, inner, dk) = (c.d_model, c.d_ff, c.inner(), c.d_kv);
        let eps = c.layer_norm_epsilon as f32;
        let m = pack.rows();
        let (r0, r1) = t.share(m);
        for (li, l) in self.dec.iter().enumerate() {
            rms_rows(b, r0, r1, d, &l.self_norm, eps, 1.0);
            t.sync();
            self.self_attention(t, b, pack, &l.self_attn, Some(0));
            add_rows(b, r0, r1, d);

            // Cross-attention: queries from the decoder, keys and values
            // from the encoder.
            rms_rows(b, r0, r1, d, &l.cross_norm, eps, 1.0);
            t.sync();
            quantize(t, &b.qb, pack, &b.h, d);
            gemm(t, &b.qb, m, d, &[job(&l.cross.q, &b.q, Epilogue::Plain)]);
            {
                let scratch = b
                    .scratch
                    .part(t.id * b.scratch_len, (t.id + 1) * b.scratch_len);
                let q = b.q.get();
                for (_, hd) in attention_items(t, pack, c.num_heads) {
                    let a = Head {
                        q: &q[..m * inner],
                        q_stride: inner,
                        k: kv[2 * li],
                        v: kv[2 * li + 1],
                        kv_stride: inner,
                        off: hd * dk,
                        d: dk,
                        nq: m,
                        nk: enc_len,
                        div: 1.0,
                        bias: None,
                        alibi: None,
                        causal: None,
                        out_stride: inner,
                    };
                    head_general(&a, scratch, b.ctx.ptr());
                }
                t.sync();
            }
            quantize(t, &b.qb, pack, &b.ctx, inner);
            gemm(
                t,
                &b.qb,
                m,
                inner,
                &[job(&l.cross.o, &b.tmp, Epilogue::Plain)],
            );
            add_rows(b, r0, r1, d);

            self.feed_forward(t, b, pack, &l.ff_norm, &l.wi, &l.wo, r0, r1, ff, eps);
        }
        // The output layer, on the last token only: final norm times the
        // scale, then one dot product per vocabulary row, each member a
        // share of the vocabulary. (The last row's residual add is another
        // member's: wait for it.)
        t.sync();
        if t.id == 0 {
            let last = (m - 1) * d;
            let x = &b.x.get()[last..last + d];
            rms_norm(x, &self.dec_final, eps, self.lm_scale, b.h.part(0, d));
        }
        t.sync();
        let y = &b.h.get()[..d];
        let vocab = self.shared.rows();
        let (v0, v1) = t.share(vocab);
        let logits = b.logits.part(v0, v1);
        self.shared.dot_rows(v0, y, logits);
    }

    /// Self-attention from the normed rows in `h` into `tmp` (the output
    /// projection's result): q, k, v, attention with the position bias, o.
    unsafe fn self_attention(
        &self,
        t: &Member<'_>,
        b: &Bufs,
        pack: &Packing,
        a: &Attn,
        causal: Option<usize>,
    ) {
        let c = &self.config;
        let (d, inner, dk) = (c.d_model, c.inner(), c.d_kv);
        let m = pack.rows();
        quantize(t, &b.qb, pack, &b.h, d);
        gemm(
            t,
            &b.qb,
            m,
            d,
            &[
                job(&a.q, &b.q, Epilogue::Plain),
                job(&a.k, &b.k, Epilogue::Plain),
                job(&a.v, &b.v, Epilogue::Plain),
            ],
        );
        {
            let scratch = b
                .scratch
                .part(t.id * b.scratch_len, (t.id + 1) * b.scratch_len);
            let (q, k, v) = (b.q.get(), b.k.get(), b.v.get());
            let bias = b.bias.get();
            for (_, hd) in attention_items(t, pack, c.num_heads) {
                let head = Head {
                    q: &q[..m * inner],
                    q_stride: inner,
                    k: &k[..m * inner],
                    v: &v[..m * inner],
                    kv_stride: inner,
                    off: hd * dk,
                    d: dk,
                    nq: m,
                    nk: m,
                    div: 1.0,
                    bias: Some(&bias[hd * m * m..(hd + 1) * m * m]),
                    alibi: None,
                    causal,
                    out_stride: inner,
                };
                head_general(&head, scratch, b.ctx.ptr());
            }
            t.sync();
        }
        quantize(t, &b.qb, pack, &b.ctx, inner);
        gemm(t, &b.qb, m, inner, &[job(&a.o, &b.tmp, Epilogue::Plain)]);
    }

    /// `x += wo(ReLU(wi(rms(x))))`, each member its own rows of `x`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn feed_forward(
        &self,
        t: &Member<'_>,
        b: &Bufs,
        pack: &Packing,
        norm: &[f32],
        wi: &Linear,
        wo: &Linear,
        r0: usize,
        r1: usize,
        ff: usize,
        eps: f32,
    ) {
        let d = self.config.d_model;
        let m = pack.rows();
        rms_rows(b, r0, r1, d, norm, eps, 1.0);
        t.sync();
        quantize(t, &b.qb, pack, &b.h, d);
        gemm(t, &b.qb, m, d, &[job(wi, &b.ff, Epilogue::Relu)]);
        quantize(t, &b.qb, pack, &b.ff, ff);
        gemm(t, &b.qb, m, ff, &[job(wo, &b.tmp, Epilogue::Plain)]);
        add_rows(b, r0, r1, d);
    }
}

/// `h = rms(x) · w · scale` for rows `r0..r1`. Reads only these rows of `x`:
/// another member may still be in [`add_rows`] on its own.
unsafe fn rms_rows(b: &Bufs, r0: usize, r1: usize, d: usize, w: &[f32], eps: f32, scale: f32) {
    let x = b.x.range(r0 * d, r1 * d);
    let h = b.h.part(r0 * d, r1 * d);
    for (xr, hr) in x.chunks_exact(d).zip(h.chunks_exact_mut(d)) {
        rms_norm(xr, w, eps, scale, hr);
    }
}

/// `x += tmp` for rows `r0..r1` (the residual connection).
unsafe fn add_rows(b: &Bufs, r0: usize, r1: usize, d: usize) {
    let tmp = &b.tmp.get()[r0 * d..r1 * d];
    for (o, &v) in b.x.part(r0 * d, r1 * d).iter_mut().zip(tmp) {
        *o += v;
    }
}

/// T5's layer norm, in the graph's order: `w · (x · (1 / √(mean(x²) + ε)))`,
/// then times `scale` when it is not 1.
fn rms_norm(x: &[f32], w: &[f32], eps: f32, scale: f32, out: &mut [f32]) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    for ((o, &v), &g) in out.iter_mut().zip(x).zip(w) {
        *o = g * (v * inv);
        if scale != 1.0 {
            *o *= scale;
        }
    }
}

/// T5's relative position bucket for `rel = key − query`, with the graphs'
/// float arithmetic (f32 log, truncation toward zero).
pub fn relative_bucket(
    rel: i64,
    bidirectional: bool,
    buckets: usize,
    max_distance: usize,
) -> usize {
    let (mut buckets, mut base) = (buckets as i64, 0i64);
    let n = if bidirectional {
        buckets /= 2;
        if rel > 0 {
            base = buckets;
        }
        rel.abs()
    } else {
        (-rel).max(0)
    };
    let max_exact = buckets / 2;
    if n < max_exact {
        return (base + n) as usize;
    }
    // ln(max_distance / max_exact), rounded once to f32 as the exporter
    // stored it.
    let log_ratio = ((max_distance as f64) / (max_exact as f64)).ln() as f32;
    let large = (n as f32 / max_exact as f32).ln() / log_ratio * (buckets - max_exact) as f32;
    let large = (max_exact + large as i64).min(buckets - 1);
    (base + large) as usize
}

/// The per-call buffers of one encoder or decoder run.
struct RunBufs {
    h: Vec<f32>,
    tmp: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    ctx: Vec<f32>,
    ff: Vec<f32>,
    qa: Vec<u8>,
    row_sums: Vec<i32>,
    row_q: Vec<QParams>,
    row_range: Vec<(f32, f32)>,
    scratch: Vec<f32>,
    scratch_len: usize,
}

impl RunBufs {
    fn new(c: &T5Config, m: usize, nk: usize, threads: usize) -> Self {
        let (d, inner, ff) = (c.d_model, c.inner(), c.d_ff);
        let kp = pad_k(d.max(inner).max(ff));
        let scratch_len = general_scratch_len(c.d_kv, nk.max(m));
        Self {
            h: vec![0f32; m * d],
            tmp: vec![0f32; m * d],
            q: vec![0f32; m * inner],
            k: vec![0f32; m * inner],
            v: vec![0f32; m * inner],
            ctx: vec![0f32; m * inner],
            ff: vec![0f32; m * ff],
            qa: vec![0u8; m * kp],
            row_sums: vec![0i32; m],
            row_q: vec![
                QParams {
                    scale: 1.0,
                    zero_point: 0
                };
                m
            ],
            row_range: vec![(0f32, 0f32); m],
            scratch: vec![0f32; scratch_len * threads],
            scratch_len,
        }
    }

    fn shared(&mut self, x: &mut [f32], bias: &[f32], logits: &mut [f32]) -> Bufs {
        Bufs {
            x: Shared::new(x),
            h: Shared::new(&mut self.h),
            tmp: Shared::new(&mut self.tmp),
            q: Shared::new(&mut self.q),
            k: Shared::new(&mut self.k),
            v: Shared::new(&mut self.v),
            ctx: Shared::new(&mut self.ctx),
            ff: Shared::new(&mut self.ff),
            qb: QBufs {
                qa: Shared::new(&mut self.qa),
                row_sums: Shared::new(&mut self.row_sums),
                row_q: Shared::new(&mut self.row_q),
                row_range: Shared::new(&mut self.row_range),
            },
            // Read only.
            // SAFETY: no member writes `bias`; `Shared` only hands out
            // shared views of it here.
            bias: unsafe { Shared::from_raw(bias.as_ptr().cast_mut(), bias.len()) },
            scratch: Shared::new(&mut self.scratch),
            scratch_len: self.scratch_len,
            logits: Shared::new(logits),
        }
    }
}

struct Bufs {
    x: Shared<f32>,
    h: Shared<f32>,
    tmp: Shared<f32>,
    q: Shared<f32>,
    k: Shared<f32>,
    v: Shared<f32>,
    ctx: Shared<f32>,
    ff: Shared<f32>,
    qb: QBufs,
    bias: Shared<f32>,
    scratch: Shared<f32>,
    scratch_len: usize,
    logits: Shared<f32>,
}

type EncoderParts = (Table, Table, Vec<EncLayer>, Vec<f32>);
type DecoderParts = (Table, Table, Vec<DecLayer>, Vec<f32>, f32);

fn norm(g: &OnnxGraph, name: &str, d: usize) -> Result<Vec<f32>> {
    let w = g.get(name)?.to_f32()?;
    if w.len() != d {
        bail!("{name}: {} values for d_model {d}", w.len());
    }
    Ok(w)
}

fn check(lin: &Linear, want: (usize, usize), what: &str) -> Result<()> {
    if !lin.is_quant() || lin.shape() != want {
        bail!("{what}: weight {:?}, expected uint8 {want:?}", lin.shape());
    }
    Ok(())
}

fn attn(g: &OnnxGraph, p: &str, c: &T5Config, isa: Isa) -> Result<Attn> {
    let (d, inner) = (c.d_model, c.inner());
    let lin = |name: &str| Linear::load_opt(g, &format!("{p}{name}/"), None, isa);
    let a = Attn {
        q: lin("q")?,
        k: lin("k")?,
        v: lin("v")?,
        o: lin("o")?,
    };
    for (l, want, what) in [
        (&a.q, (d, inner), "q"),
        (&a.k, (d, inner), "k"),
        (&a.v, (d, inner), "v"),
        (&a.o, (inner, d), "o"),
    ] {
        check(l, want, &format!("{p}{what}"))?;
    }
    Ok(a)
}

fn ffn(g: &OnnxGraph, p: &str, c: &T5Config, isa: Isa) -> Result<(Linear, Linear)> {
    let wi = Linear::load_opt(g, &format!("{p}DenseReluDense/wi/"), None, isa)?;
    let wo = Linear::load_opt(g, &format!("{p}DenseReluDense/wo/"), None, isa)?;
    check(&wi, (c.d_model, c.d_ff), &format!("{p}wi"))?;
    check(&wo, (c.d_ff, c.d_model), &format!("{p}wo"))?;
    Ok((wi, wo))
}

fn load_encoder(g: &OnnxGraph, c: &T5Config, isa: Isa) -> Result<EncoderParts> {
    let d = c.d_model;
    let embed = Table::load(g, "embed_tokens.weight")?;
    let rel = Table::load(
        g,
        "block.0.layer.0.SelfAttention.relative_attention_bias.weight",
    )?;
    let mut layers = Vec::with_capacity(c.num_layers);
    for i in 0..c.num_layers {
        let (wi, wo) = ffn(g, &format!("/block.{i}/layer.1/"), c, isa)?;
        layers.push(EncLayer {
            attn_norm: norm(g, &format!("block.{i}.layer.0.layer_norm.weight"), d)?,
            attn: attn(g, &format!("/block.{i}/layer.0/SelfAttention/"), c, isa)?,
            ff_norm: norm(g, &format!("block.{i}.layer.1.layer_norm.weight"), d)?,
            wi,
            wo,
        });
    }
    let fin = norm(g, "final_layer_norm.weight", d)?;
    Ok((embed, rel, layers, fin))
}

fn load_decoder(g: &OnnxGraph, c: &T5Config, isa: Isa) -> Result<DecoderParts> {
    let d = c.d_model;
    let shared = Table::load(g, "shared.weight")?;
    let rel = Table::load(
        g,
        "decoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
    )?;
    let mut layers = Vec::with_capacity(c.decoder_layers());
    for i in 0..c.decoder_layers() {
        let p = format!("/decoder/block.{i}/");
        let n = format!("decoder.block.{i}.");
        let (wi, wo) = ffn(g, &format!("{p}layer.2/"), c, isa)?;
        layers.push(DecLayer {
            self_norm: norm(g, &format!("{n}layer.0.layer_norm.weight"), d)?,
            self_attn: attn(g, &format!("{p}layer.0/SelfAttention/"), c, isa)?,
            cross_norm: norm(g, &format!("{n}layer.1.layer_norm.weight"), d)?,
            cross: attn(g, &format!("{p}layer.1/EncDecAttention/"), c, isa)?,
            ff_norm: norm(g, &format!("{n}layer.2.layer_norm.weight"), d)?,
            wi,
            wo,
        });
    }
    let fin = norm(g, "decoder.final_layer_norm.weight", d)?;
    // The output layer's input scale: the constant the graph multiplies the
    // final norm's output by (`/Mul`), else none (untied output layers).
    let lm_scale = match g
        .nodes
        .iter()
        .find(|n| n.op_type == "Mul" && n.name == "/Mul")
    {
        Some(node) => node
            .inputs
            .iter()
            .find_map(|i| g.constant(i).ok())
            .context("output scale is not a constant")?
            .scalar_f32()?,
        None => 1.0,
    };
    // The output layer must be the shared table (tied embeddings).
    let lm = g
        .nodes
        .iter()
        .find(|n| n.name == "/lm_head/MatMul")
        .context("no output layer in the decoder graph")?;
    if !lm
        .inputs
        .get(1)
        .is_some_and(|w| w.starts_with("shared.weight"))
    {
        bail!("the output layer is not the shared embedding table");
    }
    Ok((shared, rel, layers, fin, lm_scale))
}

/// Loads `t5-small` from a model directory in the HuggingFace layout
/// (`onnx/encoder_model_quantized.onnx`, `onnx/decoder_model_quantized.onnx`).
pub fn load_dir(dir: &Path, encoder: &str, decoder: &str) -> Result<T5> {
    T5::load(&T5Files {
        encoder: &dir.join(encoder),
        decoder: &dir.join(decoder),
        config: &dir.join("config.json"),
        tokenizer: &dir.join("tokenizer.json"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_follow_the_t5_rule() {
        // Bidirectional, 32 buckets, max distance 128: 16 per direction,
        // exact below 8, logarithmic up to 15.
        let b = |r| relative_bucket(r, true, 32, 128);
        assert_eq!(b(0), 0);
        assert_eq!(b(-7), 7);
        assert_eq!(b(7), 23);
        assert_eq!(b(-8), 8);
        assert_eq!(b(-127), 15);
        assert_eq!(b(-1000), 15);
        assert_eq!(b(1000), 31);
        // Causal: only keys before the query count; 16 exact buckets.
        let c = |r| relative_bucket(r, false, 32, 128);
        assert_eq!(c(3), 0);
        assert_eq!(c(-15), 15);
        assert_eq!(c(-16), 16);
        assert_eq!(c(-1000), 31);
    }
}
