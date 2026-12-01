//! A BERT encoder (the MiniLM embedding models) on Burn, with weights read
//! from the same ONNX file ONNX Runtime runs.
//!
//! Two weight formats are read:
//!
//! - **uint8, dynamically quantized** (`model_uint8.onnx`, the shipped
//!   default). Each linear layer's weight is uint8 with one scale and zero
//!   point. The activations are quantized before every quantized multiply
//!   as `DynamicQuantizeLinear` does, with one range per text rather than
//!   per batch, and multiplied in integers ([`crate::kernels::qgemm`]). The embedding tables are uint8 too
//!   and are dequantized per looked-up row.
//! - **fp32** (`model.onnx`). Used to check the architecture against ONNX
//!   Runtime without quantization in the way.
//!
//! The model follows the ONNX graph's order of operations (for example the
//! word + token-type sum happens before the position embedding is added), so
//! that float rounding stays close to ONNX Runtime's.

use anyhow::{bail, Context, Result};
#[cfg(feature = "fp32-reference")]
use burn::tensor::{activation, module, Bool, Tensor, TensorData};
#[cfg(feature = "fp32-reference")]
use burn_flex::Flex;
use serde::Deserialize;

#[cfg(feature = "fp32-reference")]
use crate::kernels::qgemm::{pad_k, qgemm_panels, QuantizedRows};
use crate::kernels::qgemm::{Isa, PackedWeights};
use crate::kernels::quant::QParams;
#[cfg(feature = "fp32-reference")]
use crate::kernels::quant::{dynamic_params, quantize_rows};
use crate::onnx::{DataType, OnnxGraph};
use crate::team::Team;
#[cfg(feature = "fp32-reference")]
use crate::tensor::{device, from_vec, to_vec};

mod fast;

/// The fields of a HuggingFace `config.json` a BERT encoder needs.
#[derive(Debug, Clone, Deserialize)]
pub struct BertConfig {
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

/// One embedding table, uint8 (dequantized per row on lookup) or fp32.
enum Table {
    Quant {
        data: Vec<u8>,
        dim: usize,
        q: QParams,
    },
    F32 {
        data: Vec<f32>,
        dim: usize,
    },
}

impl Table {
    fn load(g: &OnnxGraph, name: &str) -> Result<Self> {
        if let Ok(t) = g.get(name) {
            let dim = *t.dims.last().context("table rank")?;
            return Ok(Self::F32 {
                data: t.to_f32()?,
                dim,
            });
        }
        let t = g.get(&format!("{name}_quantized"))?;
        let dim = *t.dims.last().context("table rank")?;
        let q = QParams {
            scale: g.get(&format!("{name}_scale"))?.scalar_f32()?,
            zero_point: g.get(&format!("{name}_zero_point"))?.scalar_u8()?,
        };
        Ok(Self::Quant {
            data: t.to_u8()?,
            dim,
            q,
        })
    }

    fn rows(&self) -> usize {
        match self {
            Self::Quant { data, dim, .. } => data.len() / dim,
            Self::F32 { data, dim } => data.len() / dim,
        }
    }

    /// Adds row `i` into `out` (`DequantizeLinear`: `(q - zp) * scale`).
    #[inline]
    fn add_row(&self, i: usize, out: &mut [f32]) {
        match self {
            Self::Quant { data, dim, q } => {
                let zp = i32::from(q.zero_point);
                for (o, &v) in out.iter_mut().zip(&data[i * dim..(i + 1) * dim]) {
                    *o += (i32::from(v) - zp) as f32 * q.scale;
                }
            }
            Self::F32 { data, dim } => {
                for (o, &v) in out.iter_mut().zip(&data[i * dim..(i + 1) * dim]) {
                    *o += v;
                }
            }
        }
    }

    /// Writes row `i` into `out`.
    #[inline]
    fn write_row(&self, i: usize, out: &mut [f32]) {
        out.fill(0.0);
        self.add_row(i, out);
    }
}

/// A linear layer `y = x · W + b`, `W` stored `[in, out]` as ONNX's `MatMul`
/// right-hand side.
// A few dozen per model, built once: the size difference costs nothing.
#[allow(clippy::large_enum_variant)]
enum Linear {
    Quant {
        w: PackedWeights,
        bias: Vec<f32>,
    },
    #[cfg(feature = "fp32-reference")]
    F32 {
        w: Tensor<2>,
        bias: Tensor<1>,
    },
}

impl Linear {
    /// Finds the `MatMul` (fp32) or `MatMulInteger` (uint8) node whose name
    /// starts with `prefix` (e.g. `/encoder/layer.0/attention/self/query/`)
    /// and loads its weight, plus the bias initializer `bias`.
    fn load(g: &OnnxGraph, prefix: &str, bias: &str, isa: Isa) -> Result<Self> {
        let node = g
            .nodes
            .iter()
            .find(|n| {
                n.name.starts_with(prefix)
                    && (n.op_type == "MatMul" || n.op_type == "MatMulInteger")
            })
            .with_context(|| format!("no MatMul under {prefix}"))?;
        let bias_v = g.get(bias)?.to_f32()?;
        let wname = node.inputs.get(1).context("MatMul without weight")?;
        let w = g.get(wname)?;
        let [k, n] = w.dims[..] else {
            bail!("weight {wname} is not 2-D: {:?}", w.dims);
        };
        if bias_v.len() != n {
            bail!("bias {bias} has {} values for {n} outputs", bias_v.len());
        }
        match (node.op_type.as_str(), w.dtype) {
            #[cfg(feature = "fp32-reference")]
            ("MatMul", DataType::F32) => Ok(Self::F32 {
                w: from_vec(w.to_f32()?, [k, n]),
                bias: from_vec(bias_v, [n]),
            }),
            #[cfg(not(feature = "fp32-reference"))]
            ("MatMul", DataType::F32) => {
                bail!("fp32 models need engram-burn's `fp32-reference` feature")
            }
            ("MatMulInteger", DataType::U8) => {
                let base = wname
                    .strip_suffix("_quantized")
                    .with_context(|| format!("unexpected quantized weight name {wname}"))?;
                let zp_name = node
                    .inputs
                    .get(3)
                    .context("MatMulInteger without zero point")?;
                let q = QParams {
                    scale: g.get(&format!("{base}_scale"))?.scalar_f32()?,
                    zero_point: g.get(zp_name)?.scalar_u8()?,
                };
                Ok(Self::Quant {
                    w: PackedWeights::pack(&w.to_u8()?, k, n, q, isa),
                    bias: bias_v,
                })
            }
            (op, dt) => bail!("unsupported {op} weight of type {dt:?} under {prefix}"),
        }
    }

    fn is_quant(&self) -> bool {
        matches!(self, Self::Quant { .. })
    }

    /// `(inputs, outputs)`.
    fn shape(&self) -> (usize, usize) {
        match self {
            Self::Quant { w, .. } => (w.k, w.n),
            #[cfg(feature = "fp32-reference")]
            Self::F32 { w, .. } => {
                let [k, n] = w.dims();
                (k, n)
            }
        }
    }
}

struct LayerNorm {
    #[cfg(feature = "fp32-reference")]
    gamma: Tensor<1>,
    #[cfg(feature = "fp32-reference")]
    beta: Tensor<1>,
    /// The same values as plain slices, for the fused kernels.
    g: Vec<f32>,
    b: Vec<f32>,
}

impl LayerNorm {
    fn load(g: &OnnxGraph, name: &str) -> Result<Self> {
        let gamma = g.get(&format!("{name}.weight"))?.to_f32()?;
        let beta = g.get(&format!("{name}.bias"))?.to_f32()?;
        let n = gamma.len();
        #[cfg(not(feature = "fp32-reference"))]
        let _ = n;
        Ok(Self {
            #[cfg(feature = "fp32-reference")]
            gamma: from_vec(gamma.clone(), [n]),
            #[cfg(feature = "fp32-reference")]
            beta: from_vec(beta.clone(), [n]),
            g: gamma,
            b: beta,
        })
    }

    #[cfg(feature = "fp32-reference")]
    fn forward(&self, x: Tensor<2>, eps: f64) -> Tensor<2> {
        module::layer_norm(x, self.gamma.clone(), Some(self.beta.clone()), eps)
    }
}

/// Each sequence's length under a right-padded `[batch, seq]` mask.
fn right_padded_lens(batch: usize, seq: usize, mask: &[u32]) -> Result<Vec<usize>> {
    let mut lens = Vec::with_capacity(batch);
    for row in mask.chunks_exact(seq.max(1)).take(batch) {
        let len = row.iter().take_while(|&&v| v != 0).count();
        if row[len..].iter().any(|&v| v != 0) {
            bail!("attention mask is not right-padded");
        }
        lens.push(len);
    }
    // `seq == 0`: every sequence is empty.
    lens.resize(batch, 0);
    Ok(lens)
}

/// Checks every weight's shape against `config.json`. The forward pass sizes
/// its buffers from the config and the kernels write each multiply's output
/// through a raw pointer, so a model file whose shapes disagree with its
/// config must fail here, not write past a buffer.
fn check_shapes(
    config: &BertConfig,
    tables: [&Table; 3],
    emb_norm: &LayerNorm,
    layers: &[Layer],
) -> Result<()> {
    let (h, ff) = (config.hidden_size, config.intermediate_size);
    if layers.len() != config.num_hidden_layers {
        bail!(
            "{} layers in the model, {} in config.json",
            layers.len(),
            config.num_hidden_layers
        );
    }
    for t in tables {
        let dim = match t {
            Table::Quant { dim, .. } | Table::F32 { dim, .. } => *dim,
        };
        if dim != h || t.rows() == 0 {
            bail!("embedding table of width {dim} for hidden size {h}");
        }
    }
    let norm = |n: &LayerNorm, what: &str| {
        if n.g.len() != h || n.b.len() != h {
            bail!(
                "{what} has {} / {} values for hidden size {h}",
                n.g.len(),
                n.b.len()
            );
        }
        Ok(())
    };
    norm(emb_norm, "embedding LayerNorm")?;
    for (i, l) in layers.iter().enumerate() {
        let linears = [
            (&l.query, (h, h), "query"),
            (&l.key, (h, h), "key"),
            (&l.value, (h, h), "value"),
            (&l.attn_out, (h, h), "attention output"),
            (&l.inter, (h, ff), "intermediate"),
            (&l.out, (ff, h), "output"),
        ];
        for (lin, want, what) in linears {
            if lin.shape() != want {
                bail!(
                    "layer {i} {what}: weight {:?}, config.json says {want:?}",
                    lin.shape()
                );
            }
        }
        norm(&l.attn_norm, "attention LayerNorm")?;
        norm(&l.out_norm, "output LayerNorm")?;
    }
    Ok(())
}

struct Layer {
    query: Linear,
    key: Linear,
    value: Linear,
    attn_out: Linear,
    attn_norm: LayerNorm,
    inter: Linear,
    out: Linear,
    out_norm: LayerNorm,
}

/// A loaded BERT encoder.
pub struct Bert {
    config: BertConfig,
    word: Table,
    position: Table,
    token_type: Table,
    emb_norm: LayerNorm,
    layers: Vec<Layer>,
    isa: Isa,
    /// The threads one forward pass runs on.
    team: Team,
}

/// Quantized activations shared by every multiply that reads the same tensor
/// (query, key and value read one quantized copy, as in the ONNX graph).
#[cfg(feature = "fp32-reference")]
struct QActs {
    data: Vec<u8>,
    row_sums: Vec<i32>,
    m: usize,
    q: QParams,
}

impl Bert {
    /// Loads the encoder from an ONNX file and its `config.json`.
    pub fn load(onnx: &std::path::Path, config: &std::path::Path) -> Result<Self> {
        let config: BertConfig = serde_json::from_str(
            &std::fs::read_to_string(config)
                .with_context(|| format!("read {}", config.display()))?,
        )
        .context("parse config.json")?;
        let g = OnnxGraph::from_file(onnx)?;
        Self::from_graph(&g, config, Isa::detect())
    }

    pub fn from_graph(g: &OnnxGraph, config: BertConfig, isa: Isa) -> Result<Self> {
        if !config
            .hidden_size
            .is_multiple_of(config.num_attention_heads)
        {
            bail!(
                "hidden size {} not divisible by {} heads",
                config.hidden_size,
                config.num_attention_heads
            );
        }
        let word = Table::load(g, "embeddings.word_embeddings.weight")?;
        let position = Table::load(g, "embeddings.position_embeddings.weight")?;
        let token_type = Table::load(g, "embeddings.token_type_embeddings.weight")?;
        let emb_norm = LayerNorm::load(g, "embeddings.LayerNorm")?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let p = format!("/encoder/layer.{i}/");
            let h = format!("encoder.layer.{i}.");
            let lin = |path: &str, bias: &str| {
                Linear::load(g, &format!("{p}{path}/"), &format!("{h}{bias}"), isa)
            };
            layers.push(Layer {
                query: lin("attention/self/query", "attention.self.query.bias")?,
                key: lin("attention/self/key", "attention.self.key.bias")?,
                value: lin("attention/self/value", "attention.self.value.bias")?,
                attn_out: lin("attention/output/dense", "attention.output.dense.bias")?,
                attn_norm: LayerNorm::load(g, &format!("{h}attention.output.LayerNorm"))?,
                inter: lin("intermediate/dense", "intermediate.dense.bias")?,
                out: lin("output/dense", "output.dense.bias")?,
                out_norm: LayerNorm::load(g, &format!("{h}output.LayerNorm"))?,
            });
        }
        check_shapes(&config, [&word, &position, &token_type], &emb_norm, &layers)?;
        let team = Team::new(Team::default_threads());
        Ok(Self {
            config,
            word,
            position,
            token_type,
            emb_norm,
            layers,
            isa,
            team,
        })
    }

    pub fn hidden_size(&self) -> usize {
        self.config.hidden_size
    }

    pub fn isa(&self) -> Isa {
        self.isa
    }

    /// Sets the number of threads one forward pass uses (default: the
    /// number of CPUs, or `ENGRAMDB_BURN_THREADS`).
    pub fn set_threads(&mut self, threads: usize) {
        self.team = Team::new(threads);
    }

    pub fn threads(&self) -> usize {
        self.team.threads()
    }

    /// Runs the encoder. Inputs are `[batch, seq]` row-major; returns
    /// `last_hidden_state` as `[batch, seq, hidden]` row-major.
    pub fn forward(
        &self,
        batch: usize,
        seq: usize,
        input_ids: &[u32],
        type_ids: &[u32],
        mask: &[u32],
    ) -> Result<Vec<f32>> {
        let m = batch * seq;
        if input_ids.len() != m || type_ids.len() != m || mask.len() != m {
            bail!("input length does not match [{batch}, {seq}]");
        }
        if seq > self.position.rows() {
            bail!(
                "sequence of {seq} tokens exceeds {} positions",
                self.position.rows()
            );
        }
        if self.all_quant() {
            return self.forward_packed(batch, seq, input_ids, type_ids, mask);
        }
        #[cfg(not(feature = "fp32-reference"))]
        bail!("fp32 models need engram-burn's `fp32-reference` feature");
        #[cfg(feature = "fp32-reference")]
        self.forward_reference(batch, seq, input_ids, type_ids, mask)
    }

    /// Like [`Bert::forward`], but returns only each sequence's unmasked
    /// rows, packed: `(rows, start)` with sequence `b` at rows
    /// `start[b]..start[b + 1]` of `[Σ lens, hidden]`. The uint8 path
    /// produces this layout itself, so no `[batch, seq, hidden]` copy is
    /// made: one long text in a batch of short ones does not multiply the
    /// output by the batch size. The mask must be right-padded.
    pub fn forward_rows(
        &self,
        batch: usize,
        seq: usize,
        input_ids: &[u32],
        type_ids: &[u32],
        mask: &[u32],
    ) -> Result<(Vec<f32>, Vec<usize>)> {
        if self.all_quant() {
            let m = batch * seq;
            if input_ids.len() != m || type_ids.len() != m || mask.len() != m {
                bail!("input length does not match [{batch}, {seq}]");
            }
            if seq > self.position.rows() {
                bail!(
                    "sequence of {seq} tokens exceeds {} positions",
                    self.position.rows()
                );
            }
            let (x, pack) = self.run_packed(batch, seq, input_ids, type_ids, mask)?;
            return Ok((x, pack.start));
        }
        let h = self.config.hidden_size;
        let padded = self.forward(batch, seq, input_ids, type_ids, mask)?;
        let lens = right_padded_lens(batch, seq, mask)?;
        let mut start = Vec::with_capacity(batch + 1);
        let mut rows = Vec::with_capacity(lens.iter().sum::<usize>() * h);
        start.push(0);
        for (b, &len) in lens.iter().enumerate() {
            rows.extend_from_slice(&padded[b * seq * h..(b * seq + len) * h]);
            start.push(start[b] + len);
        }
        Ok((rows, start))
    }

    /// The fp32 path on Burn's tensor API: the reference the uint8 path and
    /// ONNX Runtime are compared against.
    #[cfg(feature = "fp32-reference")]
    fn forward_reference(
        &self,
        batch: usize,
        seq: usize,
        input_ids: &[u32],
        type_ids: &[u32],
        mask: &[u32],
    ) -> Result<Vec<f32>> {
        let h = self.config.hidden_size;
        let m = batch * seq;
        let eps = self.config.layer_norm_eps;
        let full = vec![seq; batch];
        let e = crate::profile::stage(0, || self.embed_tokens(seq, input_ids, type_ids, &full))?;
        let mut x = self.emb_norm.forward(from_vec(e, [m, h]), eps);

        // Attention mask: `true` = padding key, masked out before softmax.
        let heads = self.config.num_attention_heads;
        let pad: Vec<bool> = mask.iter().map(|&v| v == 0).collect();
        let pad_mask = Tensor::<2, Bool>::from_data(TensorData::new(pad, [batch, seq]), &device())
            .reshape([batch, 1, 1, seq])
            .expand([batch, heads, seq, seq]);

        for layer in &self.layers {
            x = self.layer_forward(layer, x, batch, seq, pad_mask.clone(), eps)?;
        }
        to_vec(x)
    }

    fn all_quant(&self) -> bool {
        self.layers.iter().all(|l| {
            [&l.query, &l.key, &l.value, &l.attn_out, &l.inter, &l.out]
                .iter()
                .all(|x| x.is_quant())
        })
    }

    /// The uint8 path: padding rows are dropped (each sequence runs at its
    /// own length, see [`fast`]), and come back as zeros in the output.
    /// The mask must be ones then zeros per sequence (right padding).
    fn forward_packed(
        &self,
        batch: usize,
        seq: usize,
        input_ids: &[u32],
        type_ids: &[u32],
        mask: &[u32],
    ) -> Result<Vec<f32>> {
        let h = self.config.hidden_size;
        let (x, pack) = self.run_packed(batch, seq, input_ids, type_ids, mask)?;
        let mut out = vec![0f32; batch * seq * h];
        for b in 0..batch {
            let src = &x[pack.start[b] * h..pack.start[b + 1] * h];
            out[b * seq * h..b * seq * h + src.len()].copy_from_slice(src);
        }
        Ok(out)
    }

    /// The uint8 forward pass on the packed rows: returns them with the
    /// packing.
    fn run_packed(
        &self,
        batch: usize,
        seq: usize,
        input_ids: &[u32],
        type_ids: &[u32],
        mask: &[u32],
    ) -> Result<(Vec<f32>, fast::Packing)> {
        let lens = right_padded_lens(batch, seq, mask)?;
        let pack = fast::Packing::new(&lens);
        let mut x =
            crate::profile::stage(0, || self.embed_tokens(seq, input_ids, type_ids, &lens))?;
        self.forward_team(&self.team, &mut x, &pack);
        Ok((x, pack))
    }

    /// Word + token-type + position embeddings of the first `lens[b]` tokens
    /// of each sequence `b` (inputs `[batch, seq]`), packed into
    /// `[Σ lens, hidden]`.
    fn embed_tokens(
        &self,
        seq: usize,
        input_ids: &[u32],
        type_ids: &[u32],
        lens: &[usize],
    ) -> Result<Vec<f32>> {
        let h = self.config.hidden_size;
        let rows: usize = lens.iter().sum();
        // Embeddings: (word + token type) + position, as the graph orders them.
        let mut e = vec![0f32; rows * h];
        let mut pos = vec![0f32; h];
        let mut r = 0;
        for (b, &len) in lens.iter().enumerate() {
            for s in 0..len {
                let t = b * seq + s;
                let row = &mut e[r * h..(r + 1) * h];
                let id = input_ids[t] as usize;
                if id >= self.word.rows() || type_ids[t] as usize >= self.token_type.rows() {
                    bail!("token id {id} out of range");
                }
                self.word.write_row(id, row);
                self.token_type.add_row(type_ids[t] as usize, row);
                self.position.write_row(s, &mut pos);
                for (o, p) in row.iter_mut().zip(&pos) {
                    *o += p;
                }
                r += 1;
            }
        }
        Ok(e)
    }

    #[cfg(feature = "fp32-reference")]
    fn layer_forward(
        &self,
        l: &Layer,
        x: Tensor<2>,
        batch: usize,
        seq: usize,
        pad_mask: Tensor<4, Bool>,
        eps: f64,
    ) -> Result<Tensor<2>> {
        let h = self.config.hidden_size;
        let heads = self.config.num_attention_heads;
        let hd = h / heads;

        let xq = if l.query.is_quant() {
            Some(quantize(&x)?)
        } else {
            None
        };
        let split = |t: Tensor<2>| t.reshape([batch, seq, heads, hd]).swap_dims(1, 2);
        let q = split(linear(&l.query, &x, xq.as_ref())?);
        let k = split(linear(&l.key, &x, xq.as_ref())?);
        let v = split(linear(&l.value, &x, xq.as_ref())?);
        let ctx = module::attention(q, k, v, Some(pad_mask), None, Default::default());
        let ctx = ctx.swap_dims(1, 2).reshape([batch * seq, h]);

        let cq = if l.attn_out.is_quant() {
            Some(quantize(&ctx)?)
        } else {
            None
        };
        let a = linear(&l.attn_out, &ctx, cq.as_ref())?;
        let x = l.attn_norm.forward(a + x, eps);

        let xq = if l.inter.is_quant() {
            Some(quantize(&x)?)
        } else {
            None
        };
        let i = activation::gelu(linear(&l.inter, &x, xq.as_ref())?);
        let iq = if l.out.is_quant() {
            Some(quantize(&i)?)
        } else {
            None
        };
        let o = linear(&l.out, &i, iq.as_ref())?;
        Ok(l.out_norm.forward(o + x, eps))
    }
}

/// `DynamicQuantizeLinear` over a whole `[m, k]` tensor.
#[cfg(feature = "fp32-reference")]
fn quantize(x: &Tensor<2>) -> Result<QActs> {
    let [m, k] = x.dims();
    let v = to_vec(x.clone())?;
    let q = dynamic_params(&v);
    let kp = pad_k(k);
    let mut data = vec![0u8; m * kp];
    let mut row_sums = vec![0i32; m];
    quantize_rows(&v, m, k, kp, q, &mut data, &mut row_sums);
    Ok(QActs {
        data,
        row_sums,
        m,
        q,
    })
}

#[cfg(feature = "fp32-reference")]
fn linear(l: &Linear, x: &Tensor<2>, xq: Option<&QActs>) -> Result<Tensor<2>> {
    match l {
        Linear::F32 { w, bias } => Ok(x.clone().matmul(w.clone()) + bias.clone().unsqueeze()),
        Linear::Quant { w, bias } => {
            let a = xq.context("quantized layer without quantized input")?;
            let row_q = vec![a.q; a.m];
            let rows = QuantizedRows {
                data: &a.data,
                row_sums: &a.row_sums,
                m: a.m,
                row_q: &row_q,
            };
            let mut out = vec![0f32; a.m * w.n];
            // SAFETY: `out` holds `m * n` values; one call covers every panel.
            unsafe { qgemm_panels(&rows, w, Some(bias), out.as_mut_ptr(), 0, w.panels()) };
            Ok(from_vec(out, [a.m, w.n]))
        }
    }
}

// Keep `Flex` referenced so the backend choice is visible at the top of the
// file that depends on it.
#[cfg(feature = "fp32-reference")]
#[allow(dead_code)]
type Backend = Flex;
