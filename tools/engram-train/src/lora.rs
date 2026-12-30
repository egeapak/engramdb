//! Burn 0.22 (`Flex` + `Autodiff`) LoRA training for EngramDB encoders.
//!
//! Architecture:
//! - [`FrozenBase`] holds frozen fp32 base weights loaded from an `.engw`
//!   (non-autodiff `Tensor<D>`, never tracked by the optimizer).
//! - [`LoraAdapters`] (`#[derive(Module)]`) holds ONLY the trainable low-rank
//!   `A: [in, rank]` (Kaiming init) and `B: [rank, out]` (zero init) matrices
//!   with `.autodiff().require_grad()` for the chosen projections (`q,v` default).
//! - Trains with MultipleNegativesRankingLoss (InfoNCE) over in-batch negatives
//!   plus optional explicit hard negatives per training example, AdamW with
//!   gradient-norm clipping, and linear warmup + cosine LR decay.
//! - Folds trained LoRA deltas (`W_merged = W_base + (alpha / r) * (A @ B)^T`)
//!   directly back into `engram_infer::Encoder`, optionally quantizes to `u8`,
//!   and emits a zero-overhead `.engw` file.

use std::fs;
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use burn::grad_clipping::GradientClippingConfig;
use burn::module::{Module, Param};
use burn::optim::{AdamWConfig, GradientsParams};
use burn::tensor::activation::{gelu, log_softmax, relu, softmax};
use burn::tensor::{Device, Int, Tensor, TensorData};
use engram_infer::{Activation, EmbeddingTable, Encoder, Linear, ModelKind, NormKind};
use serde::Deserialize;
use tokenizers::{Tokenizer, TruncationParams, TruncationStrategy};

use crate::ingest::{check_output_writable, write_private_file};

const MAX_TRAIN_TOKENS: usize = 128;

/// Which linear projections inside each transformer layer receive LoRA adapters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoraTargets {
    pub query: bool,
    pub key: bool,
    pub value: bool,
    pub attn_out: bool,
    pub ffn_up: bool,
    pub ffn_down: bool,
}

impl Default for LoraTargets {
    fn default() -> Self {
        Self {
            query: true,
            key: false,
            value: true,
            attn_out: false,
            ffn_up: false,
            ffn_down: false,
        }
    }
}

impl LoraTargets {
    pub fn parse(spec: &str) -> Result<Self> {
        let mut t = Self {
            query: false,
            key: false,
            value: false,
            attn_out: false,
            ffn_up: false,
            ffn_down: false,
        };
        for tok in spec.split(',') {
            match tok.trim().to_ascii_lowercase().as_str() {
                "q" | "query" => t.query = true,
                "k" | "key" => t.key = true,
                "v" | "value" => t.value = true,
                "o" | "ao" | "attn_out" => t.attn_out = true,
                "up" | "ffn_up" => t.ffn_up = true,
                "down" | "ffn_down" => t.ffn_down = true,
                "all" => {
                    t.query = true;
                    t.key = true;
                    t.value = true;
                    t.attn_out = true;
                    t.ffn_up = true;
                    t.ffn_down = true;
                }
                other => bail!("unknown LoRA target '{other}' (expected q,k,v,o,up,down,all)"),
            }
        }
        if !(t.query || t.key || t.value || t.attn_out || t.ffn_up || t.ffn_down) {
            bail!("LoRA targets must enable at least one projection");
        }
        Ok(t)
    }
}

/// Hyperparameters for LoRA training (`engram-train` / `xtask`).
#[derive(Debug, Clone)]
pub struct LoraTrainConfig {
    pub rank: usize,
    pub alpha: f32,
    pub targets: LoraTargets,
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub weight_decay: f32,
    pub temperature: f32,
    pub margin: f32,
    pub warmup_ratio: f32,
    pub max_tokens: usize,
    pub max_hard_negatives: usize,
    pub max_steps: Option<usize>,
    pub quantize_u8: bool,
    pub seed: u64,
    /// Optional path to also save a standalone `.engl` LoRA adapter.
    /// (If the main output path itself ends with `.engl`, only `.engl` is written.)
    pub adapter_out: Option<String>,
}

impl Default for LoraTrainConfig {
    fn default() -> Self {
        Self {
            rank: 8,
            alpha: 16.0,
            targets: LoraTargets::default(),
            epochs: 4,
            batch_size: 16,
            lr: 3e-4,
            weight_decay: 0.01,
            temperature: 0.05,
            margin: 1.0,
            warmup_ratio: 0.1,
            max_tokens: MAX_TRAIN_TOKENS,
            max_hard_negatives: 1,
            max_steps: None,
            quantize_u8: true,
            seed: 42,
            adapter_out: None,
        }
    }
}

/// One JSONL contrastive training example.
#[derive(Debug, Clone, Deserialize)]
pub struct ContrastivePair {
    pub query: String,
    pub positive: String,
    #[serde(default)]
    pub negatives: Vec<String>,
}

// ---------------------------------------------------------------------------
// Frozen base weights (never tracked by optimizer)
// ---------------------------------------------------------------------------

struct FrozenLinear {
    /// `[in_features, out_features]` transposed for direct `x.matmul(weight_t)`.
    weight_t: Tensor<2>,
    bias: Option<Tensor<1>>,
}

struct FrozenNorm {
    gamma: Tensor<1>,
    beta: Option<Tensor<1>>,
}

struct FrozenLayer {
    query: FrozenLinear,
    key: FrozenLinear,
    value: FrozenLinear,
    attn_out: FrozenLinear,
    attn_norm: FrozenNorm,
    ffn_up: FrozenLinear,
    ffn_down: FrozenLinear,
    ffn_norm: FrozenNorm,
    attn_dim: usize,
}

struct FrozenBase {
    hidden_size: usize,
    num_heads: usize,
    norm: NormKind,
    activation: Activation,
    word_emb: Tensor<2>,
    pos_emb: Option<Tensor<2>>,
    type_emb: Option<Tensor<2>>,
    emb_norm: Option<FrozenNorm>,
    layers: Vec<FrozenLayer>,
}

fn emb_table_to_tensor(t: &EmbeddingTable, device: &Device) -> Tensor<2> {
    let f32_t = t.to_f32();
    let EmbeddingTable::F32 { dim, data } = f32_t else {
        unreachable!()
    };
    let rows = data.len() / dim;
    Tensor::from_data(TensorData::new(data, [rows, dim]), device).autodiff()
}

fn linear_to_frozen(l: &Linear, device: &Device) -> FrozenLinear {
    let (w_nt, bias) = l.to_f32_weights();
    let k = l.in_features();
    let n = l.out_features();
    // Transpose `[out, in]` -> `[in, out]` once on load.
    let mut w_t = vec![0.0f32; k * n];
    for r in 0..n {
        for c in 0..k {
            w_t[c * n + r] = w_nt[r * k + c];
        }
    }
    let weight_t = Tensor::from_data(TensorData::new(w_t, [k, n]), device).autodiff();
    let bias = bias.map(|b| Tensor::from_data(TensorData::new(b, [n]), device).autodiff());
    FrozenLinear { weight_t, bias }
}

fn norm_to_frozen(gamma: &[f32], beta: &[f32], device: &Device) -> FrozenNorm {
    let g = Tensor::from_data(TensorData::new(gamma.to_vec(), [gamma.len()]), device).autodiff();
    let b = if beta.is_empty() {
        None
    } else {
        Some(Tensor::from_data(TensorData::new(beta.to_vec(), [beta.len()]), device).autodiff())
    };
    FrozenNorm { gamma: g, beta: b }
}

impl FrozenBase {
    fn from_encoder(enc: &Encoder, device: &Device) -> Self {
        let word_emb = emb_table_to_tensor(&enc.word_embeddings, device);
        let pos_emb = enc
            .position_embeddings
            .as_ref()
            .map(|t| emb_table_to_tensor(t, device));
        let type_emb = enc
            .token_type_embeddings
            .as_ref()
            .map(|t| emb_table_to_tensor(t, device));
        let emb_norm = enc
            .emb_norm
            .as_ref()
            .map(|n| norm_to_frozen(&n.gamma, &n.beta, device));
        let layers = enc
            .layers
            .iter()
            .map(|l| FrozenLayer {
                attn_dim: l.query.out_features(),
                query: linear_to_frozen(&l.query, device),
                key: linear_to_frozen(&l.key, device),
                value: linear_to_frozen(&l.value, device),
                attn_out: linear_to_frozen(&l.attn_out, device),
                attn_norm: norm_to_frozen(&l.attn_norm.gamma, &l.attn_norm.beta, device),
                ffn_up: linear_to_frozen(&l.ffn_up, device),
                ffn_down: linear_to_frozen(&l.ffn_down, device),
                ffn_norm: norm_to_frozen(&l.ffn_norm.gamma, &l.ffn_norm.beta, device),
            })
            .collect();
        Self {
            hidden_size: enc.config.hidden_size,
            num_heads: enc.config.num_heads,
            norm: enc.config.norm,
            activation: enc.config.activation,
            word_emb,
            pos_emb,
            type_emb,
            emb_norm,
            layers,
        }
    }
}

// ---------------------------------------------------------------------------
// Trainable LoRA adapters (Burn Module)
// ---------------------------------------------------------------------------

#[derive(Module, Debug)]
struct LoraPair {
    /// `[in_features, rank]` (Kaiming uniform init)
    a: Param<Tensor<2>>,
    /// `[rank, out_features]` (zero init so step 0 == exact base model)
    b: Param<Tensor<2>>,
}

impl LoraPair {
    fn new(
        in_features: usize,
        out_features: usize,
        rank: usize,
        rng: &mut SimpleRng,
        device: &Device,
    ) -> Self {
        let bound = (6.0f64 / in_features as f64).sqrt() as f32;
        let a_data: Vec<f32> = (0..in_features * rank)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * bound)
            .collect();
        let b_data = vec![0.0f32; rank * out_features];
        Self {
            a: Param::from_tensor(
                Tensor::from_data(TensorData::new(a_data, [in_features, rank]), device)
                    .autodiff()
                    .require_grad(),
            ),
            b: Param::from_tensor(
                Tensor::from_data(TensorData::new(b_data, [rank, out_features]), device)
                    .autodiff()
                    .require_grad(),
            ),
        }
    }

    /// Computes `scale * (x @ A) @ B` for `[batch, seq, in_features]`.
    fn delta_3d(&self, x: Tensor<3>, scale: f32) -> Tensor<3> {
        let [b, s, k] = x.dims();
        let out_n = self.b.val().dims()[1];
        let x2 = x.reshape([b * s, k]);
        let d2 = x2
            .matmul(self.a.val())
            .matmul(self.b.val())
            .mul_scalar(scale);
        d2.reshape([b, s, out_n])
    }

    /// Computes the merged delta `[out_features, in_features]` (`(A @ B)^T * scale`)
    /// matching `engram_infer::Linear`'s `[out, in]` layout.
    fn merged_delta_nt(&self, scale: f32) -> Vec<f32> {
        let ab_t = self
            .a
            .val()
            .matmul(self.b.val())
            .mul_scalar(scale)
            .transpose();
        ab_t.into_data()
            .try_into_vec::<f32>()
            .expect("read LoRA delta as f32")
    }
}

#[derive(Module, Debug)]
struct LayerLora {
    query: Option<LoraPair>,
    key: Option<LoraPair>,
    value: Option<LoraPair>,
    attn_out: Option<LoraPair>,
    ffn_up: Option<LoraPair>,
    ffn_down: Option<LoraPair>,
}

#[derive(Module, Debug)]
struct LoraAdapters {
    layers: Vec<LayerLora>,
    scale: f32,
}

impl LoraAdapters {
    fn new(
        enc: &Encoder,
        rank: usize,
        alpha: f32,
        targets: LoraTargets,
        seed: u64,
        device: &Device,
    ) -> Self {
        assert!(rank >= 1, "LoRA rank must be >= 1");
        let mut rng = SimpleRng::new(seed);
        let layers = enc
            .layers
            .iter()
            .map(|l| LayerLora {
                query: targets.query.then(|| {
                    LoraPair::new(
                        l.query.in_features(),
                        l.query.out_features(),
                        rank,
                        &mut rng,
                        device,
                    )
                }),
                key: targets.key.then(|| {
                    LoraPair::new(
                        l.key.in_features(),
                        l.key.out_features(),
                        rank,
                        &mut rng,
                        device,
                    )
                }),
                value: targets.value.then(|| {
                    LoraPair::new(
                        l.value.in_features(),
                        l.value.out_features(),
                        rank,
                        &mut rng,
                        device,
                    )
                }),
                attn_out: targets.attn_out.then(|| {
                    LoraPair::new(
                        l.attn_out.in_features(),
                        l.attn_out.out_features(),
                        rank,
                        &mut rng,
                        device,
                    )
                }),
                ffn_up: targets.ffn_up.then(|| {
                    LoraPair::new(
                        l.ffn_up.in_features(),
                        l.ffn_up.out_features(),
                        rank,
                        &mut rng,
                        device,
                    )
                }),
                ffn_down: targets.ffn_down.then(|| {
                    LoraPair::new(
                        l.ffn_down.in_features(),
                        l.ffn_down.out_features(),
                        rank,
                        &mut rng,
                        device,
                    )
                }),
            })
            .collect();
        Self {
            layers,
            scale: alpha / rank as f32,
        }
    }

    fn trainable_param_count(&self) -> usize {
        let count_pair = |p: &Option<LoraPair>| -> usize {
            p.as_ref().map_or(0, |lp| {
                let [k, r] = lp.a.val().dims();
                let [_, n] = lp.b.val().dims();
                k * r + r * n
            })
        };
        self.layers
            .iter()
            .map(|l| {
                count_pair(&l.query)
                    + count_pair(&l.key)
                    + count_pair(&l.value)
                    + count_pair(&l.attn_out)
                    + count_pair(&l.ffn_up)
                    + count_pair(&l.ffn_down)
            })
            .sum()
    }

    /// Merges trained LoRA adapters into `base`, leaving untouched tensors
    /// bit-identical when `quantize_u8` is true (only targeted projections are
    /// dequantized, updated in fp32, and re-quantized).
    fn merge_into(&self, base: &Encoder, quantize_u8: bool) -> Encoder {
        let mut merged = if quantize_u8 {
            base.clone()
        } else {
            base.to_f32()
        };
        let scale = self.scale;
        for (layer, lora) in merged.layers.iter_mut().zip(self.layers.iter()) {
            merge_linear(&mut layer.query, &lora.query, scale, quantize_u8);
            merge_linear(&mut layer.key, &lora.key, scale, quantize_u8);
            merge_linear(&mut layer.value, &lora.value, scale, quantize_u8);
            merge_linear(&mut layer.attn_out, &lora.attn_out, scale, quantize_u8);
            merge_linear(&mut layer.ffn_up, &lora.ffn_up, scale, quantize_u8);
            merge_linear(&mut layer.ffn_down, &lora.ffn_down, scale, quantize_u8);
        }
        if quantize_u8 {
            // Quantize any remaining fp32 tensors (e.g. if base was fp32); already-u8
            // tensors are cloned untouched by `quantize_u8()`.
            merged.quantize_u8()
        } else {
            merged
        }
    }

    /// Exports trained LoRA adapters as a standalone [`engram_infer::LoraAdapter`]
    /// (`.engl`) that can be applied to the base `.engw` at load time.
    fn to_engl(
        &self,
        base: &Encoder,
        rank: usize,
        alpha: f32,
        base_bytes: &[u8],
        head_overrides: Vec<engram_infer::HeadOverride>,
    ) -> engram_infer::LoraAdapter {
        use sha2::{Digest, Sha256};

        let digest = Sha256::digest(base_bytes);
        let mut base_sha256 = [0u8; 32];
        base_sha256.copy_from_slice(&digest);

        let mut entries = Vec::new();
        for (layer_idx, lora) in self.layers.iter().enumerate() {
            let pairs: [(engram_infer::LoraProj, &Option<LoraPair>); 6] = [
                (engram_infer::LoraProj::Query, &lora.query),
                (engram_infer::LoraProj::Key, &lora.key),
                (engram_infer::LoraProj::Value, &lora.value),
                (engram_infer::LoraProj::AttnOut, &lora.attn_out),
                (engram_infer::LoraProj::FfnUp, &lora.ffn_up),
                (engram_infer::LoraProj::FfnDown, &lora.ffn_down),
            ];
            for (proj, maybe_pair) in pairs {
                let Some(lp) = maybe_pair else { continue };
                let [in_features, r] = lp.a.val().dims();
                let [_, out_features] = lp.b.val().dims();
                debug_assert_eq!(r, rank);
                // Burn stores A=[in, r], B=[r, out] so delta_nt = (A@B)^T = B^T @ A^T.
                // `.engl` stores a=[r, in] (= A^T) and b=[out, r] (= B^T).
                let a =
                    lp.a.val()
                        .transpose()
                        .into_data()
                        .try_into_vec::<f32>()
                        .expect("read LoRA A^T as f32");
                let b =
                    lp.b.val()
                        .transpose()
                        .into_data()
                        .try_into_vec::<f32>()
                        .expect("read LoRA B^T as f32");
                entries.push(engram_infer::LoraEntry {
                    layer_idx,
                    proj,
                    rank,
                    in_features,
                    out_features,
                    alpha,
                    a,
                    b,
                });
            }
        }
        engram_infer::LoraAdapter {
            num_layers: base.layers.len(),
            hidden_size: base.config.hidden_size,
            base_sha256,
            entries,
            head_overrides,
        }
    }
}

/// Returns `true` if `path` has a `.engl` extension (case-insensitive).
pub fn is_engl_path(path: &std::path::Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("engl"))
}

/// Fails before any work when an output of this run cannot be written.
fn check_outputs(out_path: &str, cfg: &LoraTrainConfig) -> Result<()> {
    for path in std::iter::once(out_path).chain(cfg.adapter_out.as_deref()) {
        check_output_writable(std::path::Path::new(path))
            .with_context(|| format!("output {path}"))?;
    }
    Ok(())
}

fn write_engl_file(
    path: &str,
    adapter: &engram_infer::LoraAdapter,
    t_start: Instant,
) -> Result<()> {
    let bytes = adapter.to_bytes().context("serialize .engl adapter")?;
    let _ = engram_infer::LoraAdapter::from_bytes(&bytes).context("verify .engl adapter")?;
    write_private_file(std::path::Path::new(path), &bytes)
        .with_context(|| format!("write {path}"))?;
    println!(
        "Saved standalone LoRA adapter -> {path} ({:.1} KiB, entries={}, total {:.1}s)",
        bytes.len() as f64 / 1024.0,
        adapter.entries.len(),
        t_start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn warmup_steps_for(total_steps: usize, warmup_ratio: f32) -> usize {
    let ratio = warmup_ratio.clamp(0.0, 0.5);
    if ratio == 0.0 {
        return 0;
    }
    ((total_steps as f32 * ratio).round() as usize)
        .max(1)
        .min(total_steps.max(1))
}

fn merge_linear(dst: &mut Linear, lora: &Option<LoraPair>, scale: f32, quantize_u8: bool) {
    let Some(lp) = lora else {
        return;
    };
    let delta = lp.merged_delta_nt(scale);
    let mut f32_lin = dst.to_f32();
    let Linear::F32 { weight_nt, .. } = &mut f32_lin else {
        unreachable!("to_f32 always produces Linear::F32");
    };
    assert_eq!(
        weight_nt.len(),
        delta.len(),
        "LoRA delta len mismatch during merge"
    );
    for (w, d) in weight_nt.iter_mut().zip(delta.iter()) {
        *w += *d;
    }
    *dst = if quantize_u8 {
        f32_lin.quantize_u8()
    } else {
        f32_lin
    };
}

// ---------------------------------------------------------------------------
// Forward pass (batched with attention mask + masked mean-pool L2)
// ---------------------------------------------------------------------------

fn linear_3d(x: Tensor<3>, base: &FrozenLinear, lora: &Option<LoraPair>, scale: f32) -> Tensor<3> {
    let [b, s, k] = x.dims();
    let n = base.weight_t.dims()[1];
    let y2 = x.clone().reshape([b * s, k]).matmul(base.weight_t.clone());
    let mut y = y2.reshape([b, s, n]);
    if let Some(bias) = &base.bias {
        y = y + bias.clone().unsqueeze_dims(&[0, 1]);
    }
    if let Some(lp) = lora {
        y = y + lp.delta_3d(x, scale);
    }
    y
}

fn apply_norm_3d(x: Tensor<3>, w: &FrozenNorm, kind: NormKind) -> Tensor<3> {
    match kind {
        NormKind::LayerNorm { eps } => {
            let mean = x.clone().mean_dim(2);
            let centered = x - mean;
            let var = centered.clone().powf_scalar(2.0).mean_dim(2);
            let inv_std = (var + eps).sqrt().recip();
            let norm = centered * inv_std;
            let scaled = norm * w.gamma.clone().unsqueeze_dims(&[0, 1]);
            if let Some(beta) = &w.beta {
                scaled + beta.clone().unsqueeze_dims(&[0, 1])
            } else {
                scaled
            }
        }
        NormKind::RmsNorm { eps } => {
            let ms = x.clone().powf_scalar(2.0).mean_dim(2);
            let inv_rms = (ms + eps).sqrt().recip();
            (x * inv_rms) * w.gamma.clone().unsqueeze_dims(&[0, 1])
        }
    }
}

/// Runs the transformer backbone on a padded batch of `[batch, seq]` token IDs
/// and returns `(hidden_states [batch, seq, H], mask_vals, batch, seq)`.
fn encode_hidden_batch(
    base: &FrozenBase,
    adapters: &LoraAdapters,
    token_ids: &[Vec<usize>],
    type_ids: &[Vec<usize>],
    device: &Device,
) -> (Tensor<3>, Vec<f32>, usize, usize) {
    let batch = token_ids.len();
    let seq = token_ids.iter().map(Vec::len).max().unwrap_or(1).max(1);
    let h = base.hidden_size;

    let mut flat_ids = vec![0i64; batch * seq];
    let mut flat_types = vec![0i64; batch * seq];
    let mut mask_vals = vec![0.0f32; batch * seq];
    let mut attn_mask_vals = vec![-1e9f32; batch * seq];

    for (bi, (ids, tys)) in token_ids.iter().zip(type_ids.iter()).enumerate() {
        for (si, (&id, &ty)) in ids.iter().zip(tys.iter()).enumerate() {
            flat_ids[bi * seq + si] = id as i64;
            flat_types[bi * seq + si] = ty as i64;
            mask_vals[bi * seq + si] = 1.0;
            attn_mask_vals[bi * seq + si] = 0.0;
        }
    }

    let ids_t: Tensor<1, Int> = Tensor::from_data(TensorData::new(flat_ids, [batch * seq]), device);
    let mut x = base
        .word_emb
        .clone()
        .select(0, ids_t)
        .reshape([batch, seq, h]);

    if let Some(te) = &base.type_emb {
        let tys_t: Tensor<1, Int> =
            Tensor::from_data(TensorData::new(flat_types, [batch * seq]), device);
        let t_emb = te.clone().select(0, tys_t).reshape([batch, seq, h]);
        x = x + t_emb;
    }
    if let Some(pe) = &base.pos_emb {
        let pos_ids: Vec<i64> = (0..seq as i64).collect();
        let pos_t: Tensor<1, Int> = Tensor::from_data(TensorData::new(pos_ids, [seq]), device);
        let p_emb = pe.clone().select(0, pos_t).reshape([1, seq, h]);
        x = x + p_emb;
    }
    if let Some(en) = &base.emb_norm {
        x = apply_norm_3d(x, en, base.norm);
    }

    // Additive key padding mask `[batch, 1, 1, seq]` (0 for real, -1e9 for pad).
    let key_pad_bias: Tensor<4> =
        Tensor::from_data(TensorData::new(attn_mask_vals, [batch, 1, 1, seq]), device).autodiff();

    let heads = base.num_heads;
    let scale = adapters.scale;

    for (layer, lora) in base.layers.iter().zip(adapters.layers.iter()) {
        let head_dim = layer.attn_dim / heads;
        let q = linear_3d(x.clone(), &layer.query, &lora.query, scale)
            .reshape([batch, seq, heads, head_dim])
            .swap_dims(1, 2);
        let k = linear_3d(x.clone(), &layer.key, &lora.key, scale)
            .reshape([batch, seq, heads, head_dim])
            .swap_dims(1, 2);
        let v = linear_3d(x.clone(), &layer.value, &lora.value, scale)
            .reshape([batch, seq, heads, head_dim])
            .swap_dims(1, 2);

        let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
        let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar(inv_sqrt_d) + key_pad_bias.clone();
        let probs = softmax(scores, 3);
        let ctx = probs
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([batch, seq, layer.attn_dim]);

        let attn_o = linear_3d(ctx, &layer.attn_out, &lora.attn_out, scale);
        let x2 = apply_norm_3d(attn_o + x, &layer.attn_norm, base.norm);

        let up = linear_3d(x2.clone(), &layer.ffn_up, &lora.ffn_up, scale);
        let act = match base.activation {
            Activation::Gelu => gelu(up),
            Activation::Relu => relu(up),
            // The `run_train*` functions accept `ModelKind::Bert` only.
            Activation::GeGlu => unreachable!("training a gated feed-forward is not supported"),
        };
        let dn = linear_3d(act, &layer.ffn_down, &lora.ffn_down, scale);
        x = apply_norm_3d(dn + x2, &layer.ffn_norm, base.norm);
    }

    // Returns `[batch, seq, hidden]` + `mask_vals`.
    (x, mask_vals, batch, seq)
}

/// Encodes a padded batch of `[batch, seq]` token IDs with `[batch, seq]`
/// binary mask (`1.0` real token, `0.0` pad) into L2-normalized `[batch, H]`.
fn encode_batch(
    base: &FrozenBase,
    adapters: &LoraAdapters,
    token_ids: &[Vec<usize>],
    type_ids: &[Vec<usize>],
    device: &Device,
) -> Tensor<2> {
    let (x, mask_vals, batch, seq) =
        encode_hidden_batch(base, adapters, token_ids, type_ids, device);
    // Masked mean pool + L2 normalize -> `[batch, hidden]`.
    let mask_t: Tensor<3> =
        Tensor::from_data(TensorData::new(mask_vals, [batch, seq, 1]), device).autodiff();
    let summed = (x * mask_t.clone()).sum_dim(1).squeeze_dim::<2>(1);
    let counts = mask_t.sum_dim(1).squeeze_dim::<2>(1).clamp_min(1.0);
    let pooled = summed / counts;
    let norm = pooled
        .clone()
        .powf_scalar(2.0)
        .sum_dim(1)
        .sqrt()
        .clamp_min(1e-12);
    pooled / norm
}

/// Encodes a padded batch of token-pair sequences and applies `[CLS]` ->
/// optional `tanh(pooler)` -> `classifier` to return `[batch, num_labels]` logits.
fn encode_cls_logits(
    base: &FrozenBase,
    adapters: &LoraAdapters,
    pooler: Option<&FrozenLinear>,
    classifier: &FrozenLinear,
    token_ids: &[Vec<usize>],
    type_ids: &[Vec<usize>],
    device: &Device,
) -> Tensor<2> {
    let (x, _mask, batch, _seq) = encode_hidden_batch(base, adapters, token_ids, type_ids, device);
    let h = base.hidden_size;
    // Slice `[CLS]` token at position 0 -> `[batch, hidden]`.
    let cls = x.slice([0..batch, 0..1, 0..h]).reshape([batch, h]);
    let feat = if let Some(p) = pooler {
        let mut out = cls.matmul(p.weight_t.clone());
        if let Some(b) = &p.bias {
            out = out + b.clone().unsqueeze_dim::<2>(0);
        }
        out.tanh()
    } else {
        cls
    };
    let mut logits = feat.matmul(classifier.weight_t.clone());
    if let Some(b) = &classifier.bias {
        logits = logits + b.clone().unsqueeze_dim::<2>(0);
    }
    logits
}

/// MultipleNegativesRankingLoss (InfoNCE):
/// `q_emb`: `[B, D]`, `cand_emb`: `[B + M, D]` where `cand_emb[i]` is the
/// positive for `q_emb[i]` and all other rows (in-batch + explicit hard
/// negatives) are negatives.
fn info_nce_loss(
    q_emb: Tensor<2>,
    cand_emb: Tensor<2>,
    temperature: f32,
    device: &Device,
) -> Tensor<1> {
    let b = q_emb.dims()[0];
    let logits = q_emb
        .matmul(cand_emb.transpose())
        .mul_scalar(1.0 / temperature);
    let log_probs = log_softmax(logits, 1);
    let targets: Tensor<2, Int> = Tensor::from_data(
        TensorData::new((0..b as i64).collect::<Vec<_>>(), [b, 1]),
        device,
    );
    let pos_log_probs = log_probs.gather(1, targets);
    pos_log_probs.mean().neg()
}

// ---------------------------------------------------------------------------
// Training entrypoint (`cargo xtask lora-train`)
// ---------------------------------------------------------------------------

struct TokenizedPair {
    q_ids: Vec<usize>,
    q_types: Vec<usize>,
    p_ids: Vec<usize>,
    p_types: Vec<usize>,
    neg_ids: Vec<Vec<usize>>,
    neg_types: Vec<Vec<usize>>,
}

fn tokenize_no_pad(tok: &Tokenizer, text: &str) -> Result<(Vec<usize>, Vec<usize>)> {
    let enc = tok
        .encode(text, true)
        .map_err(|e| anyhow!("tokenize failed: {e}"))?;
    let mut ids = Vec::with_capacity(enc.len());
    let mut types = Vec::with_capacity(enc.len());
    for ((&id, &ty), &m) in enc
        .get_ids()
        .iter()
        .zip(enc.get_type_ids().iter())
        .zip(enc.get_attention_mask().iter())
    {
        if m != 0 {
            ids.push(id as usize);
            types.push(ty as usize);
        }
    }
    if ids.is_empty() {
        ids.push(0);
        types.push(0);
    }
    Ok((ids, types))
}

pub fn run_train(
    base_engw_path: &str,
    tokenizer_path: &str,
    data_jsonl_path: &str,
    out_engw_path: &str,
    cfg: &LoraTrainConfig,
) -> Result<()> {
    let t_start = Instant::now();
    check_outputs(out_engw_path, cfg)?;
    let base_bytes = fs::read(base_engw_path).with_context(|| format!("read {base_engw_path}"))?;
    let hdr = engram_infer::EngwReader::parse(&base_bytes)
        .context("parse base .engw header")?
        .header();
    if hdr.model_kind != ModelKind::Bert {
        bail!(
            "lora-train currently supports ModelKind::Bert encoders (got {:?})",
            hdr.model_kind
        );
    }
    let base_enc = Encoder::from_engw(&base_bytes).context("load base .engw")?;
    let vocab_size = base_enc.word_embeddings.rows();
    let type_rows = base_enc.token_type_embeddings.as_ref().map(|t| t.rows());
    let max_len = base_enc
        .position_embeddings
        .as_ref()
        .map_or(cfg.max_tokens, |p| cfg.max_tokens.min(p.rows()));

    let mut tok = Tokenizer::from_file(tokenizer_path)
        .map_err(|e| anyhow!("load tokenizer {tokenizer_path}: {e}"))?;
    tok.with_padding(None);
    tok.with_truncation(Some(TruncationParams {
        max_length: max_len,
        strategy: TruncationStrategy::LongestFirst,
        ..Default::default()
    }))
    .map_err(|e| anyhow!("configure truncation: {e}"))?;

    let validate_seq = |ids: &[usize], types: &[usize]| -> Result<()> {
        for &id in ids {
            if id >= vocab_size {
                bail!("token id {id} exceeds model vocab size {vocab_size}");
            }
        }
        if let Some(tr) = type_rows {
            for &ty in types {
                if ty >= tr {
                    bail!("token type id {ty} exceeds token_type_embeddings rows {tr}");
                }
            }
        }
        Ok(())
    };

    let raw_jsonl =
        fs::read_to_string(data_jsonl_path).with_context(|| format!("read {data_jsonl_path}"))?;
    let mut dataset = Vec::new();
    let mut any_explicit_negatives = false;
    for (line_no, line) in raw_jsonl.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let pair: ContrastivePair = serde_json::from_str(trimmed)
            .with_context(|| format!("parse JSONL line {}", line_no + 1))?;
        let (q_ids, q_types) = tokenize_no_pad(&tok, &pair.query)?;
        validate_seq(&q_ids, &q_types)?;
        let (p_ids, p_types) = tokenize_no_pad(&tok, &pair.positive)?;
        validate_seq(&p_ids, &p_types)?;
        let mut neg_ids = Vec::with_capacity(pair.negatives.len());
        let mut neg_types = Vec::with_capacity(pair.negatives.len());
        for neg in &pair.negatives {
            let (ni, nt) = tokenize_no_pad(&tok, neg)?;
            validate_seq(&ni, &nt)?;
            neg_ids.push(ni);
            neg_types.push(nt);
            any_explicit_negatives = true;
        }
        dataset.push(TokenizedPair {
            q_ids,
            q_types,
            p_ids,
            p_types,
            neg_ids,
            neg_types,
        });
    }
    if dataset.is_empty() {
        bail!("training dataset {data_jsonl_path} is empty");
    }
    if cfg.batch_size == 1 && !any_explicit_negatives {
        bail!("InfoNCE requires --batch-size >= 2 or explicit `negatives` in dataset");
    }

    let device = Device::default();
    let frozen = FrozenBase::from_encoder(&base_enc, &device);
    let mut adapters = LoraAdapters::new(
        &base_enc,
        cfg.rank,
        cfg.alpha,
        cfg.targets,
        cfg.seed,
        &device,
    );
    let trainable = adapters.trainable_param_count();
    println!(
        "LoRA training on Burn Flex+Autodiff: {}L H={}, rank={}, alpha={}, trainable_params={}, pairs={}, epochs={}, bs={}, max_len={}",
        base_enc.layers.len(),
        base_enc.config.hidden_size,
        cfg.rank,
        cfg.alpha,
        trainable,
        dataset.len(),
        cfg.epochs,
        cfg.batch_size,
        max_len
    );

    let mut optim = AdamWConfig::new()
        .with_weight_decay(cfg.weight_decay)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
        .init();

    if cfg.max_steps == Some(0) {
        bail!("max_steps must be >= 1 when specified");
    }
    if cfg.batch_size == 1
        && (cfg.max_hard_negatives == 0 || !dataset.iter().any(|d| !d.neg_ids.is_empty()))
    {
        bail!("InfoNCE requires >= 2 candidates per batch (use --batch-size >= 2 or provide negatives with --max-hard-negatives >= 1)");
    }
    let steps_per_epoch = dataset.len().div_ceil(cfg.batch_size);
    let uncapped_steps = (cfg.epochs * steps_per_epoch).max(1);
    let total_steps = cfg
        .max_steps
        .map_or(uncapped_steps, |m| uncapped_steps.min(m).max(1));
    let warmup_steps = warmup_steps_for(total_steps, cfg.warmup_ratio);
    let mut rng = SimpleRng::new(cfg.seed ^ 0x9e37_79b9_7f4a_7c15);
    let mut order: Vec<usize> = (0..dataset.len()).collect();
    let mut global_step = 0usize;

    for epoch in 0..cfg.epochs {
        if cfg.max_steps.is_some_and(|m| global_step >= m) {
            break;
        }
        // Fisher-Yates shuffle each epoch.
        for i in (1..order.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }
        let mut epoch_loss = 0.0f64;
        let mut epoch_batches = 0usize;
        let t_ep = Instant::now();

        for chunk in order.chunks(cfg.batch_size) {
            if cfg.max_steps.is_some_and(|m| global_step >= m) {
                break;
            }
            let mut q_ids = Vec::with_capacity(chunk.len());
            let mut q_types = Vec::with_capacity(chunk.len());
            let mut cand_ids = Vec::with_capacity(chunk.len() * (1 + cfg.max_hard_negatives));
            let mut cand_types = Vec::with_capacity(chunk.len() * (1 + cfg.max_hard_negatives));
            for &idx in chunk {
                q_ids.push(dataset[idx].q_ids.clone());
                q_types.push(dataset[idx].q_types.clone());
                cand_ids.push(dataset[idx].p_ids.clone());
                cand_types.push(dataset[idx].p_types.clone());
            }
            if cfg.max_hard_negatives > 0 {
                for &idx in chunk {
                    let n_avail = dataset[idx].neg_ids.len();
                    if n_avail == 0 {
                        continue;
                    }
                    let take = cfg.max_hard_negatives.min(n_avail);
                    let start = (rng.next_u64() as usize) % n_avail;
                    for k in 0..take {
                        let pick = (start + k) % n_avail;
                        cand_ids.push(dataset[idx].neg_ids[pick].clone());
                        cand_types.push(dataset[idx].neg_types[pick].clone());
                    }
                }
            }
            // Skip degenerate 1-candidate trailing batches (InfoNCE loss == 0).
            if cand_ids.len() < 2 {
                continue;
            }

            let q_emb = encode_batch(&frozen, &adapters, &q_ids, &q_types, &device);
            let c_emb = encode_batch(&frozen, &adapters, &cand_ids, &cand_types, &device);
            let loss = info_nce_loss(q_emb, c_emb, cfg.temperature, &device);
            let loss_val = loss
                .clone()
                .into_data()
                .try_into_vec::<f32>()
                .expect("read loss")[0] as f64;
            epoch_loss += loss_val;
            epoch_batches += 1;

            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &adapters);
            let lr = cosine_lr(cfg.lr, global_step, warmup_steps, total_steps);
            adapters = optim.step(lr, adapters, grads);
            global_step += 1;
            if global_step.is_multiple_of(10) || global_step == total_steps {
                println!(
                    "    step {global_step}/{total_steps}: loss={loss_val:.4} avg={:.4} lr={lr:.2e} ({:.1}s)",
                    epoch_loss / epoch_batches.max(1) as f64,
                    t_ep.elapsed().as_secs_f64()
                );
            }
        }

        if epoch_batches > 0 {
            println!(
                "  epoch {}/{}: avg_loss={:.4} ({:.1}s)",
                epoch + 1,
                cfg.epochs,
                epoch_loss / epoch_batches as f64,
                t_ep.elapsed().as_secs_f64()
            );
        }
    }

    if is_engl_path(std::path::Path::new(out_engw_path)) {
        let engl = adapters.to_engl(&base_enc, cfg.rank, cfg.alpha, &base_bytes, vec![]);
        write_engl_file(out_engw_path, &engl, t_start)?;
        if let Some(ref adapter_path) = cfg.adapter_out {
            if adapter_path != out_engw_path {
                write_engl_file(adapter_path, &engl, t_start)?;
            }
        }
        return Ok(());
    }

    if let Some(ref adapter_path) = cfg.adapter_out {
        let engl = adapters.to_engl(&base_enc, cfg.rank, cfg.alpha, &base_bytes, vec![]);
        write_engl_file(adapter_path, &engl, t_start)?;
    }

    // Merge LoRA weights directly into base Encoder -> zero runtime overhead .engw.
    let merged = adapters.merge_into(&base_enc, cfg.quantize_u8);
    let out_bytes = merged.to_engw(hdr.model_kind);
    // Round-trip verify before writing.
    let _ = Encoder::from_engw(&out_bytes).context("verify merged .engw")?;
    write_private_file(std::path::Path::new(out_engw_path), &out_bytes)
        .with_context(|| format!("write {out_engw_path}"))?;
    println!(
        "Saved merged LoRA model -> {out_engw_path} ({:.2} MiB, quantize_u8={}, total {:.1}s)",
        out_bytes.len() as f64 / (1024.0 * 1024.0),
        cfg.quantize_u8,
        t_start.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Pairwise margin-ranking (`softplus(1.0 - (s_pos - s_neg))`) LoRA training for 1-logit
/// [`engram_infer::CrossEncoder`] rerankers (e.g. `ms-marco-MiniLM-L-6-v2`), merging adapters
/// back into a zero-overhead `.engw`.
pub fn run_train_rerank(
    base_engw_path: &str,
    tokenizer_path: &str,
    data_jsonl_path: &str,
    out_engw_path: &str,
    cfg: &LoraTrainConfig,
) -> Result<()> {
    let t_start = Instant::now();
    check_outputs(out_engw_path, cfg)?;
    let base_bytes = fs::read(base_engw_path).with_context(|| format!("read {base_engw_path}"))?;
    let hdr = engram_infer::EngwReader::parse(&base_bytes)
        .context("parse base reranker .engw header")?
        .header();
    if hdr.model_kind != ModelKind::Bert {
        bail!(
            "lora-rerank currently supports ModelKind::Bert cross-encoders (got {:?})",
            hdr.model_kind
        );
    }
    let base_ce =
        engram_infer::CrossEncoder::from_engw(&base_bytes).context("load base reranker .engw")?;
    if base_ce.head.num_labels != 1 {
        bail!(
            "lora-rerank expects 1-logit reranker, got num_labels={}",
            base_ce.head.num_labels
        );
    }
    let vocab_size = base_ce.encoder.word_embeddings.rows();
    let type_rows = base_ce
        .encoder
        .token_type_embeddings
        .as_ref()
        .map(|t| t.rows());
    let pos_rows = base_ce
        .encoder
        .position_embeddings
        .as_ref()
        .map(|p| p.rows());
    let max_len = pos_rows.map_or(cfg.max_tokens, |pr| cfg.max_tokens.min(pr));

    let mut tok = Tokenizer::from_file(tokenizer_path)
        .map_err(|e| anyhow!("load tokenizer {tokenizer_path}: {e}"))?;
    tok.with_padding(None);
    tok.with_truncation(Some(TruncationParams {
        max_length: max_len,
        strategy: TruncationStrategy::LongestFirst,
        ..Default::default()
    }))
    .map_err(|e| anyhow!("configure truncation: {e}"))?;

    let encode_pair = |q: &str, d: &str| -> Result<(Vec<usize>, Vec<usize>)> {
        let enc = tok
            .encode((q, d), true)
            .map_err(|e| anyhow!("tokenize pair failed: {e}"))?;
        let mut ids = Vec::with_capacity(enc.len());
        let mut types = Vec::with_capacity(enc.len());
        for ((&id, &ty), &m) in enc
            .get_ids()
            .iter()
            .zip(enc.get_type_ids().iter())
            .zip(enc.get_attention_mask().iter())
        {
            if m != 0 {
                let uid = id as usize;
                let uty = ty as usize;
                if uid >= vocab_size {
                    bail!("token id {uid} exceeds vocab size {vocab_size}");
                }
                if let Some(tr) = type_rows {
                    if uty >= tr {
                        bail!("token type id {uty} exceeds token_type_embeddings rows {tr}");
                    }
                }
                ids.push(uid);
                types.push(uty);
            }
        }
        if ids.is_empty() {
            ids.push(0);
            types.push(0);
        }
        if let Some(pr) = pos_rows {
            if ids.len() > pr {
                bail!(
                    "tokenized rerank seq len {} exceeds position_embeddings rows {pr}",
                    ids.len()
                );
            }
        }
        Ok((ids, types))
    };

    let raw_jsonl =
        fs::read_to_string(data_jsonl_path).with_context(|| format!("read {data_jsonl_path}"))?;
    // Pairwise ranking triples: `(pos_ids, pos_types, neg_ids, neg_types)` for each `(q, pos, neg)`.
    type RerankTriple = (Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>);
    let mut triples: Vec<RerankTriple> = Vec::new();
    for (line_no, line) in raw_jsonl.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let pair: ContrastivePair = serde_json::from_str(trimmed)
            .with_context(|| format!("parse JSONL line {}", line_no + 1))?;
        if pair.negatives.is_empty() {
            continue;
        }
        let (pi, pt) = encode_pair(&pair.query, &pair.positive)?;
        for neg in &pair.negatives {
            let (ni, nt) = encode_pair(&pair.query, neg)?;
            triples.push((pi.clone(), pt.clone(), ni, nt));
        }
    }
    if triples.is_empty() {
        bail!(
            "rerank training dataset {data_jsonl_path} requires at least one (query, positive, negative) triple"
        );
    }

    let device = Device::default();
    let frozen = FrozenBase::from_encoder(&base_ce.encoder, &device);
    let frozen_pooler = base_ce
        .head
        .pooler
        .as_ref()
        .map(|p| linear_to_frozen(p, &device));
    let frozen_cls = linear_to_frozen(&base_ce.head.classifier, &device);
    let mut adapters = LoraAdapters::new(
        &base_ce.encoder,
        cfg.rank,
        cfg.alpha,
        cfg.targets,
        cfg.seed,
        &device,
    );
    let margin = cfg.margin;
    // Each triple runs 2 sequences (pos + neg), so halve batch_size for triple count to keep memory bounded.
    let triples_per_batch = (cfg.batch_size / 2).max(1);
    println!(
        "Reranker Pairwise-Margin LoRA on Burn Flex+Autodiff: {}L H={}, rank={}, alpha={}, trainable_params={}, triples={}, margin={:.2}, epochs={}, triples_bs={}, max_len={}",
        base_ce.encoder.layers.len(),
        base_ce.encoder.config.hidden_size,
        cfg.rank,
        cfg.alpha,
        adapters.trainable_param_count(),
        triples.len(),
        margin,
        cfg.epochs,
        triples_per_batch,
        max_len
    );

    let mut optim = AdamWConfig::new()
        .with_weight_decay(cfg.weight_decay)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
        .init();

    if cfg.max_steps == Some(0) {
        bail!("max_steps must be >= 1 when specified");
    }
    let steps_per_epoch = triples.len().div_ceil(triples_per_batch);
    let uncapped_steps = (cfg.epochs * steps_per_epoch).max(1);
    let total_steps = cfg
        .max_steps
        .map_or(uncapped_steps, |m| uncapped_steps.min(m).max(1));
    let warmup_steps = warmup_steps_for(total_steps, cfg.warmup_ratio);
    let mut rng = SimpleRng::new(cfg.seed ^ 0x517c_c1b7_2722_0a95);
    let mut order: Vec<usize> = (0..triples.len()).collect();
    let mut global_step = 0usize;

    for epoch in 0..cfg.epochs {
        if cfg.max_steps.is_some_and(|m| global_step >= m) {
            break;
        }
        for i in (1..order.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }
        let mut epoch_loss = 0.0f64;
        let mut epoch_batches = 0usize;
        let t_ep = Instant::now();

        for chunk in order.chunks(triples_per_batch) {
            if cfg.max_steps.is_some_and(|m| global_step >= m) {
                break;
            }
            let b = chunk.len();
            let mut batch_ids = Vec::with_capacity(2 * b);
            let mut batch_types = Vec::with_capacity(2 * b);
            for &idx in chunk {
                batch_ids.push(triples[idx].0.clone());
                batch_types.push(triples[idx].1.clone());
            }
            for &idx in chunk {
                batch_ids.push(triples[idx].2.clone());
                batch_types.push(triples[idx].3.clone());
            }
            let logits = encode_cls_logits(
                &frozen,
                &adapters,
                frozen_pooler.as_ref(),
                &frozen_cls,
                &batch_ids,
                &batch_types,
                &device,
            )
            .squeeze_dim::<1>(1);
            #[allow(clippy::single_range_in_vec_init)]
            let s_pos = logits.clone().slice([0..b]);
            #[allow(clippy::single_range_in_vec_init)]
            let s_neg = logits.slice([b..2 * b]);
            // Offset-invariant pairwise margin ranking loss: softplus(margin - (s_pos - s_neg)).
            let x = (s_neg - s_pos).add_scalar(margin);
            let abs_x = x.clone().abs();
            let loss = (x.clamp_min(0.0) + (abs_x.neg().exp() + 1.0).log()).mean();
            let loss_val = loss
                .clone()
                .into_data()
                .try_into_vec::<f32>()
                .expect("read loss")[0] as f64;
            epoch_loss += loss_val;
            epoch_batches += 1;

            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &adapters);
            let lr = cosine_lr(cfg.lr, global_step, warmup_steps, total_steps);
            adapters = optim.step(lr, adapters, grads);
            global_step += 1;
            if global_step.is_multiple_of(10) || global_step == total_steps {
                println!(
                    "    step {global_step}/{total_steps}: rank_loss={loss_val:.4} avg={:.4} lr={lr:.2e} ({:.1}s)",
                    epoch_loss / epoch_batches.max(1) as f64,
                    t_ep.elapsed().as_secs_f64()
                );
            }
        }
        if epoch_batches > 0 {
            println!(
                "  epoch {}/{}: avg_rank_loss={:.4} ({:.1}s)",
                epoch + 1,
                cfg.epochs,
                epoch_loss / epoch_batches as f64,
                t_ep.elapsed().as_secs_f64()
            );
        }
    }

    if is_engl_path(std::path::Path::new(out_engw_path)) {
        let engl = adapters.to_engl(&base_ce.encoder, cfg.rank, cfg.alpha, &base_bytes, vec![]);
        write_engl_file(out_engw_path, &engl, t_start)?;
        if let Some(ref adapter_path) = cfg.adapter_out {
            if adapter_path != out_engw_path {
                write_engl_file(adapter_path, &engl, t_start)?;
            }
        }
        return Ok(());
    }

    if let Some(ref adapter_path) = cfg.adapter_out {
        let engl = adapters.to_engl(&base_ce.encoder, cfg.rank, cfg.alpha, &base_bytes, vec![]);
        write_engl_file(adapter_path, &engl, t_start)?;
    }

    let merged_enc = adapters.merge_into(&base_ce.encoder, cfg.quantize_u8);
    let merged_head = if cfg.quantize_u8 {
        base_ce.head.quantize_u8()
    } else {
        base_ce.head.to_f32()
    };
    let merged_ce = engram_infer::CrossEncoder {
        encoder: merged_enc,
        head: merged_head,
    };
    let out_bytes = merged_ce.to_engw(hdr.model_kind);
    let _ = engram_infer::CrossEncoder::from_engw(&out_bytes)
        .context("verify merged reranker .engw")?;
    write_private_file(std::path::Path::new(out_engw_path), &out_bytes)
        .with_context(|| format!("write {out_engw_path}"))?;
    println!(
        "Saved merged LoRA reranker -> {out_engw_path} ({:.2} MiB, quantize_u8={}, total {:.1}s)",
        out_bytes.len() as f64 / (1024.0 * 1024.0),
        cfg.quantize_u8,
        t_start.elapsed().as_secs_f64()
    );
    Ok(())
}

/// One JSONL 3-class NLI training example (`label`: 0=contradiction, 1=entailment, 2=neutral).
#[derive(Debug, Clone, Deserialize)]
pub struct NliExample {
    pub premise: String,
    pub hypothesis: String,
    pub label: usize,
}

#[derive(Module, Debug)]
struct NliLoraModule {
    adapters: LoraAdapters,
    /// `[hidden_size, 3]`
    cls_w: Param<Tensor<2>>,
    /// `[3]`
    cls_b: Param<Tensor<1>>,
}

/// Trains a `<30M` 3-class NLI [`engram_infer::CrossEncoder`] starting from any
/// BERT `.engw` backbone (e.g. `minilm-l6.engw`, 22.7M params) using LoRA on
/// the backbone + a trainable 3-class `[CLS]` classification head.
pub fn run_train_nli(
    base_engw_path: &str,
    tokenizer_path: &str,
    data_jsonl_path: &str,
    out_engw_path: &str,
    cfg: &LoraTrainConfig,
) -> Result<()> {
    let t_start = Instant::now();
    check_outputs(out_engw_path, cfg)?;
    let base_bytes = fs::read(base_engw_path).with_context(|| format!("read {base_engw_path}"))?;
    let hdr = engram_infer::EngwReader::parse(&base_bytes)
        .context("parse base .engw header")?
        .header();
    if hdr.model_kind != ModelKind::Bert {
        bail!(
            "lora-nli currently supports ModelKind::Bert backbones (got {:?})",
            hdr.model_kind
        );
    }
    let base_enc = Encoder::from_engw(&base_bytes).context("load base .engw encoder")?;
    let warm_head: Option<(Vec<f32>, Vec<f32>)> = {
        let reader = engram_infer::EngwReader::parse(&base_bytes).context("parse base .engw")?;
        if reader.info("head.cls.weight").is_some() {
            let ce = engram_infer::CrossEncoder::from_engw(&base_bytes)
                .context("load existing CrossEncoder head from base .engw")?;
            if ce.head.num_labels != 3 {
                bail!(
                    "lora-nli requires a base encoder or 3-class NLI CrossEncoder (got num_labels={})",
                    ce.head.num_labels
                );
            }
            if ce.head.pooler.is_some() {
                bail!("lora-nli does not yet support warm-starting a CrossEncoder with a dense pooler");
            }
            let (w_nt, bias) = ce.head.classifier.to_f32_weights();
            let h_dim = ce.head.classifier.in_features();
            // Linear stores [out=3, in=H]; NliLoraModule stores [H, 3].
            let mut w_t = vec![0.0f32; h_dim * 3];
            for o in 0..3 {
                for i in 0..h_dim {
                    w_t[i * 3 + o] = w_nt[o * h_dim + i];
                }
            }
            let b = bias.unwrap_or_else(|| vec![0.0f32; 3]);
            Some((w_t, b))
        } else {
            None
        }
    };
    let h = base_enc.config.hidden_size;
    let vocab_size = base_enc.word_embeddings.rows();
    let type_rows = base_enc.token_type_embeddings.as_ref().map(|t| t.rows());
    let pos_rows = base_enc.position_embeddings.as_ref().map(|p| p.rows());
    let max_len = pos_rows.map_or(cfg.max_tokens, |pr| cfg.max_tokens.min(pr));

    let mut tok = Tokenizer::from_file(tokenizer_path)
        .map_err(|e| anyhow!("load tokenizer {tokenizer_path}: {e}"))?;
    tok.with_padding(None);
    tok.with_truncation(Some(TruncationParams {
        max_length: max_len,
        strategy: TruncationStrategy::LongestFirst,
        ..Default::default()
    }))
    .map_err(|e| anyhow!("configure truncation: {e}"))?;

    let raw_jsonl =
        fs::read_to_string(data_jsonl_path).with_context(|| format!("read {data_jsonl_path}"))?;
    let mut dataset: Vec<(Vec<usize>, Vec<usize>, i64)> = Vec::new();
    for (line_no, line) in raw_jsonl.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let ex: NliExample = serde_json::from_str(trimmed)
            .with_context(|| format!("parse NLI JSONL line {}", line_no + 1))?;
        if ex.label > 2 {
            bail!(
                "invalid NLI label {} on line {} (expected 0=contradiction, 1=entailment, 2=neutral)",
                ex.label,
                line_no + 1
            );
        }
        let enc = tok
            .encode((ex.premise.as_str(), ex.hypothesis.as_str()), true)
            .map_err(|e| anyhow!("tokenize NLI pair failed: {e}"))?;
        let mut ids = Vec::with_capacity(enc.len());
        let mut types = Vec::with_capacity(enc.len());
        for ((&id, &ty), &m) in enc
            .get_ids()
            .iter()
            .zip(enc.get_type_ids().iter())
            .zip(enc.get_attention_mask().iter())
        {
            if m != 0 {
                let uid = id as usize;
                let uty = ty as usize;
                if uid >= vocab_size {
                    bail!("token id {uid} exceeds vocab size {vocab_size}");
                }
                if let Some(tr) = type_rows {
                    if uty >= tr {
                        bail!("token type id {uty} exceeds token_type_embeddings rows {tr}");
                    }
                }
                ids.push(uid);
                types.push(uty);
            }
        }
        if ids.is_empty() {
            ids.push(0);
            types.push(0);
        }
        if let Some(pr) = pos_rows {
            if ids.len() > pr {
                bail!(
                    "tokenized NLI seq len {} exceeds position_embeddings rows {pr}",
                    ids.len()
                );
            }
        }
        dataset.push((ids, types, ex.label as i64));
    }
    if dataset.is_empty() {
        bail!("NLI training dataset {data_jsonl_path} is empty");
    }

    let device = Device::default();
    let frozen = FrozenBase::from_encoder(&base_enc, &device);
    let adapters = LoraAdapters::new(
        &base_enc,
        cfg.rank,
        cfg.alpha,
        cfg.targets,
        cfg.seed,
        &device,
    );
    let (cls_w_data, cls_b_data) = if let Some((w_t, b)) = warm_head {
        (w_t, b)
    } else {
        let mut init_rng = SimpleRng::new(cfg.seed ^ 0xa076_1d64_78bd_642f);
        let bound = (6.0f64 / h as f64).sqrt() as f32;
        let w = (0..h * 3)
            .map(|_| (init_rng.next_f32() * 2.0 - 1.0) * bound)
            .collect();
        (w, vec![0.0f32; 3])
    };
    let mut module = NliLoraModule {
        adapters,
        cls_w: Param::from_tensor(
            Tensor::from_data(TensorData::new(cls_w_data, [h, 3]), &device)
                .autodiff()
                .require_grad(),
        ),
        cls_b: Param::from_tensor(
            Tensor::from_data(TensorData::new(cls_b_data, [3]), &device)
                .autodiff()
                .require_grad(),
        ),
    };
    let trainable = module.adapters.trainable_param_count() + h * 3 + 3;
    println!(
        "NLI 3-class LoRA on Burn Flex+Autodiff: {}L H={}, rank={}, alpha={}, trainable_params={}, examples={}, epochs={}, bs={}, max_len={}",
        base_enc.layers.len(),
        h,
        cfg.rank,
        cfg.alpha,
        trainable,
        dataset.len(),
        cfg.epochs,
        cfg.batch_size,
        max_len
    );

    let mut optim = AdamWConfig::new()
        .with_weight_decay(cfg.weight_decay)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
        .init();

    if cfg.max_steps == Some(0) {
        bail!("max_steps must be >= 1 when specified");
    }
    let steps_per_epoch = dataset.len().div_ceil(cfg.batch_size);
    let uncapped_steps = (cfg.epochs * steps_per_epoch).max(1);
    let total_steps = cfg
        .max_steps
        .map_or(uncapped_steps, |m| uncapped_steps.min(m).max(1));
    let warmup_steps = warmup_steps_for(total_steps, cfg.warmup_ratio);
    let mut rng = SimpleRng::new(cfg.seed ^ 0x60be_e2be_e120_fc15);
    let mut order: Vec<usize> = (0..dataset.len()).collect();
    let mut global_step = 0usize;

    for epoch in 0..cfg.epochs {
        if cfg.max_steps.is_some_and(|m| global_step >= m) {
            break;
        }
        for i in (1..order.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }
        let mut epoch_loss = 0.0f64;
        let mut epoch_batches = 0usize;
        let t_ep = Instant::now();

        for chunk in order.chunks(cfg.batch_size) {
            if cfg.max_steps.is_some_and(|m| global_step >= m) {
                break;
            }
            let mut batch_ids = Vec::with_capacity(chunk.len());
            let mut batch_types = Vec::with_capacity(chunk.len());
            let mut targets = Vec::with_capacity(chunk.len());
            for &idx in chunk {
                batch_ids.push(dataset[idx].0.clone());
                batch_types.push(dataset[idx].1.clone());
                targets.push(dataset[idx].2);
            }
            let (x, _mask, b, _seq) =
                encode_hidden_batch(&frozen, &module.adapters, &batch_ids, &batch_types, &device);
            let cls = x.slice([0..b, 0..1, 0..h]).reshape([b, h]);
            let logits = cls.matmul(module.cls_w.val()) + module.cls_b.val().unsqueeze_dim::<2>(0);
            let log_probs = log_softmax(logits, 1);
            let target_t: Tensor<2, Int> =
                Tensor::from_data(TensorData::new(targets, [b, 1]), &device);
            let loss = log_probs.gather(1, target_t).mean().neg();
            let loss_val = loss
                .clone()
                .into_data()
                .try_into_vec::<f32>()
                .expect("read loss")[0] as f64;
            epoch_loss += loss_val;
            epoch_batches += 1;

            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &module);
            let lr = cosine_lr(cfg.lr, global_step, warmup_steps, total_steps);
            module = optim.step(lr, module, grads);
            global_step += 1;
        }
        if epoch_batches > 0 {
            println!(
                "  epoch {}/{}: avg_ce={:.4} ({:.1}s)",
                epoch + 1,
                cfg.epochs,
                epoch_loss / epoch_batches as f64,
                t_ep.elapsed().as_secs_f64()
            );
        }
    }

    // Export `[3, H]` classifier head + merged LoRA encoder into `.engw` or standalone `.engl`.
    let cls_w_nt = module
        .cls_w
        .val()
        .transpose()
        .into_data()
        .try_into_vec::<f32>()
        .expect("read cls_w");
    let cls_b = module
        .cls_b
        .val()
        .into_data()
        .try_into_vec::<f32>()
        .expect("read cls_b");
    let head_override = engram_infer::HeadOverride {
        kind: engram_infer::HeadKind::Classifier,
        in_features: h,
        out_features: 3,
        weight_nt: cls_w_nt.clone(),
        bias: Some(cls_b.clone()),
    };
    if is_engl_path(std::path::Path::new(out_engw_path)) {
        let engl = module.adapters.to_engl(
            &base_enc,
            cfg.rank,
            cfg.alpha,
            &base_bytes,
            vec![head_override],
        );
        write_engl_file(out_engw_path, &engl, t_start)?;
        if let Some(ref adapter_path) = cfg.adapter_out {
            if adapter_path != out_engw_path {
                write_engl_file(adapter_path, &engl, t_start)?;
            }
        }
        return Ok(());
    }
    if let Some(ref adapter_path) = cfg.adapter_out {
        let engl = module.adapters.to_engl(
            &base_enc,
            cfg.rank,
            cfg.alpha,
            &base_bytes,
            vec![head_override],
        );
        write_engl_file(adapter_path, &engl, t_start)?;
    }
    let cls_lin = Linear::new_f32(h, 3, cls_w_nt, Some(cls_b));
    let head = engram_infer::ClassifierHead::new(None, cls_lin, 3);
    let merged_enc = module.adapters.merge_into(&base_enc, cfg.quantize_u8);
    // Keep the tiny 3x384 classifier head in fp32 (only 4.6 KiB) for maximum logit fidelity.
    let merged_ce = engram_infer::CrossEncoder {
        encoder: merged_enc,
        head,
    };
    let out_bytes = merged_ce.to_engw(hdr.model_kind);
    let _ = engram_infer::CrossEncoder::from_engw(&out_bytes).context("verify NLI .engw")?;
    write_private_file(std::path::Path::new(out_engw_path), &out_bytes)
        .with_context(|| format!("write {out_engw_path}"))?;
    println!(
        "Saved <30M LoRA NLI model -> {out_engw_path} ({:.2} MiB, quantize_u8={}, total {:.1}s)",
        out_bytes.len() as f64 / (1024.0 * 1024.0),
        cfg.quantize_u8,
        t_start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn cosine_lr(base_lr: f64, step: usize, warmup_steps: usize, total_steps: usize) -> f64 {
    if step < warmup_steps {
        base_lr * ((step + 1) as f64 / warmup_steps.max(1) as f64)
    } else {
        let progress = ((step - warmup_steps) as f64)
            / (total_steps.saturating_sub(warmup_steps).max(1) as f64);
        let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress.min(1.0)).cos());
        base_lr * (0.05 + 0.95 * cosine)
    }
}

/// Deterministic xorshift64* PRNG for reproducible LoRA initialization & shuffling.
struct SimpleRng(u64);

impl SimpleRng {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn next_f32(&mut self) -> f32 {
        // Uniform in [0, 1).
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engram_infer::kernels::dot_f32;
    use engram_infer::transformer::{EncoderConfig, EncoderLayer, NormWeights};
    use engram_infer::Workspace;

    fn synth_vec(len: usize, seed: usize) -> Vec<f32> {
        (0..len)
            .map(|i| (((i.wrapping_mul(31).wrapping_add(seed * 17)) % 97) as f32 - 48.0) * 0.015)
            .collect()
    }

    /// The output is checked first: not one of the inputs exists here.
    #[test]
    fn an_output_that_cannot_be_written_stops_the_run_before_training() {
        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("file");
        fs::write(&file, "x").unwrap();
        let bad = file.join("model.engw").to_string_lossy().into_owned();
        let good = tmp.path().join("m.engw").to_string_lossy().into_owned();
        let with_adapter = LoraTrainConfig {
            adapter_out: Some(bad.clone()),
            ..LoraTrainConfig::default()
        };
        for run in [run_train, run_train_rerank, run_train_nli] {
            for (out, cfg) in [(&bad, &LoraTrainConfig::default()), (&good, &with_adapter)] {
                let err = run("no-base", "no-tokenizer", "no-data", out, cfg).unwrap_err();
                assert!(err.to_string().contains(&bad), "{err:#}");
            }
        }
    }

    fn tiny_encoder() -> Encoder {
        let cfg = EncoderConfig {
            hidden_size: 32,
            num_heads: 4,
            intermediate_size: 64,
            norm: NormKind::LayerNorm { eps: 1e-12 },
            activation: Activation::Gelu,
        };
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let mk_lin = |i: usize, o: usize, s: usize| {
            Linear::new_f32(i, o, synth_vec(i * o, s), Some(synth_vec(o, s + 1)))
        };
        let mk_norm = || NormWeights {
            gamma: vec![1.0; h],
            beta: vec![0.0; h],
        };
        Encoder {
            config: cfg,
            word_embeddings: EmbeddingTable::new_f32(h, synth_vec(32 * h, 1)),
            position_embeddings: Some(EmbeddingTable::new_f32(h, synth_vec(16 * h, 2))),
            token_type_embeddings: Some(EmbeddingTable::new_f32(h, synth_vec(2 * h, 3))),
            alibi_slopes: None,
            relative: None,
            emb_norm: Some(mk_norm()),
            layers: (0..2)
                .map(|l| {
                    let s = 10 + l * 20;
                    EncoderLayer {
                        query: mk_lin(h, h, s),
                        key: mk_lin(h, h, s + 2),
                        value: mk_lin(h, h, s + 4),
                        attn_out: mk_lin(h, h, s + 6),
                        attn_norm: mk_norm(),
                        ffn_up: mk_lin(h, inter, s + 8),
                        ffn_down: mk_lin(inter, h, s + 10),
                        ffn_norm: mk_norm(),
                    }
                })
                .collect(),
        }
    }

    #[test]
    fn step0_matches_engram_infer_training_reduces_loss_and_merge_matches() {
        let base = tiny_encoder();
        let device = Device::default();
        let frozen = FrozenBase::from_encoder(&base, &device);
        let mut adapters = LoraAdapters::new(&base, 4, 8.0, LoraTargets::default(), 7, &device);

        // 1. Step-0 parity: Burn(base + zero-init LoRA) == engram_infer(base).
        let seq = vec![1usize, 5, 11, 3, 2];
        let types = vec![0usize; seq.len()];
        let burn_v0 = encode_batch(
            &frozen,
            &adapters,
            std::slice::from_ref(&seq),
            std::slice::from_ref(&types),
            &device,
        )
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
        let mut ws = Workspace::default();
        let infer_v0 = base.embed(&seq, None, &mut ws);
        for (a, b) in burn_v0.iter().zip(infer_v0.iter()) {
            assert!((a - b).abs() < 1e-4, "step-0 mismatch: {a} vs {b}");
        }

        // 2. Gradient flow: 25 AdamW steps on synthetic contrastive pairs drop InfoNCE loss.
        let mut optim = AdamWConfig::new()
            .with_weight_decay(0.01)
            .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
            .init();

        let qs = vec![vec![1, 2, 3], vec![4, 5, 6, 7], vec![8, 9, 10]];
        let ps = vec![vec![1, 2, 11], vec![4, 5, 12], vec![8, 9, 13, 14]];
        let qt: Vec<Vec<usize>> = qs.iter().map(|s| vec![0; s.len()]).collect();
        let pt: Vec<Vec<usize>> = ps.iter().map(|s| vec![0; s.len()]).collect();

        let mut first_loss = 0.0f32;
        let mut last_loss = 0.0f32;
        for step in 0..25 {
            let qe = encode_batch(&frozen, &adapters, &qs, &qt, &device);
            let pe = encode_batch(&frozen, &adapters, &ps, &pt, &device);
            let loss = info_nce_loss(qe, pe, 0.1, &device);
            let lv = loss.clone().into_data().try_into_vec::<f32>().unwrap()[0];
            if step == 0 {
                first_loss = lv;
            }
            last_loss = lv;
            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &adapters);
            adapters = optim.step(1e-2, adapters, grads);
        }
        assert!(
            last_loss < first_loss * 0.5,
            "expected InfoNCE loss to drop significantly: {first_loss} -> {last_loss}"
        );

        // 3. Merge parity: merged fp32 Encoder matches trained Burn forward within 1e-4,
        //    and quantized u8 .engw round-trips with cosine > 0.99.
        let burn_after = encode_batch(
            &frozen,
            &adapters,
            std::slice::from_ref(&seq),
            std::slice::from_ref(&types),
            &device,
        )
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
        let merged_f32 = adapters.merge_into(&base, false);
        let infer_after = merged_f32.embed(&seq, None, &mut ws);
        for (a, b) in burn_after.iter().zip(infer_after.iter()) {
            assert!((a - b).abs() < 1e-4, "merged f32 mismatch: {a} vs {b}");
        }

        let merged_u8 = adapters.merge_into(&base, true);
        let bytes = merged_u8.to_engw(ModelKind::Bert);
        let reloaded = Encoder::from_engw(&bytes).expect("reload merged u8 engw");
        let infer_u8 = reloaded.embed(&seq, None, &mut ws);
        let cos = dot_f32(&infer_after, &infer_u8);
        assert!(cos > 0.99, "merged u8 vs f32 cosine={cos}");
    }

    #[test]
    fn nli_lora_trains_merges_and_matches_cross_encoder() {
        let base = tiny_encoder();
        let h = base.config.hidden_size;
        let device = Device::default();
        let frozen = FrozenBase::from_encoder(&base, &device);
        let adapters = LoraAdapters::new(&base, 2, 4.0, LoraTargets::default(), 7, &device);
        let mut module = NliLoraModule {
            adapters,
            cls_w: Param::from_tensor(
                Tensor::from_data(TensorData::new(vec![0.05f32; h * 3], [h, 3]), &device)
                    .autodiff()
                    .require_grad(),
            ),
            cls_b: Param::from_tensor(
                Tensor::from_data(TensorData::new(vec![0.0f32; 3], [3]), &device)
                    .autodiff()
                    .require_grad(),
            ),
        };

        let seqs = [vec![1usize, 2, 3], vec![4, 5, 6], vec![7, 8, 9]];
        let types = [vec![0usize, 0, 1], vec![0, 0, 1], vec![0, 0, 1]];
        let targets = [0i64, 1, 2];

        let mut optim = AdamWConfig::new().init();
        let mut first_loss = 0.0f32;
        let mut last_loss = 0.0f32;
        for step in 0..25 {
            let (hidden, _, _, _) =
                encode_hidden_batch(&frozen, &module.adapters, &seqs, &types, &device);
            let cls = hidden.slice([0..3, 0..1, 0..h]).reshape([3, h]);
            let logits = cls.matmul(module.cls_w.val()) + module.cls_b.val().unsqueeze::<2>();
            let log_probs = burn::tensor::activation::log_softmax(logits, 1);
            let target_t: Tensor<2, Int> =
                Tensor::from_data(TensorData::new(targets.to_vec(), [3, 1]), &device);
            let loss = log_probs.gather(1, target_t).mean().neg();
            let lv = loss.clone().into_data().try_into_vec::<f32>().unwrap()[0];
            if step == 0 {
                first_loss = lv;
            }
            last_loss = lv;
            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &module);
            module = optim.step(2e-2, module, grads);
        }
        assert!(
            last_loss < first_loss * 0.5,
            "expected NLI CE loss to drop: {first_loss} -> {last_loss}"
        );

        // Single-row batch + exact parity with CrossEncoder::nli_probs after transpose [H, 3] -> [3, H].
        let (hidden1, _, _, _) = encode_hidden_batch(
            &frozen,
            &module.adapters,
            &seqs[0..1],
            &types[0..1],
            &device,
        );
        let cls1 = hidden1.slice([0..1, 0..1, 0..h]).reshape([1, h]);
        let logits1 = cls1.matmul(module.cls_w.val()) + module.cls_b.val().unsqueeze::<2>();
        let burn_probs = burn::tensor::activation::softmax(logits1, 1)
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();

        let w_ht = module
            .cls_w
            .val()
            .transpose()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let b_vec = module
            .cls_b
            .val()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let head = engram_infer::ClassifierHead {
            pooler: None,
            pooler_activation: engram_infer::PoolerActivation::Tanh,
            classifier: Linear::new_f32(h, 3, w_ht, Some(b_vec)),
            num_labels: 3,
        };
        let merged_f32 = engram_infer::CrossEncoder {
            encoder: module.adapters.merge_into(&base, false),
            head: head.clone(),
        };
        let mut ws = Workspace::default();
        let infer_probs = merged_f32.nli_probs(&seqs[0], Some(&types[0]), None, &mut ws);
        for (a, b) in burn_probs.iter().zip(infer_probs.iter()) {
            assert!((a - b).abs() < 1e-4, "NLI f32 parity mismatch: {a} vs {b}");
        }

        // Mixed u8 backbone + fp32 head round-trip via .engw.
        let merged_u8 = engram_infer::CrossEncoder {
            encoder: module.adapters.merge_into(&base, true),
            head,
        };
        let engw_bytes = merged_u8.to_engw(ModelKind::Bert);
        let reloaded = engram_infer::CrossEncoder::from_engw(&engw_bytes).expect("reload NLI engw");
        let reloaded_probs = reloaded.nli_probs(&seqs[0], Some(&types[0]), None, &mut ws);
        let sum: f32 = reloaded_probs.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-4,
            "NLI probs must sum to 1, got {sum}"
        );
        for (a, b) in infer_probs.iter().zip(reloaded_probs.iter()) {
            assert!((a - b).abs() < 0.05, "NLI u8 vs f32 prob drift: {a} vs {b}");
        }
    }
}
