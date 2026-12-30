//! Offline converter from ONNX BERT/MiniLM exports (`model_uint8.onnx` or
//! `model.onnx` + HuggingFace `config.json`) into trimmed `.engw` binaries.
//!
//! Trimming performed during conversion:
//! - Drops unused `pooler.*` and training-only tensors.
//! - Optionally truncates top transformer layers (`trim_layers`).
//! - Optionally quantizes fp32 weights & embedding tables to `u8`.
//! - Transposes ONNX `[in, out]` weights to `.engw` `[out, in]` layout and
//!   precomputes per-column sums (`col_sums`) so runtime loading does zero
//!   repacking.

use serde::Deserialize;
use thiserror::Error;

use crate::format::ModelKind;
use crate::kernels::QuantParams;
use crate::onnx_reader::{OnnxDType, OnnxError, OnnxGraph, OnnxTensor};
use crate::relative::{RelativePositions, RelativeWeights};
use crate::transformer::{
    Activation, EmbeddingTable, Encoder, EncoderConfig, EncoderLayer, Linear, NormKind, NormWeights,
};

/// Minimal subset of HuggingFace `config.json` needed for BERT/MiniLM import.
#[derive(Debug, Clone, Deserialize)]
pub struct BertJsonConfig {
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

/// Options controlling offline trimming and quantization.
#[derive(Debug, Clone, Default)]
pub struct ConvertOptions {
    /// If `Some(n)`, keep only the first `n` transformer layers (e.g., 12 -> 6).
    /// Ignored if `keep_layer_indices` is set.
    pub trim_layers: Option<usize>,
    /// Optional explicit ordered layer indices to retain (e.g., `[0, 2, 4, 6, 8, 11]`
    /// for strided layer pruning). Takes precedence over `trim_layers`.
    pub keep_layer_indices: Option<Vec<usize>>,
    /// If `Some(h)`, prune self-attention in each layer to the top `h` heads by L2 norm.
    pub trim_heads: Option<usize>,
    /// If `Some(i)`, prune FFN intermediate width in each layer to the top `i` neurons.
    pub trim_intermediate: Option<usize>,
    /// If `Some(p)`, truncate `position_embeddings` to at most `p` rows.
    pub max_positions: Option<usize>,
    /// If `Some(v)`, truncate `word_embeddings` to at most `v` rows.
    pub trim_vocab: Option<usize>,
    /// If `true`, quantize fp32 weights & embedding tables to `u8`.
    pub quantize_u8: bool,
}

#[derive(Debug, Error)]
pub enum ConvertError {
    #[error("ONNX parse error: {0}")]
    Onnx(#[from] OnnxError),
    #[error("config.json parse error: {0}")]
    ConfigJson(#[from] serde_json::Error),
    #[error("invalid model structure: {0}")]
    InvalidModel(String),
}

/// Converts an ONNX BERT/MiniLM model (`onnx_bytes`) + `config_json` directly
/// into an [`Encoder`], applying [`ConvertOptions`] trimming/quantization.
pub fn import_bert_onnx(
    onnx_bytes: &[u8],
    config_json: &str,
    opts: ConvertOptions,
) -> Result<Encoder, ConvertError> {
    let cfg: BertJsonConfig = serde_json::from_str(config_json)?;
    validate_bert_config_and_opts(&cfg, &opts)?;

    let g = OnnxGraph::parse(onnx_bytes)?;
    let (enc, has_bert_prefix) = import_bert_encoder_from_graph(&g, &cfg, &opts)?;
    let _ = has_bert_prefix;
    Ok(if opts.quantize_u8 {
        enc.quantize_u8()
    } else {
        enc
    })
}

/// Converts an ONNX `BertForSequenceClassification` model (e.g.
/// `Xenova/ms-marco-MiniLM-L-6-v2` reranker or MiniLM NLI), or the JinaBERT
/// reranker `jinaai/jina-reranker-v1-turbo-en`, or the DeBERTa-v3 NLI model
/// `Xenova/nli-deberta-v3-xsmall`, + `config.json` into
/// a [`crate::heads::CrossEncoder`], applying [`ConvertOptions`] trimming/quantization.
pub fn import_bert_classifier_onnx(
    onnx_bytes: &[u8],
    config_json: &str,
    opts: ConvertOptions,
) -> Result<crate::heads::CrossEncoder, ConvertError> {
    let cfg: BertJsonConfig = serde_json::from_str(config_json)?;
    validate_bert_config_and_opts(&cfg, &opts)?;
    let g = OnnxGraph::parse(onnx_bytes)?;
    let is_deberta = g.get("deberta.encoder.rel_embeddings.weight").is_ok();
    let (enc, has_bert_prefix) = if is_deberta {
        let positions: DebertaPositions = serde_json::from_str(config_json)?;
        (import_deberta_encoder(&g, &cfg, &positions, &opts)?, false)
    } else {
        import_bert_encoder_from_graph(&g, &cfg, &opts)?
    };
    let h = cfg.hidden_size;

    let pooler_node_prefix = if has_bert_prefix {
        "/bert/pooler/dense/"
    } else {
        "/pooler/dense/"
    };
    let pooler_bias_name = if has_bert_prefix {
        "bert.pooler.dense.bias"
    } else {
        "pooler.dense.bias"
    };
    let pooler = if g.get(pooler_bias_name).is_ok() {
        Some(load_linear(
            &g,
            pooler_node_prefix,
            Some(pooler_bias_name),
            h,
            h,
        )?)
    } else {
        None
    };

    let cls_bias = g.get("classifier.bias")?.to_f32()?;
    let num_labels = cls_bias.len();
    if num_labels == 0 {
        return Err(ConvertError::InvalidModel(
            "classifier.bias is empty".into(),
        ));
    }
    let classifier = load_linear(&g, "/classifier/", Some("classifier.bias"), h, num_labels)?;
    let mut head = crate::heads::ClassifierHead::new(pooler, classifier, num_labels);
    if is_deberta {
        head.pooler_activation = crate::heads::PoolerActivation::Gelu;
    }
    let ce = crate::heads::CrossEncoder { encoder: enc, head };
    Ok(if opts.quantize_u8 {
        ce.quantize_u8()
    } else {
        ce
    })
}

/// Converts an ONNX `BertForSequenceClassification` model + `config.json` directly
/// to `.engw` bytes.
pub fn convert_bert_classifier_onnx_to_engw(
    onnx_bytes: &[u8],
    config_json: &str,
    opts: ConvertOptions,
) -> Result<Vec<u8>, ConvertError> {
    let ce = import_bert_classifier_onnx(onnx_bytes, config_json, opts)?;
    let kind = match (&ce.encoder.alibi_slopes, &ce.encoder.relative) {
        (Some(_), _) => ModelKind::JinaBert,
        (None, Some(_)) => ModelKind::DebertaV3,
        (None, None) => ModelKind::Bert,
    };
    Ok(ce.to_engw(kind))
}

fn validate_bert_config_and_opts(
    cfg: &BertJsonConfig,
    opts: &ConvertOptions,
) -> Result<(), ConvertError> {
    if cfg.hidden_size == 0
        || cfg.num_attention_heads == 0
        || cfg.intermediate_size == 0
        || cfg.num_hidden_layers == 0
        || !cfg.hidden_size.is_multiple_of(cfg.num_attention_heads)
    {
        return Err(ConvertError::InvalidModel(format!(
            "invalid BERT dimensions: hidden={} heads={} inter={} layers={}",
            cfg.hidden_size, cfg.num_attention_heads, cfg.intermediate_size, cfg.num_hidden_layers
        )));
    }
    if opts.keep_layer_indices.is_none() && opts.trim_layers == Some(0) {
        return Err(ConvertError::InvalidModel(
            "trim_layers must be >= 1".into(),
        ));
    }
    if let Some(ref indices) = opts.keep_layer_indices {
        if indices.is_empty() {
            return Err(ConvertError::InvalidModel(
                "keep_layer_indices must not be empty".into(),
            ));
        }
        let mut seen = std::collections::HashSet::with_capacity(indices.len().min(4096));
        for &idx in indices {
            if idx >= cfg.num_hidden_layers {
                return Err(ConvertError::InvalidModel(format!(
                    "keep_layer_indices contains {idx} >= num_hidden_layers ({})",
                    cfg.num_hidden_layers
                )));
            }
            if !seen.insert(idx) {
                return Err(ConvertError::InvalidModel(format!(
                    "keep_layer_indices contains duplicate layer index {idx}"
                )));
            }
        }
    }
    if let Some(th) = opts.trim_heads {
        if th == 0 || th > cfg.num_attention_heads {
            return Err(ConvertError::InvalidModel(format!(
                "trim_heads={th} out of range 1..={}",
                cfg.num_attention_heads
            )));
        }
    }
    if let Some(ti) = opts.trim_intermediate {
        if ti == 0 || ti > cfg.intermediate_size {
            return Err(ConvertError::InvalidModel(format!(
                "trim_intermediate={ti} out of range 1..={}",
                cfg.intermediate_size
            )));
        }
    }
    if opts.max_positions == Some(0) {
        return Err(ConvertError::InvalidModel(
            "max_positions must be >= 1".into(),
        ));
    }
    if opts.trim_vocab == Some(0) {
        return Err(ConvertError::InvalidModel("trim_vocab must be >= 1".into()));
    }
    let effective_inter = opts.trim_intermediate.unwrap_or(cfg.intermediate_size);
    if opts.quantize_u8 && cfg.hidden_size.max(effective_inter) > crate::kernels::MAX_U8_DOT_K {
        return Err(ConvertError::InvalidModel(format!(
            "quantized inner dim {} exceeds MAX_U8_DOT_K ({})",
            cfg.hidden_size.max(effective_inter),
            crate::kernels::MAX_U8_DOT_K
        )));
    }
    let eps = cfg.layer_norm_eps as f32;
    if !eps.is_finite() || eps <= 0.0 {
        return Err(ConvertError::InvalidModel(format!(
            "invalid layer_norm_eps {}",
            cfg.layer_norm_eps
        )));
    }
    Ok(())
}

fn import_bert_encoder_from_graph(
    g: &OnnxGraph,
    cfg: &BertJsonConfig,
    opts: &ConvertOptions,
) -> Result<(Encoder, bool), ConvertError> {
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let eps = cfg.layer_norm_eps as f32;
    let max_possible_layers = g.nodes.len() / 6;
    let layer_indices: Vec<usize> = if let Some(ref indices) = opts.keep_layer_indices {
        if indices.len() > max_possible_layers {
            return Err(ConvertError::InvalidModel(format!(
                "requested {} layers but ONNX graph has only {} nodes",
                indices.len(),
                g.nodes.len()
            )));
        }
        indices.clone()
    } else {
        let keep = opts
            .trim_layers
            .map_or(cfg.num_hidden_layers, |n| n.min(cfg.num_hidden_layers));
        if keep > max_possible_layers {
            return Err(ConvertError::InvalidModel(format!(
                "requested {keep} layers but ONNX graph has only {} nodes",
                g.nodes.len()
            )));
        }
        (0..keep).collect()
    };

    // Detect `bert.` prefix used by `BertForSequenceClassification` exports.
    let has_bert_prefix = g.get("bert.embeddings.word_embeddings.weight").is_ok()
        || g.get("bert.embeddings.word_embeddings.weight_quantized")
            .is_ok();
    let t_pfx = if has_bert_prefix { "bert." } else { "" };
    let n_pfx = if has_bert_prefix { "/bert" } else { "" };

    let word = load_table(g, &format!("{t_pfx}embeddings.word_embeddings.weight"), h)?;
    // JinaBERT: ALiBi slopes instead of position embeddings, and a gated
    // feed-forward.
    let is_jina = g.nodes.iter().any(|n| {
        n.name
            .starts_with(&format!("{n_pfx}/encoder/layer.0/mlp/gated_layers/"))
    });
    if is_jina && (opts.trim_heads.is_some() || opts.trim_intermediate.is_some()) {
        return Err(ConvertError::InvalidModel(
            "a JinaBERT model cannot be trimmed to fewer heads or a narrower feed-forward".into(),
        ));
    }
    let position = if is_jina {
        None
    } else {
        Some(load_table(
            g,
            &format!("{t_pfx}embeddings.position_embeddings.weight"),
            h,
        )?)
    };
    let alibi_slopes = is_jina
        .then(|| load_alibi_slopes(g, n_pfx, cfg.num_attention_heads))
        .transpose()?;
    let token_type = load_table(
        g,
        &format!("{t_pfx}embeddings.token_type_embeddings.weight"),
        h,
    )?;
    let emb_norm = load_layer_norm(g, &format!("{t_pfx}embeddings.LayerNorm"), h)?;

    let mut layers = Vec::with_capacity(layer_indices.len());
    for i in layer_indices {
        let p = format!("{n_pfx}/encoder/layer.{i}/");
        let bn = format!("{t_pfx}encoder.layer.{i}.");
        let linear = |path: &str, bias: Option<&str>, k: usize, n: usize| {
            let bias = bias.map(|b| format!("{bn}{b}"));
            load_linear(g, &format!("{p}{path}/"), bias.as_deref(), k, n)
        };
        let (ffn_up, ffn_down, ffn_norm) = if is_jina {
            (
                linear("mlp/gated_layers", None, h, 2 * inter)?,
                linear("mlp/wo", Some("mlp.wo.bias"), inter, h)?,
                "mlp.layernorm",
            )
        } else {
            (
                linear(
                    "intermediate/dense",
                    Some("intermediate.dense.bias"),
                    h,
                    inter,
                )?,
                linear("output/dense", Some("output.dense.bias"), inter, h)?,
                "output.LayerNorm",
            )
        };
        layers.push(EncoderLayer {
            query: linear(
                "attention/self/query",
                Some("attention.self.query.bias"),
                h,
                h,
            )?,
            key: linear("attention/self/key", Some("attention.self.key.bias"), h, h)?,
            value: linear(
                "attention/self/value",
                Some("attention.self.value.bias"),
                h,
                h,
            )?,
            attn_out: linear(
                "attention/output/dense",
                Some("attention.output.dense.bias"),
                h,
                h,
            )?,
            attn_norm: load_layer_norm(g, &format!("{bn}attention.output.LayerNorm"), h)?,
            ffn_up,
            ffn_down,
            ffn_norm: load_layer_norm(g, &format!("{bn}{ffn_norm}"), h)?,
        });
    }

    let mut enc = Encoder {
        config: EncoderConfig {
            hidden_size: h,
            num_heads: cfg.num_attention_heads,
            intermediate_size: inter,
            norm: NormKind::LayerNorm { eps },
            activation: if is_jina {
                Activation::GeGlu
            } else {
                Activation::Gelu
            },
        },
        word_embeddings: word,
        position_embeddings: position,
        token_type_embeddings: Some(token_type),
        alibi_slopes,
        relative: None,
        emb_norm: Some(emb_norm),
        layers,
    };

    if let Some(th) = opts.trim_heads {
        enc.trim_heads(th);
    }
    if let Some(ti) = opts.trim_intermediate {
        enc.trim_intermediate(ti);
    }
    if let Some(mp) = opts.max_positions {
        enc.trim_max_positions(mp);
    }
    if let Some(tv) = opts.trim_vocab {
        enc.trim_vocab(tv);
    }

    Ok((enc, has_bert_prefix))
}

/// Converts an ONNX BERT/MiniLM model + `config.json` directly to `.engw` bytes.
pub fn convert_bert_onnx_to_engw(
    onnx_bytes: &[u8],
    config_json: &str,
    opts: ConvertOptions,
) -> Result<Vec<u8>, ConvertError> {
    let enc = import_bert_onnx(onnx_bytes, config_json, opts)?;
    Ok(enc.to_engw(ModelKind::Bert))
}

fn load_table(
    g: &OnnxGraph,
    name: &str,
    expected_dim: usize,
) -> Result<EmbeddingTable, ConvertError> {
    if let Ok(t) = g.get(name) {
        if t.dims.len() != 2 || t.dims[0] == 0 || t.dims[1] != expected_dim {
            return Err(ConvertError::InvalidModel(format!(
                "table '{name}' shape {:?}, expected [rows>0, {expected_dim}]",
                t.dims
            )));
        }
        return Ok(EmbeddingTable::new_f32(expected_dim, t.to_f32()?));
    }
    let qname = format!("{name}_quantized");
    let t = g.get(&qname)?;
    if t.dims.len() != 2 || t.dims[0] == 0 || t.dims[1] != expected_dim {
        return Err(ConvertError::InvalidModel(format!(
            "table '{qname}' shape {:?}, expected [rows>0, {expected_dim}]",
            t.dims
        )));
    }
    let scale = g.get(&format!("{name}_scale"))?.scalar_f32()?;
    let zero_point = g.get(&format!("{name}_zero_point"))?.scalar_u8()?;
    if !scale.is_finite() || scale <= 0.0 {
        return Err(ConvertError::InvalidModel(format!(
            "invalid scale {scale} for '{qname}'"
        )));
    }
    Ok(EmbeddingTable::new_u8(
        expected_dim,
        t.to_u8()?,
        QuantParams { scale, zero_point },
    ))
}

fn load_layer_norm(
    g: &OnnxGraph,
    name: &str,
    expected_h: usize,
) -> Result<NormWeights, ConvertError> {
    let gamma = g.get(&format!("{name}.weight"))?.to_f32()?;
    let beta = g.get(&format!("{name}.bias"))?.to_f32()?;
    if gamma.len() != expected_h || beta.len() != expected_h {
        return Err(ConvertError::InvalidModel(format!(
            "LayerNorm '{name}' lens ({}, {}) != {expected_h}",
            gamma.len(),
            beta.len()
        )));
    }
    Ok(NormWeights { gamma, beta })
}

/// The fields of a DeBERTa `config.json` that place a token.
#[derive(Debug, Deserialize)]
struct DebertaPositions {
    position_buckets: i64,
    max_position_embeddings: i64,
    #[serde(default)]
    max_relative_positions: i64,
}

fn import_deberta_encoder(
    g: &OnnxGraph,
    cfg: &BertJsonConfig,
    positions: &DebertaPositions,
    opts: &ConvertOptions,
) -> Result<Encoder, ConvertError> {
    let (h, inter) = (cfg.hidden_size, cfg.intermediate_size);
    let eps = cfg.layer_norm_eps as f32;
    let trims = [
        opts.trim_layers,
        opts.trim_heads,
        opts.trim_intermediate,
        opts.max_positions,
        opts.trim_vocab,
    ];
    if trims.iter().any(Option::is_some) || opts.keep_layer_indices.is_some() {
        return Err(ConvertError::InvalidModel(
            "a DeBERTa model cannot be trimmed".into(),
        ));
    }
    if cfg.num_hidden_layers > g.nodes.len() / 6 {
        return Err(ConvertError::InvalidModel(format!(
            "{} layers but only {} nodes",
            cfg.num_hidden_layers,
            g.nodes.len()
        )));
    }
    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    let mut weights = Vec::with_capacity(cfg.num_hidden_layers);
    for i in 0..cfg.num_hidden_layers {
        let p = format!("/deberta/encoder/layer.{i}/");
        let n = format!("deberta.encoder.layer.{i}.");
        let linear = |path: &str, k: usize, out: usize| {
            let bias = format!("{n}{}.bias", path.replace('/', "."));
            load_linear(g, &format!("{p}{path}/"), Some(&bias), k, out)
        };
        layers.push(EncoderLayer {
            query: linear("attention/self/query_proj", h, h)?,
            key: linear("attention/self/key_proj", h, h)?,
            value: linear("attention/self/value_proj", h, h)?,
            attn_out: linear("attention/output/dense", h, h)?,
            attn_norm: load_layer_norm(g, &format!("{n}attention.output.LayerNorm"), h)?,
            ffn_up: linear("intermediate/dense", h, inter)?,
            ffn_down: linear("output/dense", inter, h)?,
            ffn_norm: load_layer_norm(g, &format!("{n}output.LayerNorm"), h)?,
        });
        // The export projects the relative embeddings with fp32 copies.
        weights.push(RelativeWeights {
            query: load_fp32_matmul(g, &format!("{p}attention/self/query_proj_1/"))?,
            key: load_fp32_matmul(g, &format!("{p}attention/self/key_proj_1/"))?,
        });
    }
    let max_position = if positions.max_relative_positions < 1 {
        positions.max_position_embeddings
    } else {
        positions.max_relative_positions
    };
    let size = |v: i64| usize::try_from(v).unwrap_or(0);
    let span = size(positions.position_buckets);
    let rel = g.get("deberta.encoder.rel_embeddings.weight")?;
    let rows = span.saturating_mul(2);
    if rel.dims.len() != 2 || rel.dims[1] != h || rel.dims[0] < rows {
        return Err(ConvertError::InvalidModel(format!(
            "relative embeddings {:?} for {span} buckets",
            rel.dims
        )));
    }
    let mut embeddings = rel.to_f32()?;
    embeddings.truncate(rows * h);
    let relative = RelativePositions::new(
        span,
        size(max_position),
        embeddings,
        load_layer_norm(g, "deberta.encoder.LayerNorm", h)?,
        eps,
        weights,
        &layers,
    )
    .map_err(ConvertError::InvalidModel)?;
    Ok(Encoder {
        config: EncoderConfig {
            hidden_size: h,
            num_heads: cfg.num_attention_heads,
            intermediate_size: inter,
            norm: NormKind::LayerNorm { eps },
            activation: Activation::Gelu,
        },
        word_embeddings: load_table(g, "deberta.embeddings.word_embeddings.weight", h)?,
        position_embeddings: None,
        token_type_embeddings: None,
        alibi_slopes: None,
        relative: Some(relative),
        emb_norm: Some(load_layer_norm(g, "deberta.embeddings.LayerNorm", h)?),
        layers,
    })
}

/// The fp32 weight of the `MatMul` under `node_prefix`, also behind an
/// `Identity`.
fn load_fp32_matmul(g: &OnnxGraph, node_prefix: &str) -> Result<Vec<f32>, ConvertError> {
    let mut name = g
        .nodes
        .iter()
        .find(|n| n.op_type == "MatMul" && n.name.starts_with(node_prefix))
        .and_then(|n| n.inputs.get(1))
        .ok_or_else(|| ConvertError::InvalidModel(format!("no MatMul under {node_prefix}")))?;
    if let Some(source) = g
        .nodes
        .iter()
        .find(|n| n.op_type == "Identity" && n.outputs.first() == Some(name))
        .and_then(|n| n.inputs.first())
    {
        name = source;
    }
    Ok(g.get(name)?.to_f32()?)
}

/// uint8 values as they are, int8 values shifted by 128.
fn to_u8_shifted(t: &OnnxTensor) -> Result<Vec<u8>, ConvertError> {
    Ok(match t.dtype {
        OnnxDType::I8 => t.to_i8()?.into_iter().map(|v| (v as u8) ^ 0x80).collect(),
        _ => t.to_u8()?,
    })
}

/// The slope of each head: the constant the graph multiplies `|i − j|` by
/// (already negative).
fn load_alibi_slopes(
    g: &OnnxGraph,
    node_prefix: &str,
    heads: usize,
) -> Result<Vec<f32>, ConvertError> {
    let node_name = format!("{node_prefix}/encoder/Mul_1");
    let slopes = g
        .nodes
        .iter()
        .find(|n| n.op_type == "Mul" && n.name == node_name)
        .and_then(|n| n.inputs.first())
        .ok_or_else(|| ConvertError::InvalidModel(format!("no ALiBi slope multiply '{node_name}'")))
        .and_then(|input| Ok(g.constant(input)?.to_f32()?))?;
    if slopes.len() != heads || slopes.iter().any(|s| !s.is_finite()) {
        return Err(ConvertError::InvalidModel(format!(
            "expected {heads} finite ALiBi slopes, got {slopes:?}"
        )));
    }
    Ok(slopes)
}

fn load_linear(
    g: &OnnxGraph,
    node_prefix: &str,
    bias_name: Option<&str>,
    expected_in: usize,
    expected_out: usize,
) -> Result<Linear, ConvertError> {
    let node = g
        .nodes
        .iter()
        .find(|n| {
            n.name.starts_with(node_prefix)
                && (n.op_type == "MatMul" || n.op_type == "MatMulInteger" || n.op_type == "Gemm")
        })
        .ok_or_else(|| {
            ConvertError::InvalidModel(format!(
                "no MatMul/MatMulInteger/Gemm node under {node_prefix}"
            ))
        })?;
    let bias = match bias_name {
        Some(name) => {
            let bias = g.get(name)?.to_f32()?;
            if bias.len() != expected_out {
                return Err(ConvertError::InvalidModel(format!(
                    "bias '{name}' len {} != {expected_out}",
                    bias.len()
                )));
            }
            Some(bias)
        }
        None => None,
    };
    let wname = node.inputs.get(1).ok_or_else(|| {
        ConvertError::InvalidModel(format!("node '{}' missing weight input", node.name))
    })?;
    let w = g.get(wname)?;

    if node.op_type == "Gemm" && w.dtype == OnnxDType::F32 {
        let trans_a = node.attrs_i.get("transA").copied().unwrap_or(0);
        let trans_b = node.attrs_i.get("transB").copied().unwrap_or(0);
        let alpha = node.attrs_f.get("alpha").copied().unwrap_or(1.0);
        let beta = node.attrs_f.get("beta").copied().unwrap_or(1.0);
        if trans_a != 0 || (alpha - 1.0).abs() > 1e-6 || (beta - 1.0).abs() > 1e-6 {
            return Err(ConvertError::InvalidModel(format!(
                "unsupported Gemm attributes on '{}': transA={trans_a} alpha={alpha} beta={beta}",
                node.name
            )));
        }
        if trans_b == 1 {
            if w.dims != [expected_out, expected_in] {
                return Err(ConvertError::InvalidModel(format!(
                    "Gemm(transB=1) weight '{wname}' shape {:?} != [{expected_out}, {expected_in}]",
                    w.dims
                )));
            }
            return Ok(Linear::new_f32(
                expected_in,
                expected_out,
                w.to_f32()?,
                bias,
            ));
        } else if trans_b == 0 {
            if w.dims != [expected_in, expected_out] {
                return Err(ConvertError::InvalidModel(format!(
                    "Gemm(transB=0) weight '{wname}' shape {:?} != [{expected_in}, {expected_out}]",
                    w.dims
                )));
            }
            let raw = w.to_f32()?;
            let mut weight_nt = vec![0.0f32; expected_out * expected_in];
            for r in 0..expected_in {
                for c in 0..expected_out {
                    weight_nt[c * expected_in + r] = raw[r * expected_out + c];
                }
            }
            return Ok(Linear::new_f32(expected_in, expected_out, weight_nt, bias));
        } else {
            return Err(ConvertError::InvalidModel(format!(
                "unsupported Gemm transB={trans_b} on '{}'",
                node.name
            )));
        }
    }

    if w.dims != [expected_in, expected_out] {
        return Err(ConvertError::InvalidModel(format!(
            "weight '{wname}' shape {:?} != [{expected_in}, {expected_out}]",
            w.dims
        )));
    }

    match (node.op_type.as_str(), w.dtype) {
        ("MatMul", OnnxDType::F32) => {
            // Transpose [in, out] -> [out, in] so runtime dot products are contiguous.
            let raw = w.to_f32()?;
            let mut weight_nt = vec![0.0f32; expected_out * expected_in];
            for r in 0..expected_in {
                for c in 0..expected_out {
                    weight_nt[c * expected_in + r] = raw[r * expected_out + c];
                }
            }
            Ok(Linear::new_f32(expected_in, expected_out, weight_nt, bias))
        }
        // int8 weights are shifted to uint8 with their zero points, which keeps
        // every `weight − zero point`.
        ("MatMulInteger", OnnxDType::U8 | OnnxDType::I8) => {
            if expected_in > crate::kernels::MAX_U8_DOT_K {
                return Err(ConvertError::InvalidModel(format!(
                    "quantized weight '{wname}' in_features {expected_in} exceeds MAX_U8_DOT_K ({})",
                    crate::kernels::MAX_U8_DOT_K
                )));
            }
            let base = wname.strip_suffix("_quantized").ok_or_else(|| {
                ConvertError::InvalidModel(format!("unexpected quantized weight name '{wname}'"))
            })?;
            let zp_name = node.inputs.get(3).ok_or_else(|| {
                ConvertError::InvalidModel(format!(
                    "MatMulInteger '{}' missing weight zero_point input",
                    node.name
                ))
            })?;
            // One scale and zero point, or one per output.
            let scales = g.get(&format!("{base}_scale"))?.to_f32()?;
            let zero_points = to_u8_shifted(g.get(zp_name)?)?;
            if let Some(scale) = scales.iter().find(|s| !s.is_normal() || **s < 0.0) {
                return Err(ConvertError::InvalidModel(format!(
                    "invalid scale {scale} for '{wname}'"
                )));
            }
            let raw = to_u8_shifted(w)?;
            let mut weight_nt = vec![0u8; expected_out * expected_in];
            let mut col_sums = vec![0i32; expected_out];
            for r in 0..expected_in {
                for c in 0..expected_out {
                    let v = raw[r * expected_out + c];
                    weight_nt[c * expected_in + r] = v;
                    col_sums[c] += i32::from(v);
                }
            }
            match (scales.as_slice(), zero_points.as_slice()) {
                (&[scale], &[zero_point]) => Ok(Linear::new_u8(
                    expected_in,
                    expected_out,
                    weight_nt,
                    QuantParams { scale, zero_point },
                    col_sums,
                    bias,
                )),
                (s, z) if s.len() == expected_out && z.len() == expected_out => Ok(
                    Linear::new_u8_per_output(expected_in, expected_out, &weight_nt, s, z, bias),
                ),
                (s, z) => Err(ConvertError::InvalidModel(format!(
                    "weight '{wname}': {} scales and {} zero points for {expected_out} outputs",
                    s.len(),
                    z.len()
                ))),
            }
        }
        (op, dt) => Err(ConvertError::InvalidModel(format!(
            "unsupported op {op} with dtype {dt:?} under {node_prefix}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transformer::Workspace;

    // Minimal protobuf writer helpers to synthesize real ONNX ModelProto blobs in tests.
    fn pb_varint(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                break;
            }
            out.push(b | 0x80);
        }
    }

    fn pb_bytes(out: &mut Vec<u8>, field: u32, data: &[u8]) {
        pb_varint(out, ((field as u64) << 3) | 2);
        pb_varint(out, data.len() as u64);
        out.extend_from_slice(data);
    }

    fn pb_node(name: &str, op_type: &str, inputs: &[&str]) -> Vec<u8> {
        let mut b = Vec::new();
        for inp in inputs {
            pb_bytes(&mut b, 1, inp.as_bytes());
        }
        pb_bytes(&mut b, 3, name.as_bytes());
        pb_bytes(&mut b, 4, op_type.as_bytes());
        b
    }

    fn pb_tensor(name: &str, dtype_code: u64, dims: &[usize], raw: &[u8]) -> Vec<u8> {
        let mut b = Vec::new();
        for &d in dims {
            pb_varint(&mut b, 1 << 3);
            pb_varint(&mut b, d as u64);
        }
        pb_varint(&mut b, 2 << 3);
        pb_varint(&mut b, dtype_code);
        pb_bytes(&mut b, 8, name.as_bytes());
        pb_bytes(&mut b, 9, raw);
        b
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 4);
        for &x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    fn det_f32(len: usize, seed: usize) -> Vec<f32> {
        (0..len)
            .map(|i| (((i * 19 + seed * 31) % 73) as f32 - 36.0) / 100.0)
            .collect()
    }

    fn build_synthetic_bert_onnx(h: usize, inter: usize, layers: usize, quant: bool) -> Vec<u8> {
        let mut graph = Vec::new();

        // Unused pooler tensor to verify trimming drops it.
        pb_bytes(
            &mut graph,
            5,
            &pb_tensor(
                "pooler.dense.weight",
                1,
                &[h, h],
                &f32_bytes(&vec![0.1; h * h]),
            ),
        );

        // Embeddings.
        let emb_specs = [
            ("embeddings.word_embeddings.weight", 16usize, 1usize),
            ("embeddings.position_embeddings.weight", 16, 2),
            ("embeddings.token_type_embeddings.weight", 2, 3),
        ];
        for (name, rows, seed) in emb_specs {
            if quant {
                let q: Vec<u8> = (0..rows * h)
                    .map(|i| ((i * 7 + seed * 13) % 256) as u8)
                    .collect();
                pb_bytes(
                    &mut graph,
                    5,
                    &pb_tensor(&format!("{name}_quantized"), 2, &[rows, h], &q),
                );
                pb_bytes(
                    &mut graph,
                    5,
                    &pb_tensor(&format!("{name}_scale"), 1, &[1], &f32_bytes(&[0.01])),
                );
                pb_bytes(
                    &mut graph,
                    5,
                    &pb_tensor(&format!("{name}_zero_point"), 2, &[1], &[128]),
                );
            } else {
                pb_bytes(
                    &mut graph,
                    5,
                    &pb_tensor(name, 1, &[rows, h], &f32_bytes(&det_f32(rows * h, seed))),
                );
            }
        }
        pb_bytes(
            &mut graph,
            5,
            &pb_tensor(
                "embeddings.LayerNorm.weight",
                1,
                &[h],
                &f32_bytes(&vec![1.0; h]),
            ),
        );
        pb_bytes(
            &mut graph,
            5,
            &pb_tensor(
                "embeddings.LayerNorm.bias",
                1,
                &[h],
                &f32_bytes(&vec![0.0; h]),
            ),
        );

        for l in 0..layers {
            let p = format!("/encoder/layer.{l}/");
            let bn = format!("encoder.layer.{l}.");
            let linears = [
                (
                    "attention/self/query/",
                    "attention.self.query.bias",
                    h,
                    h,
                    1,
                ),
                ("attention/self/key/", "attention.self.key.bias", h, h, 2),
                (
                    "attention/self/value/",
                    "attention.self.value.bias",
                    h,
                    h,
                    3,
                ),
                (
                    "attention/output/dense/",
                    "attention.output.dense.bias",
                    h,
                    h,
                    4,
                ),
                (
                    "intermediate/dense/",
                    "intermediate.dense.bias",
                    h,
                    inter,
                    5,
                ),
                ("output/dense/", "output.dense.bias", inter, h, 6),
            ];
            for (sub, bsub, k, n, s) in linears {
                let wbase = format!("w_{l}_{s}");
                pb_bytes(
                    &mut graph,
                    5,
                    &pb_tensor(
                        &format!("{bn}{bsub}"),
                        1,
                        &[n],
                        &f32_bytes(&det_f32(n, s + l)),
                    ),
                );
                if quant {
                    let wname = format!("{wbase}_quantized");
                    let zp_name = format!("{wbase}_zp");
                    let node = pb_node(
                        &format!("{p}{sub}MatMul_quant"),
                        "MatMulInteger",
                        &["a", &wname, "azp", &zp_name],
                    );
                    pb_bytes(&mut graph, 1, &node);
                    let q: Vec<u8> = (0..k * n)
                        .map(|i| ((i * 11 + s * 17 + l) % 256) as u8)
                        .collect();
                    pb_bytes(&mut graph, 5, &pb_tensor(&wname, 2, &[k, n], &q));
                    pb_bytes(
                        &mut graph,
                        5,
                        &pb_tensor(&format!("{wbase}_scale"), 1, &[1], &f32_bytes(&[0.005])),
                    );
                    pb_bytes(&mut graph, 5, &pb_tensor(&zp_name, 2, &[1], &[127]));
                } else {
                    let node = pb_node(&format!("{p}{sub}MatMul"), "MatMul", &["a", &wbase]);
                    pb_bytes(&mut graph, 1, &node);
                    pb_bytes(
                        &mut graph,
                        5,
                        &pb_tensor(&wbase, 1, &[k, n], &f32_bytes(&det_f32(k * n, s + l))),
                    );
                }
            }
            for norm in ["attention.output.LayerNorm", "output.LayerNorm"] {
                pb_bytes(
                    &mut graph,
                    5,
                    &pb_tensor(
                        &format!("{bn}{norm}.weight"),
                        1,
                        &[h],
                        &f32_bytes(&vec![1.0; h]),
                    ),
                );
                pb_bytes(
                    &mut graph,
                    5,
                    &pb_tensor(
                        &format!("{bn}{norm}.bias"),
                        1,
                        &[h],
                        &f32_bytes(&vec![0.0; h]),
                    ),
                );
            }
        }

        let mut model = Vec::new();
        pb_bytes(&mut model, 7, &graph);
        model
    }

    #[test]
    fn converts_fp32_and_uint8_bert_onnx_to_trimmed_engw() {
        let cfg_json = r#"{
            "hidden_size": 32,
            "num_attention_heads": 4,
            "num_hidden_layers": 3,
            "intermediate_size": 64,
            "layer_norm_eps": 1e-12
        }"#;

        // 1. uint8 ONNX -> trimmed 2-layer .engw.
        let onnx_u8 = build_synthetic_bert_onnx(32, 64, 3, true);
        let engw_u8 = convert_bert_onnx_to_engw(
            &onnx_u8,
            cfg_json,
            ConvertOptions {
                trim_layers: Some(2),
                quantize_u8: false,
                ..Default::default()
            },
        )
        .expect("convert u8 onnx");
        let enc_u8 = Encoder::from_engw(&engw_u8).expect("load u8 engw");
        assert_eq!(enc_u8.layers.len(), 2);
        let mut ws = Workspace::default();
        let v = enc_u8.embed(&[1, 3, 5, 2], None, &mut ws);
        assert_eq!(v.len(), 32);

        // 2. fp32 ONNX -> offline-quantized + structurally trimmed .engw.
        let onnx_f32 = build_synthetic_bert_onnx(32, 64, 3, false);
        let engw_q = convert_bert_onnx_to_engw(
            &onnx_f32,
            cfg_json,
            ConvertOptions {
                keep_layer_indices: Some(vec![0, 2]),
                trim_heads: Some(3),
                trim_intermediate: Some(48),
                max_positions: Some(8),
                trim_vocab: Some(12),
                quantize_u8: true,
                ..Default::default()
            },
        )
        .expect("convert+trim+quantize f32 onnx");
        let enc_q = Encoder::from_engw(&engw_q).expect("load quantized engw");
        assert!(enc_q.layers[0].query.is_u8());
        assert_eq!(enc_q.layers.len(), 2);
        assert_eq!(enc_q.config.num_heads, 3);
        assert_eq!(enc_q.config.intermediate_size, 48);
        assert_eq!(enc_q.position_embeddings.as_ref().unwrap().rows(), 8);
        assert_eq!(enc_q.word_embeddings.rows(), 12);
        let vq = enc_q.embed(&[1, 3, 5, 2], None, &mut ws);
        assert_eq!(vq.len(), 32);
    }
}
