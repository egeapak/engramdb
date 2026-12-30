//! Purpose-built Rust code generator for frameworkless inference.
//!
//! Emits a specialized, `#![forbid(unsafe_code)]`, const-sized module for a
//! target EngramDB model architecture (`minilm-l12`, `minilm-l6`, `jina-turbo`,
//! `deberta-xsmall`, `t5-small`, or any `.engw` file). Compile-time constants
//! (`HIDDEN`, `HEADS`, `HEAD_DIM`, `INTER`, `LAYERS`) and baked-in norm /
//! activation / attention-bias paths eliminate runtime config dispatch.

use anyhow::{bail, Result};
use engram_infer::{Activation, EngwHeader, ModelKind, NormKind};

/// Named presets for EngramDB's four shipped ONNX model families.
pub fn preset_header(name: &str) -> Result<(&'static str, EngwHeader)> {
    let (ident, header) = match name {
        "minilm-l12" => (
            "MiniLmL12",
            EngwHeader {
                model_kind: ModelKind::Bert,
                config: engram_infer::EncoderConfig {
                    hidden_size: 384,
                    num_heads: 12,
                    intermediate_size: 1536,
                    norm: NormKind::LayerNorm { eps: 1e-12 },
                    activation: Activation::Gelu,
                },
                num_layers: 12,
                flags: 0,
            },
        ),
        "minilm-l6" => (
            "MiniLmL6",
            EngwHeader {
                model_kind: ModelKind::Bert,
                config: engram_infer::EncoderConfig {
                    hidden_size: 384,
                    num_heads: 12,
                    intermediate_size: 1536,
                    norm: NormKind::LayerNorm { eps: 1e-12 },
                    activation: Activation::Gelu,
                },
                num_layers: 6,
                flags: 0,
            },
        ),
        "jina-turbo" => (
            "JinaTurbo6L",
            EngwHeader {
                model_kind: ModelKind::JinaBert,
                config: engram_infer::EncoderConfig {
                    hidden_size: 384,
                    num_heads: 12,
                    intermediate_size: 1536,
                    norm: NormKind::LayerNorm { eps: 1e-12 },
                    activation: Activation::Gelu,
                },
                num_layers: 6,
                flags: 0,
            },
        ),
        "deberta-xsmall" => (
            "DebertaV3Xsmall",
            EngwHeader {
                model_kind: ModelKind::DebertaV3,
                config: engram_infer::EncoderConfig {
                    hidden_size: 384,
                    num_heads: 6,
                    intermediate_size: 1536,
                    norm: NormKind::LayerNorm { eps: 1e-7 },
                    activation: Activation::Gelu,
                },
                num_layers: 12,
                flags: 0,
            },
        ),
        "t5-small" => (
            "T5SmallEncoder",
            EngwHeader {
                model_kind: ModelKind::T5Encoder,
                config: engram_infer::EncoderConfig {
                    hidden_size: 512,
                    num_heads: 8,
                    intermediate_size: 2048,
                    norm: NormKind::RmsNorm { eps: 1e-6 },
                    activation: Activation::Relu,
                },
                num_layers: 6,
                flags: 0,
            },
        ),
        other => bail!(
            "unknown preset '{other}' (expected: minilm-l12 | minilm-l6 | jina-turbo | deberta-xsmall | t5-small)"
        ),
    };
    Ok((ident, header))
}

const RUST_KEYWORDS: &[&str] = &[
    "as", "async", "await", "break", "const", "continue", "crate", "dyn", "else", "enum", "extern",
    "false", "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod", "move", "mut", "pub",
    "ref", "return", "self", "Self", "static", "struct", "super", "trait", "true", "type",
    "unsafe", "use", "where", "while",
];

fn validate_ident(name: &str) -> Result<()> {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        bail!("--name must not be empty");
    };
    if !(first.is_ascii_alphabetic() || first == '_')
        || !chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
        || RUST_KEYWORDS.contains(&name)
    {
        bail!("invalid Rust identifier '{name}' for --name");
    }
    Ok(())
}

/// Generates a specialized, frameworkless Rust module from an `.engw` header
/// and actual per-layer attention width (`attn_dim = heads * head_dim`).
pub fn generate_rust_module(struct_name: &str, hdr: EngwHeader, attn_dim: usize) -> Result<String> {
    validate_ident(struct_name)?;
    let cfg = hdr.config;
    let h = cfg.hidden_size;
    let heads = cfg.num_heads;
    if attn_dim == 0 || !attn_dim.is_multiple_of(heads) {
        bail!("invalid attn_dim={attn_dim} for heads={heads}");
    }
    let head_dim = attn_dim / heads;
    let inter = cfg.intermediate_size;
    let layers = hdr.num_layers;

    let (norm_expr, eps) = match cfg.norm {
        NormKind::LayerNorm { eps } => (format!("NormKind::LayerNorm {{ eps: {eps:?} }}"), eps),
        NormKind::RmsNorm { eps } => (format!("NormKind::RmsNorm {{ eps: {eps:?} }}"), eps),
    };
    let act_expr = match cfg.activation {
        Activation::Gelu => "Activation::Gelu",
        Activation::Relu => "Activation::Relu",
        Activation::GeGlu => "Activation::GeGlu",
    };
    if hdr.model_kind == ModelKind::T5Seq2Seq {
        bail!("codegen generates Encoder wrappers and does not support ModelKind::T5Seq2Seq (use engram_infer::T5Model directly)");
    }
    let kind_expr = match hdr.model_kind {
        ModelKind::Bert => "ModelKind::Bert",
        ModelKind::JinaBert => "ModelKind::JinaBert",
        ModelKind::DebertaV3 => "ModelKind::DebertaV3",
        ModelKind::T5Encoder => "ModelKind::T5Encoder",
        ModelKind::T5Decoder => "ModelKind::T5Decoder",
        ModelKind::T5Seq2Seq => unreachable!(),
    };

    let extra_method = match hdr.model_kind {
        ModelKind::Bert => r#"

    /// Runs forward and returns a single L2-normalized mean-pooled embedding.
    pub fn embed(&self, token_ids: &[usize], ws: &mut Workspace) -> Vec<f32> {
        self.encoder.embed(token_ids, None, ws)
    }"#
        .to_string(),
        ModelKind::JinaBert => format!(
            r#"

    /// Runs forward with baked-in ALiBi bias for `HEADS = {heads}`.
    pub fn forward_alibi(&self, token_ids: &[usize], ws: &mut Workspace) -> Vec<f32> {{
        let bias = engram_infer::alibi_bias(Self::HEADS, token_ids.len());
        self.encoder.forward(token_ids, Some(&bias), ws)
    }}"#
        ),
        ModelKind::DebertaV3 | ModelKind::T5Encoder | ModelKind::T5Decoder => String::new(),
        ModelKind::T5Seq2Seq => unreachable!(),
    };

    Ok(format!(
        r#"// @generated by `cargo xtask codegen` — DO NOT EDIT BY HAND.
#![forbid(unsafe_code)]

use engram_infer::{{
    Activation, Encoder, EncoderConfig, EngwReader, FormatError, ModelKind, NormKind, Workspace,
}};

/// Specialized `.engw` wrapper for `{struct_name}`:
/// - `HIDDEN = {h}`, `HEADS = {heads}`, `HEAD_DIM = {head_dim}`, `ATTN_DIM = {attn_dim}`, `INTER = {inter}`, `LAYERS = {layers}`
/// - `NORM = {norm_expr}`, `ACTIVATION = {act_expr}`, `KIND = {kind_expr}`
pub struct {struct_name} {{
    encoder: Encoder,
}}

impl {struct_name} {{
    pub const HIDDEN: usize = {h};
    pub const HEADS: usize = {heads};
    pub const HEAD_DIM: usize = {head_dim};
    pub const ATTN_DIM: usize = {attn_dim};
    pub const INTER: usize = {inter};
    pub const LAYERS: usize = {layers};
    pub const NORM_EPS: f32 = {eps:?};
    pub const MODEL_KIND: ModelKind = {kind_expr};
    pub const CONFIG: EncoderConfig = EncoderConfig {{
        hidden_size: Self::HIDDEN,
        num_heads: Self::HEADS,
        intermediate_size: Self::INTER,
        norm: {norm_expr},
        activation: {act_expr},
    }};

    /// Loads and validates a pre-packed `.engw` weight buffer against this
    /// model's compile-time geometry and `ModelKind`.
    pub fn from_engw(bytes: &[u8]) -> Result<Self, FormatError> {{
        let hdr = EngwReader::parse(bytes)?.header();
        if hdr.model_kind != Self::MODEL_KIND {{
            return Err(FormatError::InvalidHeader(format!(
                "expected {struct_name} kind {{:?}}, got {{:?}}",
                Self::MODEL_KIND,
                hdr.model_kind
            )));
        }}
        let encoder = Encoder::from_engw(bytes)?;
        let attn_ok = encoder
            .layers
            .iter()
            .all(|l| l.query.out_features() == Self::ATTN_DIM);
        if encoder.config != Self::CONFIG || encoder.layers.len() != Self::LAYERS || !attn_ok {{
            return Err(FormatError::InvalidHeader(format!(
                "expected {struct_name} ({layers}L, H={h}, A={heads}, D={attn_dim}, I={inter}), got {{}}L H={{}} A={{}} D={{}} I={{}}",
                encoder.layers.len(),
                encoder.config.hidden_size,
                encoder.config.num_heads,
                encoder.attn_dim(),
                encoder.config.intermediate_size,
            )));
        }}
        Ok(Self {{ encoder }})
    }}

    /// Runs the encoder on `token_ids` and returns `[seq_len, HIDDEN]` rows.
    pub fn forward(
        &self,
        token_ids: &[usize],
        attn_bias: Option<&[f32]>,
        ws: &mut Workspace,
    ) -> Vec<f32> {{
        self.encoder.forward(token_ids, attn_bias, ws)
    }}{extra_method}

    pub fn inner(&self) -> &Encoder {{
        &self.encoder
    }}
}}
"#
    ))
}
