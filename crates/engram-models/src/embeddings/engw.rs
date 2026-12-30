//! Zero-runtime `#![forbid(unsafe_code)]` embedding provider powered by
//! [`engram_infer`] and offline `.engw` weight files.
//!
//! Can load either:
//! - Any pre-packed or LoRA-merged `.engw` + `tokenizer.json` directly via
//!   [`EngwEmbeddingProvider::from_files`] or [`EngwEmbeddingProvider::from_engw_bytes`], or
//! - A standard HuggingFace MiniLM spec via [`EngwEmbeddingProvider::with_model`],
//!   which converts the cached ONNX file to a sibling `.engw` once (atomically)
//!   and reloads the `.engw` directly (~35 ms) on every subsequent startup.

use super::{EmbeddingError, EmbeddingProvider};
use anyhow::{anyhow, bail, Context, Result};
use async_trait::async_trait;
use engram_infer::{
    alibi_bias, convert_bert_onnx_to_engw, kernels::mean_pool_l2, ConvertOptions, Encoder,
    EngwReader, ModelKind, Workspace,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokenizers::{Tokenizer, TruncationParams, TruncationStrategy};

/// A HuggingFace MiniLM model runnable on the `engram-infer` `.engw` engine.
#[derive(Debug, Clone, Copy)]
pub struct EngwModelSpec {
    /// HuggingFace repo the files are cached under.
    pub repo: &'static str,
    /// The ONNX weights file within the repo.
    pub model_file: &'static str,
    pub dimensions: usize,
    pub max_tokens: usize,
    /// Model name, persisted as `onnx/<name>` so switching engines does not
    /// require reindexing stored vectors.
    pub name: &'static str,
}

impl EngwModelSpec {
    /// Whether the HF repo is already present in the local model cache.
    pub fn is_cached(&self) -> bool {
        engram_storage::paths::hf_repo_cached(self.repo)
    }

    pub fn model_id(&self) -> String {
        format!("onnx/{}", self.name)
    }
}

/// `all-MiniLM-L12-v2` uint8 (`32.0 MiB` `.engw`).
pub const ENGW_ALL_MINILM_L12_U8: EngwModelSpec = EngwModelSpec {
    repo: "Xenova/all-MiniLM-L12-v2",
    model_file: "onnx/model_uint8.onnx",
    dimensions: 384,
    max_tokens: 256,
    name: "all-MiniLM-L12-v2-u8",
};

/// `all-MiniLM-L6-v2` uint8 (`21.7 MiB` `.engw`, `<30M` params).
pub const ENGW_ALL_MINILM_L6_U8: EngwModelSpec = EngwModelSpec {
    repo: "Xenova/all-MiniLM-L6-v2",
    model_file: "onnx/model_uint8.onnx",
    dimensions: 384,
    max_tokens: 256,
    name: "all-MiniLM-L6-v2-u8",
};

/// All built-in specs supported by [`EngwEmbeddingProvider::with_model`].
pub const ALL_ENGW_EMBEDDING_SPECS: &[EngwModelSpec] =
    &[ENGW_ALL_MINILM_L12_U8, ENGW_ALL_MINILM_L6_U8];

struct EngwInner {
    encoder: Encoder,
    model_kind: ModelKind,
    tokenizer: Tokenizer,
    max_tokens: usize,
    model_id: String,
}

impl EngwInner {
    fn embed_one(&self, text: &str, ws: &mut Workspace) -> Result<Vec<f32>> {
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| anyhow!("tokenize failed: {e}"))?;
        let mask = encoding.get_attention_mask();
        let raw_ids = encoding.get_ids();
        let raw_types = encoding.get_type_ids();
        let vocab_size = self.encoder.word_embeddings.rows();
        let type_rows = self
            .encoder
            .token_type_embeddings
            .as_ref()
            .map(|t| t.rows());

        let mut ids = Vec::with_capacity(raw_ids.len());
        let mut types = Vec::with_capacity(raw_types.len());
        for ((&id, &ty), &m) in raw_ids.iter().zip(raw_types.iter()).zip(mask.iter()) {
            if m != 0 {
                let uid = id as usize;
                let uty = ty as usize;
                if uid >= vocab_size {
                    bail!("token id {uid} exceeds model vocab size {vocab_size}");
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
            return Ok(vec![0.0f32; self.encoder.config.hidden_size]);
        }
        if let Some(pos_emb) = &self.encoder.position_embeddings {
            if ids.len() > pos_emb.rows() {
                bail!(
                    "sequence length {} exceeds position_embeddings rows {}",
                    ids.len(),
                    pos_emb.rows()
                );
            }
        }
        let alibi = matches!(self.model_kind, ModelKind::JinaBert)
            .then(|| alibi_bias(self.encoder.config.num_heads, ids.len()));
        let rows = self
            .encoder
            .forward_with_types(&ids, Some(&types), alibi.as_deref(), ws);
        let mut out = vec![0.0f32; self.encoder.config.hidden_size];
        mean_pool_l2(&rows, ids.len(), self.encoder.config.hidden_size, &mut out);
        Ok(out)
    }
}

/// Embedding provider powered by [`engram_infer`] (`.engw` + `fearless_simd`).
///
/// Uses `engram-infer`'s internal parallel execution per request, so a single
/// shared instance can serve concurrent callers directly without wrapping in
/// `PooledEmbeddingProvider`.
pub struct EngwEmbeddingProvider {
    inner: Arc<EngwInner>,
}

impl EngwEmbeddingProvider {
    /// Loads a pre-packed (or LoRA-merged) `.engw` file and `tokenizer.json`
    /// directly from disk with zero ONNX Runtime or HuggingFace Hub overhead.
    pub fn from_files(
        engw_path: &Path,
        tokenizer_path: &Path,
        model_id: impl Into<String>,
        max_tokens: usize,
    ) -> Result<Self> {
        let engw_bytes =
            fs::read(engw_path).with_context(|| format!("read {}", engw_path.display()))?;
        let tok_bytes = fs::read(tokenizer_path)
            .with_context(|| format!("read {}", tokenizer_path.display()))?;
        Self::from_engw_bytes(&engw_bytes, &tok_bytes, model_id, max_tokens)
    }

    /// Loads an `.engw` model and `tokenizer.json` directly from in-memory bytes.
    pub fn from_engw_bytes(
        engw_bytes: &[u8],
        tokenizer_bytes: &[u8],
        model_id: impl Into<String>,
        max_tokens: usize,
    ) -> Result<Self> {
        Self::from_engw_with_lora_bytes(
            engw_bytes,
            None,
            1.0,
            tokenizer_bytes,
            model_id,
            max_tokens,
        )
    }

    /// Loads an `.engw` model with an optional standalone `.engl` LoRA adapter
    /// folded in at load time (zero inference-time overhead).
    pub fn from_engw_with_lora_bytes(
        engw_bytes: &[u8],
        lora_bytes: Option<&[u8]>,
        strength: f32,
        tokenizer_bytes: &[u8],
        model_id: impl Into<String>,
        max_tokens: usize,
    ) -> Result<Self> {
        if max_tokens == 0 {
            bail!("max_tokens must be >= 1");
        }
        let hdr = EngwReader::parse(engw_bytes)
            .context("parse .engw header")?
            .header();
        if !matches!(hdr.model_kind, ModelKind::Bert | ModelKind::JinaBert) {
            bail!(
                "EngwEmbeddingProvider supports Bert/JinaBert encoders (got {:?})",
                hdr.model_kind
            );
        }
        let encoder = if let Some(lb) = lora_bytes {
            Encoder::from_engw_with_lora(engw_bytes, lb, strength)
                .context("load .engw + .engl encoder")?
        } else {
            Encoder::from_engw(engw_bytes).context("load .engw encoder")?
        };
        let effective_max = encoder
            .position_embeddings
            .as_ref()
            .map_or(max_tokens, |p| max_tokens.min(p.rows()));

        let mut tokenizer = Tokenizer::from_bytes(tokenizer_bytes)
            .map_err(|e| anyhow!("load tokenizer bytes: {e}"))?;
        // Disable any fixed-length padding baked into tokenizer.json so single-
        // sequence inference never feeds unmasked [PAD] tokens into attention.
        tokenizer.with_padding(None);
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: effective_max,
                strategy: TruncationStrategy::LongestFirst,
                ..Default::default()
            }))
            .map_err(|e| anyhow!("configure truncation: {e}"))?;

        Ok(Self {
            inner: Arc::new(EngwInner {
                encoder,
                model_kind: hdr.model_kind,
                tokenizer,
                max_tokens: effective_max,
                model_id: model_id.into(),
            }),
        })
    }

    /// Embeds one text on the calling thread (for a synchronous smoke check
    /// in a blocking loader, where `embed().await` is not available).
    pub fn embed_one_sync(&self, text: &str) -> Result<Vec<f32>> {
        let mut ws = Workspace::default();
        self.inner.embed_one(text, &mut ws)
    }

    /// Loads `spec` from the EngramDB model cache (converting the cached ONNX
    /// file to a sibling `.engw` once on first use, then loading `.engw`
    /// directly on subsequent startups).
    pub fn with_model(spec: EngwModelSpec) -> Result<Self> {
        let cache_dir = engram_storage::paths::model_cache_dir().map_err(|e| anyhow!("{e}"))?;
        if engram_storage::paths::offline_enabled() && !spec.is_cached() {
            bail!(
                "offline mode (ENGRAMDB_OFFLINE) and model '{}' ({}) is not cached",
                spec.name,
                spec.repo
            );
        }
        let api = hf_hub::api::sync::ApiBuilder::new()
            .with_cache_dir(cache_dir)
            .build()
            .context("init HuggingFace API")?;
        let repo = api.model(spec.repo.to_string());
        let fetch = |file: &str| -> Result<PathBuf> {
            let path = repo
                .get(file)
                .with_context(|| format!("fetch {}/{file}", spec.repo))?;
            crate::integrity::verify(spec.repo, file, &path)?;
            Ok(path)
        };
        let onnx_path = fetch(spec.model_file)?;
        let config_path = fetch("config.json")?;
        let tokenizer_path = fetch("tokenizer.json")?;
        let tokenizer_config_path = fetch("tokenizer_config.json")?;
        let _special_tokens_map = fetch("special_tokens_map.json")?;

        // Respect tokenizer_config.json `model_max_length` when smaller than spec.max_tokens.
        let effective_max_tokens = parse_model_max_length(&tokenizer_config_path)
            .map_or(spec.max_tokens, |m| spec.max_tokens.min(m));

        let engw_path = sibling_engw_path(&onnx_path);
        let cache_fresh = engw_is_fresh(&engw_path, &[&onnx_path, &config_path]);
        let provider = if cache_fresh {
            match Self::from_files(
                &engw_path,
                &tokenizer_path,
                spec.model_id(),
                effective_max_tokens,
            ) {
                Ok(p) if p.dimensions() == spec.dimensions => p,
                Ok(p) => {
                    tracing::warn!(
                        "cached .engw at {} has {} dims (expected {}); regenerating from ONNX",
                        engw_path.display(),
                        p.dimensions(),
                        spec.dimensions
                    );
                    Self::convert_and_cache(
                        &onnx_path,
                        &config_path,
                        &tokenizer_path,
                        &engw_path,
                        spec,
                        effective_max_tokens,
                    )?
                }
                Err(e) => {
                    tracing::warn!(
                        "cached .engw at {} failed to load ({e:#}); regenerating from ONNX",
                        engw_path.display()
                    );
                    Self::convert_and_cache(
                        &onnx_path,
                        &config_path,
                        &tokenizer_path,
                        &engw_path,
                        spec,
                        effective_max_tokens,
                    )?
                }
            }
        } else {
            Self::convert_and_cache(
                &onnx_path,
                &config_path,
                &tokenizer_path,
                &engw_path,
                spec,
                effective_max_tokens,
            )?
        };

        if provider.dimensions() != spec.dimensions {
            bail!(
                "model '{}' has {} dimensions, expected {}",
                spec.name,
                provider.dimensions(),
                spec.dimensions
            );
        }
        Ok(provider)
    }

    fn convert_and_cache(
        onnx_path: &Path,
        config_path: &Path,
        tokenizer_path: &Path,
        engw_path: &Path,
        spec: EngwModelSpec,
        max_tokens: usize,
    ) -> Result<Self> {
        let onnx_bytes =
            fs::read(onnx_path).with_context(|| format!("read {}", onnx_path.display()))?;
        let cfg_json = fs::read_to_string(config_path)
            .with_context(|| format!("read {}", config_path.display()))?;
        let engw_bytes =
            convert_bert_onnx_to_engw(&onnx_bytes, &cfg_json, ConvertOptions::default())
                .with_context(|| format!("convert '{}' ONNX to .engw", spec.name))?;
        let tok_bytes = fs::read(tokenizer_path)
            .with_context(|| format!("read {}", tokenizer_path.display()))?;
        let provider = Self::from_engw_bytes(&engw_bytes, &tok_bytes, spec.model_id(), max_tokens)?;
        if provider.dimensions() != spec.dimensions {
            bail!(
                "model '{}' has {} dimensions, expected {}",
                spec.name,
                provider.dimensions(),
                spec.dimensions
            );
        }

        // Best-effort atomic cache write alongside the ONNX blob.
        if let Some(parent) = engw_path.parent() {
            match tempfile::NamedTempFile::new_in(parent) {
                Ok(mut tmp) => {
                    use std::io::Write;
                    if let Err(e) = tmp.write_all(&engw_bytes) {
                        tracing::debug!(
                            "failed to write temp .engw cache in {}: {e}",
                            parent.display()
                        );
                    } else if let Err(e) =
                        engram_storage::replace_file::persist_replacing(tmp, engw_path)
                    {
                        tracing::debug!(
                            "failed to persist .engw cache to {}: {}",
                            engw_path.display(),
                            e.error
                        );
                    }
                }
                Err(e) => {
                    tracing::debug!(
                        "could not create temp .engw cache in {} (read-only?): {e}",
                        parent.display()
                    );
                }
            }
        }
        Ok(provider)
    }

    /// [`Self::with_model`], returning `None` if the model cannot load.
    pub fn try_with_model(spec: EngwModelSpec) -> Option<Self> {
        match Self::with_model(spec) {
            Ok(p) => Some(p),
            Err(e) => {
                tracing::debug!("engw embedding model unavailable: {e:#}");
                None
            }
        }
    }
}

fn engw_is_fresh(engw_path: &Path, sources: &[&Path]) -> bool {
    let Ok(engw_mtime) = fs::metadata(engw_path).and_then(|m| m.modified()) else {
        return false;
    };
    for src in sources {
        let Ok(src_mtime) = fs::metadata(src).and_then(|m| m.modified()) else {
            return false;
        };
        if src_mtime > engw_mtime {
            return false;
        }
    }
    true
}

fn parse_model_max_length_str(raw: &str) -> Option<usize> {
    let key = "\"model_max_length\"";
    let rest = raw.split_once(key)?.1;
    let after_colon = rest.split_once(':')?.1.trim_start();
    let digit_end = after_colon
        .bytes()
        .take_while(|b| b.is_ascii_digit())
        .count();
    if digit_end == 0 {
        return None;
    }
    // Reject scientific notation (e.g. `1e30`) or floats (`512.5`) by requiring
    // a JSON value terminator immediately after the integer digits.
    if let Some(next) = after_colon.as_bytes().get(digit_end) {
        if !matches!(next, b' ' | b'\t' | b'\r' | b'\n' | b',' | b'}') {
            return None;
        }
    }
    after_colon[..digit_end]
        .parse::<usize>()
        .ok()
        .filter(|&v| v > 0)
}

fn parse_model_max_length(path: &Path) -> Option<usize> {
    let raw = fs::read_to_string(path).ok()?;
    parse_model_max_length_str(&raw)
}

fn sibling_engw_path(onnx_path: &Path) -> PathBuf {
    let mut os = onnx_path.as_os_str().to_os_string();
    os.push(".engw");
    PathBuf::from(os)
}

#[async_trait]
impl EmbeddingProvider for EngwEmbeddingProvider {
    async fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let mut v = self.embed_batch(&[text]).await?;
        v.pop()
            .ok_or_else(|| EmbeddingError::Failed("No embedding returned".to_string()).into())
    }

    async fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let owned: Vec<String> = texts.iter().map(|t| (*t).to_string()).collect();
        let inner = Arc::clone(&self.inner);
        tokio::task::spawn_blocking(move || {
            let mut ws = Workspace::default();
            if owned.len() > 1 && matches!(inner.model_kind, ModelKind::Bert) {
                let vocab_size = inner.encoder.word_embeddings.rows();
                let pos_rows = inner.encoder.position_embeddings.as_ref().map(|p| p.rows());
                let mut token_seqs: Vec<Vec<usize>> = Vec::with_capacity(owned.len());
                let mut all_type_zero = true;
                for t in &owned {
                    let enc = inner
                        .tokenizer
                        .encode(t.as_str(), true)
                        .map_err(|e| anyhow!("tokenize text: {e}"))?;
                    let mut ids = Vec::with_capacity(enc.get_ids().len());
                    for ((&id, &ty), &m) in enc
                        .get_ids()
                        .iter()
                        .zip(enc.get_type_ids().iter())
                        .zip(enc.get_attention_mask().iter())
                    {
                        if m != 0 {
                            let uid = id as usize;
                            if uid >= vocab_size {
                                bail!("token id {uid} exceeds model vocab size {vocab_size}");
                            }
                            if ty != 0 {
                                all_type_zero = false;
                            }
                            ids.push(uid);
                        }
                    }
                    if let Some(mp) = pos_rows {
                        if ids.len() > mp {
                            bail!(
                                "sequence length {} exceeds position_embeddings rows {mp}",
                                ids.len()
                            );
                        }
                    }
                    token_seqs.push(ids);
                }
                if all_type_zero {
                    let refs: Vec<&[usize]> = token_seqs.iter().map(Vec::as_slice).collect();
                    return Ok(inner.encoder.embed_batch(&refs, &mut ws));
                }
            }
            let mut out = Vec::with_capacity(owned.len());
            for t in &owned {
                out.push(inner.embed_one(t, &mut ws)?);
            }
            Ok(out)
        })
        .await
        .context("embedding task panicked")?
    }

    fn dimensions(&self) -> usize {
        self.inner.encoder.config.hidden_size
    }

    fn max_tokens(&self) -> usize {
        self.inner.max_tokens
    }

    fn model_id(&self) -> String {
        self.inner.model_id.clone()
    }

    /// Every call runs on its own blocking task with its own workspace, so
    /// pool members can share one loaded model.
    fn share_weights(&self) -> Option<Arc<dyn EmbeddingProvider>> {
        Some(Arc::new(Self {
            inner: Arc::clone(&self.inner),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engram_infer::transformer::{
        Activation, EmbeddingTable, EncoderConfig, EncoderLayer, Linear, NormKind, NormWeights,
    };
    fn tiny_tokenizer_json() -> Vec<u8> {
        r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "[UNK]": 0,
                    "hello": 1,
                    "world": 2,
                    "engram": 3,
                    "memory": 4,
                    "rust": 5
                },
                "unk_token": "[UNK]"
            }
        }"#
        .as_bytes()
        .to_vec()
    }

    fn tiny_engw_bytes() -> Vec<u8> {
        let h = 16usize;
        let inter = 32usize;
        let synth = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((i.wrapping_mul(29) + seed * 13) % 89) as f32 - 44.0) * 0.02)
                .collect()
        };
        let mk_lin = |i: usize, o: usize, s: usize| {
            Linear::new_f32(i, o, synth(i * o, s), Some(synth(o, s + 1))).quantize_u8()
        };
        let mk_norm = || NormWeights {
            gamma: vec![1.0; h],
            beta: vec![0.0; h],
        };
        let enc = Encoder {
            config: EncoderConfig {
                hidden_size: h,
                num_heads: 2,
                intermediate_size: inter,
                norm: NormKind::LayerNorm { eps: 1e-12 },
                activation: Activation::Gelu,
            },
            word_embeddings: EmbeddingTable::new_f32(h, synth(8 * h, 1)).quantize_u8(),
            position_embeddings: Some(EmbeddingTable::new_f32(h, synth(16 * h, 2)).quantize_u8()),
            token_type_embeddings: Some(EmbeddingTable::new_f32(h, synth(2 * h, 3)).quantize_u8()),
            alibi_slopes: None,
            relative: None,
            emb_norm: Some(mk_norm()),
            layers: vec![EncoderLayer {
                query: mk_lin(h, h, 10),
                key: mk_lin(h, h, 12),
                value: mk_lin(h, h, 14),
                attn_out: mk_lin(h, h, 16),
                attn_norm: mk_norm(),
                ffn_up: mk_lin(h, inter, 18),
                ffn_down: mk_lin(inter, h, 20),
                ffn_norm: mk_norm(),
            }],
        };
        enc.to_engw(ModelKind::Bert)
    }

    #[tokio::test]
    async fn engw_provider_embeds_and_normalizes_deterministically() {
        let p = EngwEmbeddingProvider::from_engw_bytes(
            &tiny_engw_bytes(),
            &tiny_tokenizer_json(),
            "engw/tiny-test",
            64, // capped to pos_emb.rows() = 16
        )
        .expect("load tiny engw provider");

        assert_eq!(p.dimensions(), 16);
        assert_eq!(p.max_tokens(), 16);
        assert_eq!(p.model_id(), "engw/tiny-test");
        assert!(p.embed_batch(&[]).await.unwrap().is_empty());

        let v1 = p.embed("hello engram memory").await.unwrap();
        let v2 = p.embed("hello engram memory").await.unwrap();
        assert_eq!(v1, v2);
        let norm: f32 = v1.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "expected unit norm, got {norm}");

        let batch = p
            .embed_batch(&["hello world", "engram rust"])
            .await
            .unwrap();
        assert_eq!(batch.len(), 2);
        assert_ne!(batch[0], batch[1]);

        // Empty input returns zero vector without panicking.
        let empty = p.embed("").await.unwrap();
        assert_eq!(empty, vec![0.0f32; 16]);

        // Over-length input (> 16 tokens) is truncated cleanly without panicking.
        let long_text = "hello world engram memory rust ".repeat(10);
        let long_vec = p.embed(&long_text).await.unwrap();
        let long_norm: f32 = long_vec.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((long_norm - 1.0).abs() < 1e-5);

        // `from_files` round-trip and `engw_is_fresh` check.
        let dir = tempfile::tempdir().unwrap();
        let engw_file = dir.path().join("tiny.engw");
        let tok_file = dir.path().join("tokenizer.json");
        fs::write(&tok_file, tiny_tokenizer_json()).unwrap();
        fs::write(&engw_file, tiny_engw_bytes()).unwrap();
        assert!(engw_is_fresh(&engw_file, &[&tok_file]));
        let p_file =
            EngwEmbeddingProvider::from_files(&engw_file, &tok_file, "engw/file", 64).unwrap();
        assert_eq!(p_file.embed("hello engram memory").await.unwrap(), v1);
    }

    #[test]
    fn parse_model_max_length_rejects_scientific_notation() {
        assert_eq!(
            parse_model_max_length_str(r#"{"model_max_length": 512}"#),
            Some(512)
        );
        assert_eq!(
            parse_model_max_length_str(r#"{"model_max_length": 256, "other": 1}"#),
            Some(256)
        );
        assert_eq!(
            parse_model_max_length_str(r#"{"model_max_length": 1e30}"#),
            None
        );
        assert_eq!(
            parse_model_max_length_str(r#"{"model_max_length": 512.5}"#),
            None
        );
    }
}
