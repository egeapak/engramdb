//! Embedding provider on the `engram-burn` engine: the uint8 MiniLM models
//! run on Rust kernels instead of ONNX Runtime.
//!
//! It reads the same files from the same model cache as the ONNX Runtime
//! path ([`super::onnx::ONNX_ALL_MINILM_L12_U8`] and its L6 sibling), with
//! the same tokenizer settings and pooling, so the vectors are the same
//! model's vectors. They are not bit-identical to ONNX Runtime's: a
//! quantized model's rounding depends on the engine (ONNX Runtime's own
//! optimization levels and batch sizes differ from each other by as much).
//! Measured agreement and speed: `docs/contributors/burn-inference.md`.
//!
//! The model id is the ONNX spec's (`onnx/all-MiniLM-L12-v2-u8`): the id
//! names the model, and switching the engine does not change what a stored
//! vector means, so it does not call for a reindex.

use super::{EmbeddingError, EmbeddingProvider};
use anyhow::{Context, Result};
use async_trait::async_trait;
use engram_burn::embed::ModelFiles;
use engram_burn::{Embedder, Pooling};
use std::sync::Arc;

/// A model the Burn engine can run.
#[derive(Debug, Clone, Copy)]
pub struct BurnModelSpec {
    /// HuggingFace repo the files are cached under.
    pub repo: &'static str,
    /// The ONNX weights file within the repo.
    pub model_file: &'static str,
    pub dimensions: usize,
    pub max_tokens: usize,
    /// Model name, persisted as `onnx/<name>` (see the module docs).
    pub name: &'static str,
}

impl BurnModelSpec {
    /// Whether every file is already in the model cache.
    pub fn is_cached(&self) -> bool {
        engram_storage::paths::hf_repo_cached(self.repo)
    }

    pub fn model_id(&self) -> String {
        format!("onnx/{}", self.name)
    }
}

/// all-MiniLM-L12-v2 uint8: the files of `ONNX_ALL_MINILM_L12_U8`.
pub const BURN_ALL_MINILM_L12_U8: BurnModelSpec = BurnModelSpec {
    repo: "Xenova/all-MiniLM-L12-v2",
    model_file: "onnx/model_uint8.onnx",
    dimensions: 384,
    max_tokens: 256,
    name: "all-MiniLM-L12-v2-u8",
};

/// all-MiniLM-L6-v2 uint8: the files of `ONNX_ALL_MINILM_L6_U8`.
pub const BURN_ALL_MINILM_L6_U8: BurnModelSpec = BurnModelSpec {
    repo: "Xenova/all-MiniLM-L6-v2",
    model_file: "onnx/model_uint8.onnx",
    dimensions: 384,
    max_tokens: 256,
    name: "all-MiniLM-L6-v2-u8",
};

/// Every model the Burn engine runs.
pub const ALL_BURN_EMBEDDING_SPECS: &[BurnModelSpec] =
    &[BURN_ALL_MINILM_L12_U8, BURN_ALL_MINILM_L6_U8];

/// An embedding model on the Burn engine.
pub struct BurnProvider {
    model: Arc<Embedder>,
    spec: BurnModelSpec,
}

impl BurnProvider {
    /// Loads `spec` from the model cache (downloading it unless offline).
    /// `threads` is how many threads one embedding call uses (`None` = the
    /// number of CPUs, or `ENGRAMDB_BURN_THREADS`).
    pub fn with_model(spec: BurnModelSpec, threads: Option<usize>) -> Result<Self> {
        let cache_dir =
            engram_storage::paths::model_cache_dir().map_err(|e| anyhow::anyhow!("{e}"))?;
        if engram_storage::paths::offline_enabled() && !spec.is_cached() {
            anyhow::bail!(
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
        let fetch = |file: &str| -> Result<std::path::PathBuf> {
            let path = repo
                .get(file)
                .with_context(|| format!("fetch {}/{file}", spec.repo))?;
            crate::integrity::verify(spec.repo, file, &path)?;
            Ok(path)
        };
        let onnx = fetch(spec.model_file)?;
        let config = fetch("config.json")?;
        let tokenizer = fetch("tokenizer.json")?;
        let tokenizer_config = fetch("tokenizer_config.json")?;
        let special_tokens_map = fetch("special_tokens_map.json")?;
        let files = ModelFiles {
            onnx: &onnx,
            config: &config,
            tokenizer: &tokenizer,
            tokenizer_config: &tokenizer_config,
            special_tokens_map: &special_tokens_map,
        };
        let mut model = Embedder::load(&files, spec.max_tokens, Pooling::Mean)
            .with_context(|| format!("load embedding model '{}' on the Burn engine", spec.name))?;
        if let Some(n) = threads {
            model.set_threads(n.max(1));
        }
        if model.dimensions() != spec.dimensions {
            anyhow::bail!(
                "model '{}' has {} dimensions, expected {}",
                spec.name,
                model.dimensions(),
                spec.dimensions
            );
        }
        Ok(Self {
            model: Arc::new(model),
            spec,
        })
    }

    /// [`Self::with_model`], `None` when the model cannot load.
    pub fn try_with_model(spec: BurnModelSpec, threads: Option<usize>) -> Option<Self> {
        match Self::with_model(spec, threads) {
            Ok(p) => Some(p),
            Err(e) => {
                tracing::debug!("Burn embedding model unavailable: {e:#}");
                None
            }
        }
    }
}

#[async_trait]
impl EmbeddingProvider for BurnProvider {
    async fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let mut v = self.embed_batch(&[text]).await?;
        v.pop()
            .ok_or_else(|| EmbeddingError::Failed("No embedding returned".to_string()).into())
    }

    async fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let texts: Vec<String> = texts.iter().map(|t| t.to_string()).collect();
        let model = Arc::clone(&self.model);
        // CPU-bound: keep it off the async runtime. The engine embeds each
        // text at its own length with its own quantization ranges, so a
        // text's vector does not depend on the batch it is in, and its
        // memory grows with the batch's total tokens, not batch × longest
        // (the reason the ONNX Runtime path caps a run at 8 texts).
        tokio::task::spawn_blocking(move || {
            let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
            model.embed(&refs).context("Failed to generate embeddings")
        })
        .await
        .context("Task panicked")?
    }

    fn dimensions(&self) -> usize {
        self.spec.dimensions
    }

    fn max_tokens(&self) -> usize {
        self.spec.max_tokens
    }

    fn model_id(&self) -> String {
        self.spec.model_id()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        dot / (na * nb)
    }

    /// Short, medium and over-length texts (the last one is truncated at
    /// 256 tokens), so every code path of the forward pass runs.
    fn texts() -> Vec<String> {
        let long = "The daemon loads each model once and serves every session over a Unix socket; \
                    a heartbeat keeps it alive while any session is connected. "
            .repeat(30);
        vec![
            "auth token refresh".to_string(),
            "How do we run the test suite?".to_string(),
            "Never compare paths textually: canonicalize them or compute the project id, \
             because the MCP entry passes `.` while the registry holds the absolute path."
                .to_string(),
            "Schema migration rebuilds the memories table from the markdown files, so any \
             relation that must survive it has to live in those files."
                .to_string(),
            long,
        ]
    }

    fn load(threads: Option<usize>) -> Option<BurnProvider> {
        engram_test_support::model_or_skip(
            "Burn embedding model all-MiniLM-L12-v2 (uint8)",
            BurnProvider::with_model(BURN_ALL_MINILM_L12_U8, threads),
        )
    }

    /// The engine's vectors are the ONNX Runtime model's vectors up to
    /// quantization rounding: as close as ONNX Runtime's own vectors are to
    /// each other across batch sizes (measured min 0.989 there, 0.991 here).
    #[cfg(feature = "onnxruntime")]
    #[tokio::test]
    async fn burn_agrees_with_onnx_runtime() {
        let Some(burn) = load(None) else { return };
        let onnx = engram_test_support::require_model!(
            "ONNX model all-MiniLM-L12-v2 (uint8)",
            super::super::OnnxProvider::with_model(super::super::ONNX_ALL_MINILM_L12_U8)
        );
        assert_eq!(
            burn.model_id(),
            onnx.model_id(),
            "one model, one id: no reindex on an engine switch"
        );
        assert_eq!(burn.dimensions(), onnx.dimensions());
        for t in texts() {
            let a = burn.embed(&t).await.unwrap();
            let b = onnx.embed(&t).await.unwrap();
            let c = cosine(&a, &b);
            assert!(c > 0.985, "cosine {c} for {:?}", &t[..t.len().min(40)]);
        }
    }

    /// A text's vector does not depend on the batch it is embedded in.
    #[tokio::test]
    async fn a_text_embeds_the_same_alone_and_in_a_batch() {
        let Some(p) = load(None) else { return };
        let texts = texts();
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let batch = p.embed_batch(&refs).await.unwrap();
        for (t, v) in texts.iter().zip(&batch) {
            assert_eq!(&p.embed(t).await.unwrap(), v);
        }
    }

    /// Each output is summed by one thread in a fixed order, so the thread
    /// count does not change a single bit.
    #[tokio::test]
    async fn the_thread_count_does_not_change_the_vectors() {
        let Some(one) = load(Some(1)) else { return };
        let Some(three) = load(Some(3)) else { return };
        for t in texts() {
            assert_eq!(one.embed(&t).await.unwrap(), three.embed(&t).await.unwrap());
        }
    }

    #[tokio::test]
    async fn related_texts_are_closer_than_unrelated_ones() {
        let Some(p) = load(None) else { return };
        let q = p.embed("how to run tests").await.unwrap();
        let near = p
            .embed("Run the test suite with cargo nextest")
            .await
            .unwrap();
        let far = p
            .embed("The dashboard draws the memory graph on a canvas")
            .await
            .unwrap();
        assert!(cosine(&q, &near) > cosine(&q, &far));
        let n: f32 = q.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((n - 1.0).abs() < 1e-3, "vectors are normalized, norm {n}");
    }
}
