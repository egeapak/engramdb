//! The local embedding provider: the uint8 MiniLM models on the
//! `engram-burn` engine (Rust kernels, no native runtime).
//!
//! It reads the ONNX export's weights from the model cache, with the
//! model's own tokenizer settings and mean pooling. Measured agreement with
//! ONNX Runtime (which EngramDB used in 0.9 and earlier) and speed:
//! `docs/contributors/burn-inference.md`.
//!
//! The model id is `onnx/<name>` (`onnx/all-MiniLM-L12-v2-u8`): the id names
//! the model file, which did not change when the engine did, so stores
//! embedded by the ONNX Runtime builds keep their fingerprint and need no
//! reindex.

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

/// all-MiniLM-L12-v2 uint8 (`Xenova/all-MiniLM-L12-v2`,
/// `onnx/model_uint8.onnx`, ~33 MB). **The default** ([`DEFAULT_EMBEDDING`]).
pub const BURN_ALL_MINILM_L12_U8: BurnModelSpec = BurnModelSpec {
    repo: "Xenova/all-MiniLM-L12-v2",
    model_file: "onnx/model_uint8.onnx",
    dimensions: 384,
    max_tokens: 256,
    name: "all-MiniLM-L12-v2-u8",
};

/// all-MiniLM-L6-v2 uint8 (`Xenova/all-MiniLM-L6-v2`,
/// `onnx/model_uint8.onnx`, ~22 MB): the 6-layer sibling, for
/// `provider = "all-minilm-l6"`.
pub const BURN_ALL_MINILM_L6_U8: BurnModelSpec = BurnModelSpec {
    repo: "Xenova/all-MiniLM-L6-v2",
    model_file: "onnx/model_uint8.onnx",
    dimensions: 384,
    max_tokens: 256,
    name: "all-MiniLM-L6-v2-u8",
};

/// The default embedding model (single source of truth, like
/// `DEFAULT_NLI_MODEL` and `DEFAULT_T5_MODEL`). Why L12 uint8:
/// `docs/contributors/embedding-model-alternatives.md` (R1, R6).
pub const DEFAULT_EMBEDDING: BurnModelSpec = BURN_ALL_MINILM_L12_U8;

/// Every local embedding model, for attributing a cached model directory
/// back to a spec.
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
        let paths = crate::hub::fetch(
            &format!("embedding model '{}'", spec.name),
            spec.repo,
            &[
                spec.model_file,
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
            ],
        )?;
        let [onnx, config, tokenizer, tokenizer_config, special_tokens_map] = &paths[..] else {
            unreachable!("five files requested");
        };
        let files = ModelFiles {
            onnx,
            config,
            tokenizer,
            tokenizer_config,
            special_tokens_map,
        };
        let mut model = Embedder::load(&files, spec.max_tokens, Pooling::Mean)
            .with_context(|| format!("load embedding model '{}'", spec.name))?;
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

    /// The default model ([`DEFAULT_EMBEDDING`]) on every CPU.
    pub fn new() -> Result<Self> {
        Self::with_model(DEFAULT_EMBEDDING, None)
    }

    /// [`Self::new`], `None` when the model cannot load.
    pub fn try_new() -> Option<Self> {
        Self::try_with_model(DEFAULT_EMBEDDING, None)
    }

    /// [`Self::with_model`], `None` when the model cannot load.
    pub fn try_with_model(spec: BurnModelSpec, threads: Option<usize>) -> Option<Self> {
        match Self::with_model(spec, threads) {
            Ok(p) => Some(p),
            Err(e) => {
                tracing::debug!("embedding model unavailable: {e:#}");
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
        // (ONNX Runtime's padded batches had to be capped at 8 texts).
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

    /// Each text is embedded on its own quantization ranges.
    fn batch_invariant(&self) -> bool {
        true
    }

    fn share_weights(&self) -> Option<Arc<dyn EmbeddingProvider>> {
        Some(Arc::new(Self {
            model: Arc::new(self.model.share()),
            spec: self.spec,
        }))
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

    /// A pool member that shares the weights (`share_weights`) embeds every
    /// text to the same bits as the provider it was made from, and runs on
    /// its own thread team of the same size.
    #[tokio::test]
    async fn a_shared_member_embeds_the_same_vectors() {
        let Some(p) = load(Some(2)) else { return };
        let member = p
            .share_weights()
            .expect("the Burn provider shares its weights");
        assert_eq!(member.model_id(), p.model_id());
        assert_eq!(member.dimensions(), p.dimensions());
        let texts = texts();
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        // At once, as two pool members run.
        let (a, b) = tokio::join!(p.embed_batch(&refs), member.embed_batch(&refs));
        assert_eq!(a.unwrap(), b.unwrap());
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
