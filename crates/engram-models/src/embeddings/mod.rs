//! Embedding provider abstraction and implementations.
//!
//! This module provides a trait-based interface for text embedding generation,
//! along with an ONNX-based implementation using the fastembed crate.

#[cfg(feature = "burn")]
mod burn;
mod chunking;
#[cfg(feature = "engw")]
mod engw;
#[cfg(feature = "ollama")]
mod ollama;
#[cfg(feature = "onnxruntime")]
mod onnx;
mod pool;

#[cfg(feature = "burn")]
pub use burn::{
    BurnModelSpec, BurnProvider, ALL_BURN_EMBEDDING_SPECS, BURN_ALL_MINILM_L12_U8,
    BURN_ALL_MINILM_L6_U8,
};
pub use chunking::chunk_text;
#[cfg(feature = "engw")]
pub use engw::{
    EngwEmbeddingProvider, EngwModelSpec, ALL_ENGW_EMBEDDING_SPECS, ENGW_ALL_MINILM_L12_U8,
    ENGW_ALL_MINILM_L6_U8,
};
#[cfg(feature = "ollama")]
pub use ollama::{
    OllamaModelSpec, OllamaProvider, ALL_MINILM, MXBAI_EMBED_LARGE, NOMIC_EMBED_TEXT,
};
#[cfg(feature = "onnxruntime")]
pub use onnx::{
    HfModelFile, OnnxModelSpec, OnnxProvider, ALL_ONNX_EMBEDDING_SPECS, DEFAULT_ONNX_EMBEDDING,
    ONNX_ALL_MINILM, ONNX_ALL_MINILM_L12, ONNX_ALL_MINILM_L12_Q, ONNX_ALL_MINILM_L12_U8,
    ONNX_ALL_MINILM_L6_U8, ONNX_ALL_MINILM_Q, ONNX_ARCTIC_S_Q, ONNX_ARCTIC_XS, ONNX_ARCTIC_XS_Q,
    ONNX_BGE_LARGE_EN_Q, ONNX_BGE_SMALL_EN_Q, ONNX_GTE_LARGE_EN_Q, ONNX_MXBAI_EMBED_LARGE,
    ONNX_MXBAI_EMBED_LARGE_Q, ONNX_NOMIC_EMBED_TEXT, ONNX_NOMIC_EMBED_TEXT_Q,
};
pub use pool::PooledEmbeddingProvider;

use anyhow::Result;
use async_trait::async_trait;

/// Error types for embedding operations.
#[derive(Debug, thiserror::Error)]
pub enum EmbeddingError {
    /// Embedding model is unavailable or failed to initialize.
    #[error("Embedding model unavailable: {0}")]
    Unavailable(String),

    /// Embedding generation failed.
    #[error("Embedding failed: {0}")]
    Failed(String),
}

/// Trait for text embedding providers.
///
/// Implementations should be thread-safe (Send + Sync) to allow
/// concurrent embedding generation.
#[async_trait]
pub trait EmbeddingProvider: Send + Sync {
    /// Generate an embedding for a single text input.
    ///
    /// # Arguments
    /// * `text` - The text to embed
    ///
    /// # Returns
    /// A vector of floats representing the embedding, or an error.
    async fn embed(&self, text: &str) -> Result<Vec<f32>>;

    /// Generate embeddings for multiple text inputs in a batch.
    ///
    /// Batch processing is typically more efficient than calling `embed`
    /// multiple times sequentially.
    ///
    /// # Arguments
    /// * `texts` - A slice of text strings to embed
    ///
    /// # Returns
    /// A vector of embeddings (one per input text), or an error.
    async fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>>;

    /// Get the dimensionality of embeddings produced by this provider.
    ///
    /// # Returns
    /// The number of dimensions in each embedding vector.
    fn dimensions(&self) -> usize;

    /// Get the maximum number of input tokens this provider supports.
    ///
    /// Text longer than this will be silently truncated by the model.
    /// Use this to chunk text before embedding.
    fn max_tokens(&self) -> usize;

    /// Stable identifier of the embedding model (e.g. `onnx/all-MiniLM-L6-v2`
    /// vs `onnx/all-MiniLM-L6-v2-q`, or `ollama/<model>`).
    ///
    /// Persisted with the store's embeddings so a later model swap is
    /// detectable; distinct fp32 vs int8 ids are required so quantization
    /// changes are caught.
    fn model_id(&self) -> String;
}
