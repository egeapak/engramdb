//! ML model layer for EngramDB.
//!
//! Confines the model stack (the `engram-burn` engine, `hf-hub` downloads,
//! and the optional Ollama backend) to a single crate:
//!
//! - [`embeddings`] — the `EmbeddingProvider` trait and its local / Ollama impls.
//! - [`nli`] — natural-language-inference contradiction detection plus the
//!   challenge-writing flow that the retrieval layer drives.
//! - [`rerank`] — the cross-encoder `Reranker` trait and its local loader.
//! - [`title`] — automatic title generation (keyword extraction or T5-small).
//!
//! Every local model runs on `engram-burn` (Rust kernels) and reads the same
//! ONNX exports from the model cache that ONNX Runtime ran in 0.9 and earlier.
//!
//! Re-exported by the top-level `engramdb` crate under its historical
//! `embeddings` / `nli` / `title` module paths (and `retrieval::reranker` for
//! [`rerank`]).

#[cfg(feature = "engw")]
pub mod custom;
pub mod embeddings;
#[cfg(feature = "burn")]
mod hub;
pub mod integrity;
pub mod nli;
pub mod rerank;
pub mod title;

// Test isolation: link `engram-test-support` so its `#[ctor]` redirects the
// global data/config dirs before any test runs (the nli/challenge tests build
// real `MemoryStore`s). The `arm()` reference prevents dead-stripping.
#[cfg(test)]
#[ctor::ctor(unsafe)]
fn arm_test_isolation() {
    engram_test_support::arm();
}

/// The `#[ctor]` above really ran in this test binary: the product resolves
/// its data and config dirs under the temp dir, never the user's.
#[cfg(test)]
#[test]
fn the_data_and_config_dirs_are_isolated() {
    engram_test_support::assert_isolated(
        &engram_storage::paths::global_data_dir().unwrap(),
        &engram_storage::paths::global_config_dir().unwrap(),
    );
}

/// The one process that may download models: run it before the suite
/// (`--run-ignored only -E 'test(=staging::stage_default_models)'`) so no two
/// test processes download the same files at once, which is the suspected
/// cause of the "model-load race". It loads, one after another, with the
/// fallible constructors, every model a test loads, and fails with the cause
/// of the first that does not load. A test that loads a new model must add it
/// here.
#[cfg(all(test, feature = "burn"))]
mod staging {
    #[test]
    #[ignore = "stages the models for a test run; run explicitly"]
    fn stage_default_models() {
        use crate::embeddings::{BurnProvider, BURN_ALL_MINILM_L6_U8};
        fn ok<T>(what: &str, r: anyhow::Result<T>) {
            if let Err(e) = r {
                panic!("staging {what} failed: {e:#}");
            }
        }
        ok("the default embedding model", BurnProvider::new());
        ok(
            "the all-MiniLM-L6-v2 embedding model",
            BurnProvider::with_model(BURN_ALL_MINILM_L6_U8, None),
        );
        ok(
            "the default NLI model",
            crate::nli::LocalNliProvider::new(crate::nli::DEFAULT_NLI_MODEL.repo),
        );
        ok(
            "the default T5 title model",
            crate::title::t5::T5TitleGenerator::new(),
        );
        ok(
            "the default reranker",
            crate::rerank::LocalReranker::load(engram_types::DEFAULT_RERANK_MODEL),
        );
    }
}
