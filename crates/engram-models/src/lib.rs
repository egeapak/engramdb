//! ML model layer for EngramDB.
//!
//! Confines the ONNX / embedding model stack (`ort`, `fastembed`, `tokenizers`,
//! `hf-hub`, `ndarray`, and the optional Ollama backend) to a single crate:
//!
//! - [`embeddings`] — the `EmbeddingProvider` trait and its ONNX / Ollama impls.
//! - [`nli`] — natural-language-inference contradiction detection plus the
//!   challenge-writing flow that the retrieval layer drives.
//! - [`rerank`] — the cross-encoder `Reranker` trait and its `fastembed` loader.
//! - [`title`] — automatic title generation (keyword extraction or T5-small).
//!
//! Re-exported by the top-level `engramdb` crate under its historical
//! `embeddings` / `nli` / `title` module paths (and `retrieval::reranker` for
//! [`rerank`]).

#[cfg(feature = "engw")]
pub mod custom;
pub mod embeddings;
pub mod integrity;
pub mod nli;
pub mod rerank;
pub mod title;

/// Fail early, and *recoverably*, when the ONNX Runtime is not usable.
///
/// Every ONNX-backed model loader calls this before touching `ort`. Under the
/// default `load-dynamic` strategy the runtime is `dlopen`ed rather than linked,
/// so it can genuinely be absent — and `ort`'s own reaction to that is a panic
/// (`.expect("Failed to load ONNX Runtime dylib")`) that the release profile's
/// `panic = "abort"` turns into a hard process abort, with no `catch_unwind` to
/// save it.
///
/// Returning an `Err` here instead keeps a missing runtime on the same graceful
/// path as a missing model file: `try_new()`-style constructors map it to
/// `None`, the provider resolves to "no embeddings", and retrieval degrades to
/// keyword search exactly as it does offline.
#[cfg(feature = "onnxruntime")]
pub(crate) fn ensure_onnx_runtime() -> anyhow::Result<()> {
    match engram_onnx::runtime_status() {
        Ok(_) => Ok(()),
        Err(reason) => Err(anyhow::anyhow!(reason)),
    }
}

/// Strip the `SessionBuilder` payload from an `ort` builder error.
///
/// ort rc.12 changed the `SessionBuilder` configuration methods to return
/// `Error<SessionBuilder>` (the error carries the builder back so the caller
/// can recover it). That payload is `!Send`/`!Sync`, so propagating it with `?`
/// into an `anyhow::Result` fails `anyhow`'s `Send + Sync` bound. Converting to
/// the unit-payload `ort::Error` (which is `Send + Sync`) via the crate's
/// `From` impl restores `?`-propagation while preserving the error message/code.
#[cfg(feature = "onnxruntime")]
pub(crate) fn erase_builder_err(
    e: ort::Error<ort::session::builder::SessionBuilder>,
) -> ort::Error {
    e.into()
}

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
#[cfg(all(test, feature = "onnxruntime"))]
mod staging {
    #[test]
    #[ignore = "stages the models for a test run; run explicitly"]
    fn stage_default_models() {
        use crate::embeddings::{OnnxProvider, ONNX_ALL_MINILM};
        fn ok<T>(what: &str, r: anyhow::Result<T>) {
            if let Err(e) = r {
                panic!("staging {what} failed: {e:#}");
            }
        }
        ok("the default embedding model", OnnxProvider::new());
        // fp32 L6: embeddings::onnx::tests::fp32_embedding_is_bit_exact.
        ok(
            "the fp32 all-MiniLM-L6-v2 embedding model",
            OnnxProvider::with_model(ONNX_ALL_MINILM),
        );
        ok(
            "the default NLI model",
            crate::nli::OnnxNliProvider::new(crate::nli::DEFAULT_NLI_MODEL.repo),
        );
        // The NLI tests in nli::onnx and retrieval::engine load this repo.
        ok(
            "the cross-encoder NLI model",
            crate::nli::OnnxNliProvider::new("cross-encoder/nli-deberta-v3-xsmall"),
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
