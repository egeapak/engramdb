//! T5-small title generator for abstractive summarization, on the
//! `engram-burn` engine.
//!
//! Downloads the T5-small export from the HuggingFace Hub on first use
//! ([`DEFAULT_T5_MODEL`] = `Xenova/t5-small` int8, ~74 MB), caches it in the
//! unified EngramDB model cache directory, and generates on a blocking
//! thread (`spawn_blocking`) since inference is CPU-bound.
//!
//! The model produces a short summary of the input text, which is then
//! truncated to a few words for use as a title. Measured agreement with ONNX
//! Runtime (used in 0.9 and earlier) and speed: `docs/contributors/burn-inference.md`.

use super::TitleGenerator;
use anyhow::{Context, Result};
use async_trait::async_trait;
use engram_burn::t5::{T5Files, T5};
use std::sync::Arc;

/// Location of a T5-small export on the HuggingFace Hub.
///
/// The encoder and decoder must be the Optimum-style export with the
/// non-merged, no-KV-cache decoder, with int8 or uint8 `MatMulInteger`
/// weights (what [`engram_burn::t5`] reads).
#[derive(Debug, Clone, Copy)]
pub struct T5ModelSpec {
    /// HuggingFace repo id (e.g. `"Xenova/t5-small"`).
    pub repo: &'static str,
    /// Encoder ONNX path within the repo.
    pub encoder_file: &'static str,
    /// Decoder ONNX path within the repo (non-merged, no past).
    pub decoder_file: &'static str,
    /// Tokenizer JSON path within the repo.
    pub tokenizer_file: &'static str,
}

/// `Xenova/t5-small`: the int8 dynamic-quantized export (canonical
/// transformers.js repo). ONNX files under `onnx/` (~74 MB total).
pub const T5_XENOVA_Q: T5ModelSpec = T5ModelSpec {
    repo: "Xenova/t5-small",
    encoder_file: "onnx/encoder_model_quantized.onnx",
    decoder_file: "onnx/decoder_model_quantized.onnx",
    tokenizer_file: "tokenizer.json",
};

/// Default T5-small model used by [`T5TitleGenerator::new`]: [`T5_XENOVA_Q`].
/// Chosen over the fp32 `optimum/t5-small` (~376 MB) after an A/B run:
/// equivalent title quality at a fifth of the size.
pub const DEFAULT_T5_MODEL: T5ModelSpec = T5_XENOVA_Q;

/// Every T5 spec this crate knows. T5 is selected by `title.strategy`, not by
/// a model string, so this exists for repo-id attribution rather than config
/// resolution.
pub const ALL_T5_SPECS: &[T5ModelSpec] = &[T5_XENOVA_Q];

/// Maximum number of input tokens.
const MAX_INPUT_TOKENS: usize = 128;

/// Maximum number of output tokens to generate.
const MAX_OUTPUT_TOKENS: usize = 16;

/// Words kept from the generated summary.
const TITLE_WORDS: usize = 6;

/// T5-small title generator.
///
/// The encoder reads the input once; the decoder then generates title tokens
/// greedily, one at a time.
pub struct T5TitleGenerator {
    model: Arc<T5>,
}

impl T5TitleGenerator {
    /// Load [`DEFAULT_T5_MODEL`] on every CPU, downloading it unless cached.
    pub fn new() -> Result<Self> {
        Self::with_spec(&DEFAULT_T5_MODEL, None)
    }

    /// Load `spec` with `threads` threads per call (`None` = every CPU).
    ///
    /// A pool of generators must keep `pool_size × threads ≤ cores` or the
    /// members oversubscribe the CPU and every one gets slower; the pool
    /// builder sizes `threads` down accordingly.
    pub fn with_spec(spec: &T5ModelSpec, threads: Option<usize>) -> Result<Self> {
        let paths = crate::hub::fetch(
            &format!("T5 model '{}'", spec.repo),
            spec.repo,
            &[
                spec.encoder_file,
                spec.decoder_file,
                "config.json",
                spec.tokenizer_file,
            ],
        )?;
        let mut model = T5::load(&T5Files {
            encoder: &paths[0],
            decoder: &paths[1],
            config: &paths[2],
            tokenizer: &paths[3],
        })
        .with_context(|| format!("load T5 model '{}'", spec.repo))?;
        if let Some(n) = threads {
            model.set_threads(n.max(1));
        }
        Ok(Self {
            model: Arc::new(model),
        })
    }

    /// Another generator over the same model, with its own thread team
    /// ([`T5::share`]): a title pool member without a second copy of the
    /// weights and the tokenizer.
    pub fn share(&self) -> Self {
        Self {
            model: Arc::new(self.model.share()),
        }
    }

    /// [`Self::new`], `None` (with a warning) when the model cannot load.
    pub fn try_new() -> Option<Self> {
        Self::try_with_threads(None)
    }

    /// [`DEFAULT_T5_MODEL`] with `threads` threads per call, `None` (with a
    /// warning) when the model cannot load. Builds pooled members.
    pub fn try_with_threads(threads: Option<usize>) -> Option<Self> {
        match Self::with_spec(&DEFAULT_T5_MODEL, threads) {
            Ok(gen) => Some(gen),
            Err(e) => {
                tracing::warn!("T5 title generator unavailable: {e:#}");
                None
            }
        }
    }
}

/// The encoder input: `summarize: <text>`, at most [`MAX_INPUT_TOKENS`].
///
/// When truncation fires it cuts the trailing `</s>` the tokenizer appended,
/// but T5 is trained on EOS-terminated inputs (standard HF truncation keeps
/// EOS), so the last slot is set back to EOS.
fn input_ids(model: &T5, text: &str) -> Result<Vec<u32>> {
    let encoding = model
        .tokenizer()
        .encode(format!("summarize: {text}"), true)
        .map_err(|e| anyhow::anyhow!("T5 tokenization failed: {e}"))?;
    let mut ids: Vec<u32> = encoding.get_ids().to_vec();
    if ids.len() > MAX_INPUT_TOKENS {
        ids.truncate(MAX_INPUT_TOKENS);
        if let Some(last) = ids.last_mut() {
            *last = model.config().eos_token_id;
        }
    }
    Ok(ids)
}

/// Generate a title synchronously (blocking).
fn generate_sync(model: &T5, text: &str) -> Result<String> {
    let ids = input_ids(model, text)?;
    let tokens = model.generate(&ids, MAX_OUTPUT_TOKENS)?;
    let decoded = model
        .tokenizer()
        .decode(&tokens, true)
        .map_err(|e| anyhow::anyhow!("T5 decoding failed: {e}"))?;
    let words: Vec<&str> = decoded.split_whitespace().take(TITLE_WORDS).collect();
    Ok(words.join(" "))
}

#[async_trait]
impl TitleGenerator for T5TitleGenerator {
    async fn generate(&self, text: &str) -> Result<String> {
        let model = Arc::clone(&self.model);
        let text = text.to_string();
        tokio::task::spawn_blocking(move || generate_sync(&model, &text))
            .await
            .context("T5 title generation task panicked")?
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load() -> Option<T5TitleGenerator> {
        engram_test_support::model_or_skip("default T5 model", T5TitleGenerator::new())
    }

    /// A long input is cut at the input cap and still ends with EOS.
    #[test]
    fn long_input_is_truncated_and_ends_with_eos() {
        let Some(gen) = load() else { return };
        let ids = input_ids(&gen.model, &"word ".repeat(500)).unwrap();
        assert_eq!(ids.len(), MAX_INPUT_TOKENS);
        assert_eq!(*ids.last().unwrap(), gen.model.config().eos_token_id);
        let short = input_ids(&gen.model, "fix the build").unwrap();
        assert!(short.len() < MAX_INPUT_TOKENS);
        assert_eq!(*short.last().unwrap(), gen.model.config().eos_token_id);
    }

    /// The tokens generated for 10 eval memories, pinned by digest. A change
    /// to a kernel's rounding (a norm, a dot product) flips greedy decoding on
    /// some inputs: a SIMD `rms_norm` once changed these 10 of the 60 eval
    /// titles. A performance change must keep this digest; a deliberate
    /// numerical change updates it and says so.
    #[test]
    fn eval_titles_are_pinned() {
        use sha2::{Digest, Sha256};
        const PINNED: &str = "741d557218fd299f2d8a6c23ba21ef3132486440e2f0e713fcb0e46adbb96409";
        let Some(gen) = load() else { return };
        let data: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../examples/data/embed_eval.json"
            ))
            .unwrap(),
        )
        .unwrap();
        let s = |v: &serde_json::Value, k: &str| v[k].as_str().unwrap_or("").to_string();
        let mut hasher = Sha256::new();
        let mut titles = Vec::new();
        let memories = data["memories"].as_array().unwrap();
        // The 10 memories a rounding change flipped (one T5 call each; all
        // 60 timed out under coverage instrumentation).
        for &i in &[6usize, 23, 24, 25, 29, 32, 34, 41, 53, 54] {
            let m = &memories[i];
            let text = format!("{} {}", s(m, "summary"), s(m, "content"));
            let ids = input_ids(&gen.model, &text).unwrap();
            let tokens = gen.model.generate(&ids, MAX_OUTPUT_TOKENS).unwrap();
            for t in &tokens {
                hasher.update(t.to_le_bytes());
            }
            hasher.update(u32::MAX.to_le_bytes());
            titles.push(gen.model.tokenizer().decode(&tokens, true).unwrap());
        }
        let digest = engram_types::hex::lower_hex(&hasher.finalize());
        assert_eq!(digest, PINNED, "generated titles changed:\n{titles:#?}");
    }

    /// A title is a few words, and the same text always gives the same title.
    /// A pool member made by `share` gives the same titles as the generator
    /// it shares the model with.
    #[tokio::test]
    async fn a_shared_member_gives_the_same_titles() {
        let Some(gen) = load() else { return };
        let member = gen.share();
        for text in [
            "The daemon loads each model once and serves every session over a Unix socket.",
            "Never compare paths textually: canonicalize them or compute the project id.",
        ] {
            let (a, b) = tokio::join!(gen.generate(text), member.generate(text));
            assert_eq!(a.unwrap(), b.unwrap());
        }
    }

    #[tokio::test]
    async fn titles_are_short_and_deterministic() {
        let Some(gen) = load() else { return };
        let text = "The daemon loads each model once and serves every session over a \
                    Unix socket; a heartbeat keeps it alive while any session is connected.";
        let a = gen.generate(text).await.unwrap();
        let b = gen.generate(text).await.unwrap();
        assert_eq!(a, b);
        assert!(!a.is_empty());
        assert!(a.split_whitespace().count() <= TITLE_WORDS, "{a}");
    }
}
