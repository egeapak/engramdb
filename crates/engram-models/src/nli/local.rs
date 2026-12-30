//! The local NLI provider: the uint8 `nli-deberta-v3-xsmall`
//! cross-encoder on the `engram-burn` engine.
//!
//! Downloads the model, its config and tokenizer from the HuggingFace Hub
//! into the model cache, and classifies on a blocking thread (`spawn_blocking`)
//! since inference is CPU-bound. Measured agreement with ONNX Runtime (used
//! in 0.9 and earlier) and speed: `docs/contributors/burn-inference.md`.

use super::{NliProvider, NliResult};
use anyhow::{Context, Result};
use async_trait::async_trait;
use engram_burn::nli::{NliFiles, NliModel};
use std::sync::Arc;

/// ONNX file loaded for a custom `[nli].model` repository (opt-in through
/// `[security] allow_custom_model_repos`): the uint8 export, in the layout
/// the Xenova repositories use.
const MODEL_FILE: &str = "onnx/model_quantized.onnx";

/// Tokenizer file path within the repository.
const TOKENIZER_FILE: &str = "tokenizer.json";

/// Location of an NLI cross-encoder on the HuggingFace Hub. The label order
/// must be {0: contradiction, 1: entailment, 2: neutral} (the
/// [`IDX_*`](IDX_CONTRADICTION) constants); the Xenova mirror keeps the
/// original `cross-encoder` order.
#[derive(Debug, Clone, Copy)]
pub struct NliModelSpec {
    /// HuggingFace repo id.
    pub repo: &'static str,
    /// ONNX model path within the repo.
    pub model_file: &'static str,
    /// Tokenizer JSON path within the repo.
    pub tokenizer_file: &'static str,
}

/// `Xenova/nli-deberta-v3-xsmall`, uint8-quantized (~83 MB).
pub const NLI_DEBERTA_XSMALL_Q: NliModelSpec = NliModelSpec {
    repo: "Xenova/nli-deberta-v3-xsmall",
    model_file: "onnx/model_quantized.onnx",
    tokenizer_file: "tokenizer.json",
};

/// Default NLI model (single source of truth, mirrors `DEFAULT_T5_MODEL`).
/// `NliConfig::default().model` must equal `DEFAULT_NLI_MODEL.repo`.
pub const DEFAULT_NLI_MODEL: NliModelSpec = NLI_DEBERTA_XSMALL_Q;

/// Every NLI spec this crate knows, for callers that need to map a repo id
/// back to a spec (e.g. attributing a cached model directory to a model).
///
/// This is the list of repositories a project's `[nli].model` may select.
/// The core's model policy (`engramdb::ops::model_policy`) refuses any other
/// repository unless the global config sets
/// `[security] allow_custom_model_repos = true`; only then is an unlisted
/// repo loaded, with generic filenames. This crate's loaders do not check
/// the policy themselves (benchmarks and examples load by explicit name), so
/// production code must reach them through `ops`.
///
/// The fp32 `cross-encoder/nli-deberta-v3-xsmall` was listed in 0.9 and earlier; the
/// local engine runs only the uint8 export.
pub const ALL_NLI_SPECS: &[NliModelSpec] = &[NLI_DEBERTA_XSMALL_Q];

/// Model output label ordering:
/// - Index 0: contradiction
/// - Index 1: entailment
/// - Index 2: neutral
const IDX_CONTRADICTION: usize = 0;
const IDX_ENTAILMENT: usize = 1;
const IDX_NEUTRAL: usize = 2;

/// The local NLI provider (DeBERTa-v3 xsmall cross-encoder).
///
/// Classifies sentence pairs as entailment, neutral, or contradiction. Pairs
/// are truncated at 512 tokens, the longer side first: attention is O(n²),
/// so one multi-KB summary would otherwise stall every check, and scores
/// past the training length are noise.
pub struct LocalNliProvider {
    model: Arc<NliModel>,
}

impl LocalNliProvider {
    /// Load the NLI model of `model_repo`, downloading it unless cached.
    ///
    /// Files are cached in the unified EngramDB model cache directory
    /// (`<cache_dir>/engramdb/models/`). A known repo loads its spec's file;
    /// any other repo loads [`MODEL_FILE`].
    pub fn new(model_repo: &str) -> Result<Self> {
        let spec = ALL_NLI_SPECS.iter().find(|s| s.repo == model_repo);
        let (model_file, tokenizer_file) = spec
            .map(|s| (s.model_file, s.tokenizer_file))
            .unwrap_or((MODEL_FILE, TOKENIZER_FILE));
        Self::build(model_repo, model_file, tokenizer_file, None)
    }

    /// Load from an explicit [`NliModelSpec`], with `threads` threads per
    /// call (`None` = every CPU).
    pub fn with_spec(spec: &NliModelSpec, threads: Option<usize>) -> Result<Self> {
        Self::build(spec.repo, spec.model_file, spec.tokenizer_file, threads)
    }

    fn build(
        repo: &str,
        model_file: &str,
        tokenizer_file: &str,
        threads: Option<usize>,
    ) -> Result<Self> {
        let paths = crate::hub::fetch(
            &format!("NLI model '{repo}'"),
            repo,
            &[model_file, "config.json", tokenizer_file],
        )?;
        let mut model = NliModel::load(&NliFiles {
            onnx: &paths[0],
            config: &paths[1],
            tokenizer: &paths[2],
        })
        .with_context(|| format!("load NLI model '{repo}'"))?;
        // `[nli].model` is a free-form config string: a repo that is not a
        // 3-class NLI cross-encoder would otherwise fail on every call.
        // Label ORDER cannot be verified here; see the IDX_* contract above.
        if model.labels() < 3 {
            anyhow::bail!(
                "NLI model produces {} logits per pair, expected 3 \
                 (contradiction/entailment/neutral) — is [nli].model an NLI cross-encoder?",
                model.labels()
            );
        }
        if let Some(n) = threads {
            model.set_threads(n.max(1));
        }
        Ok(Self {
            model: Arc::new(model),
        })
    }

    /// [`Self::new`], `None` (with a warning) when the model cannot load.
    pub fn try_new(model_repo: &str) -> Option<Self> {
        match Self::new(model_repo) {
            Ok(provider) => Some(provider),
            Err(e) => {
                tracing::warn!("NLI provider unavailable: {e:#}");
                None
            }
        }
    }
}

/// Probabilities from one pair's logits.
fn to_result(logits: &[f32]) -> NliResult {
    if logits.len() == 3 {
        let probs = softmax3([logits[0], logits[1], logits[2]]);
        return NliResult::from_probs(
            probs[IDX_ENTAILMENT],
            probs[IDX_NEUTRAL],
            probs[IDX_CONTRADICTION],
        );
    }
    let probs = softmax(logits);
    NliResult::from_probs(
        probs[IDX_ENTAILMENT],
        probs[IDX_NEUTRAL],
        probs[IDX_CONTRADICTION],
    )
}

#[inline]
fn softmax3(logits: [f32; 3]) -> [f32; 3] {
    let max_val = logits[0].max(logits[1]).max(logits[2]);
    let e0 = (logits[0] - max_val).exp();
    let e1 = (logits[1] - max_val).exp();
    let e2 = (logits[2] - max_val).exp();
    // Divide, as `softmax` does: multiplying by `1 / sum` rounds differently,
    // and a probability is compared against a threshold.
    let sum = e0 + e1 + e2;
    [e0 / sum, e1 / sum, e2 / sum]
}

/// Compute softmax over a slice of logits.
fn softmax(logits: &[f32]) -> Vec<f32> {
    let max_val = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exp_vals: Vec<f32> = logits.iter().map(|&x| (x - max_val).exp()).collect();
    let sum: f32 = exp_vals.iter().sum();
    exp_vals.iter().map(|&x| x / sum).collect()
}

#[async_trait]
impl NliProvider for LocalNliProvider {
    async fn classify(&self, premise: &str, hypothesis: &str) -> Result<NliResult> {
        let mut out = self.classify_batch(&[(premise, hypothesis)]).await?;
        out.pop()
            .ok_or_else(|| anyhow::anyhow!("NLI model returned no result"))
    }

    async fn classify_batch(&self, pairs: &[(&str, &str)]) -> Result<Vec<NliResult>> {
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        let model = Arc::clone(&self.model);
        let pairs: Vec<(String, String)> = pairs
            .iter()
            .map(|(p, h)| (p.to_string(), h.to_string()))
            .collect();
        // Each pair is computed at its own length with its own quantization
        // ranges, so a pair's result does not depend on its batch.
        tokio::task::spawn_blocking(move || {
            let refs: Vec<(&str, &str)> = pairs
                .iter()
                .map(|(p, h)| (p.as_str(), h.as_str()))
                .collect();
            let logits = model.classify(&refs).context("NLI classification failed")?;
            Ok(logits.iter().map(|l| to_result(l)).collect())
        })
        .await
        .context("NLI classify task panicked")?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nli::NliLabel;
    use std::sync::LazyLock;

    /// One NLI provider shared by the tests in this module, loaded once.
    static SHARED_PROVIDER: LazyLock<Result<LocalNliProvider, String>> = LazyLock::new(|| {
        LocalNliProvider::new(DEFAULT_NLI_MODEL.repo).map_err(|e| format!("{e:#}"))
    });

    /// Returns the shared provider, or None after saying why it is
    /// unavailable (a failure under `ENGRAMDB_TEST_REQUIRE_MODELS`).
    fn try_provider() -> Option<&'static LocalNliProvider> {
        engram_test_support::model_or_skip("default NLI model", SHARED_PROVIDER.as_ref())
    }

    #[test]
    fn test_softmax() {
        let logits = vec![1.0, 2.0, 3.0];
        let probs = softmax(&logits);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "softmax should sum to 1.0");
        assert!(probs[2] > probs[1]);
        assert!(probs[1] > probs[0]);
    }

    #[test]
    fn test_softmax_single() {
        let probs = softmax(&[5.0]);
        assert_eq!(probs.len(), 1);
        assert!((probs[0] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_softmax_equal() {
        let probs = softmax(&[1.0, 1.0, 1.0]);
        for p in &probs {
            assert!((*p - 1.0 / 3.0).abs() < 1e-5);
        }
    }

    #[test]
    fn test_provider_creation() {
        // Skips (or, with models required, fails) when the model is missing.
        let _ = try_provider();
    }

    #[tokio::test]
    async fn test_classify_contradiction() {
        let provider = match try_provider() {
            Some(p) => p,
            None => return,
        };

        let result = provider
            .classify(
                "Use PostgreSQL for the database",
                "Use SQLite for the database",
            )
            .await
            .unwrap();

        // These sentences should be classified as contradiction
        assert!(
            result.contradiction > 0.3,
            "Expected high contradiction score, got {}",
            result.contradiction
        );
    }

    /// The `.engw` engine gives the probabilities of `engram-burn` for the
    /// default model, bit for bit, and the same for a pair alone and in a batch.
    #[cfg(feature = "engw")]
    #[tokio::test]
    async fn engw_probabilities_equal_the_local_provider() {
        use crate::custom::EngwNliProvider;
        let Some(local) = try_provider() else { return };
        let spec = DEFAULT_NLI_MODEL;
        let files = crate::hub::fetch(
            "default NLI model",
            spec.repo,
            &[spec.model_file, "config.json", spec.tokenizer_file],
        )
        .unwrap();
        let engw = engram_infer::convert_bert_classifier_onnx_to_engw(
            &std::fs::read(&files[0]).unwrap(),
            &std::fs::read_to_string(&files[1]).unwrap(),
            engram_infer::ConvertOptions::default(),
        )
        .unwrap();
        let engw =
            EngwNliProvider::from_engw_bytes(&engw, &std::fs::read(&files[2]).unwrap()).unwrap();

        let data: serde_json::Value =
            serde_json::from_str(include_str!("../../../../examples/data/embed_eval.json"))
                .unwrap();
        let texts: Vec<&str> = data["memories"]
            .as_array()
            .unwrap()
            .iter()
            .take(4)
            .map(|m| m["content"].as_str().unwrap())
            .collect();
        // Long enough for the logarithmic position buckets (over 128 tokens
        // apart), but not longer: attention is quadratic, and the Coverage job
        // runs this many times slower.
        let long: Vec<&str> = texts.iter().flat_map(|t| t.split(' ')).take(130).collect();
        let long = long.join(" ");
        let tokens = local.model.tokenize(&[(long.as_str(), "Redis.")]).unwrap()[0].len();
        assert!((160..260).contains(&tokens), "{tokens} tokens");
        let pairs = [
            (
                "The service uses Postgres.",
                "The service does not use Postgres.",
            ),
            ("The cache lives in Redis.", "Redis holds the cache."),
            (long.as_str(), "Redis."),
            ("", ""),
        ];
        let expected = local.classify_batch(&pairs).await.unwrap();
        let got = engw.classify_batch(&pairs).await.unwrap();
        assert_eq!(got.len(), pairs.len());
        let probs = |r: &NliResult| (r.entailment, r.neutral, r.contradiction);
        for (i, (e, g)) in expected.iter().zip(&got).enumerate() {
            assert_eq!(probs(e), probs(g), "pair {i}");
        }
        let alone = engw.classify(pairs[1].0, pairs[1].1).await.unwrap();
        assert_eq!(probs(&alone), probs(&got[1]), "alone and in a batch");
        assert!(got[0].contradiction > 0.9, "{:?}", got[0]);
        assert!(got[1].entailment > 0.9, "{:?}", got[1]);
    }

    #[tokio::test]
    async fn test_classify_batch() {
        let provider = match try_provider() {
            Some(p) => p,
            None => return,
        };

        let pairs = vec![
            ("The sky is blue", "The sky is not blue"),
            ("A dog runs fast", "An animal is moving"),
        ];

        let results = provider.classify_batch(&pairs).await.unwrap();
        assert_eq!(results.len(), 2);

        // First pair should lean contradiction
        assert!(results[0].contradiction > results[0].entailment);
        // Second pair should lean entailment
        assert!(results[1].entailment > results[1].contradiction);
    }

    #[tokio::test]
    async fn test_softmax_sums_to_one() {
        let provider = match try_provider() {
            Some(p) => p,
            None => return,
        };

        let result = provider
            .classify("premise text", "hypothesis text")
            .await
            .unwrap();

        let sum = result.entailment + result.neutral + result.contradiction;
        assert!(
            (sum - 1.0).abs() < 1e-4,
            "Probabilities should sum to 1.0, got {}",
            sum
        );
    }

    #[tokio::test]
    async fn test_label_entailment() {
        let provider = match try_provider() {
            Some(p) => p,
            None => return,
        };

        let result = provider
            .classify("A person is eating pizza", "A person is having a meal")
            .await
            .unwrap();

        assert_eq!(
            result.label,
            NliLabel::Entailment,
            "Expected Entailment label, got {:?} (e={}, n={}, c={})",
            result.label,
            result.entailment,
            result.neutral,
            result.contradiction
        );
        assert!(
            result.entailment > 0.5,
            "Expected entailment > 0.5, got {}",
            result.entailment
        );
    }

    #[tokio::test]
    async fn test_label_contradiction() {
        let provider = match try_provider() {
            Some(p) => p,
            None => return,
        };

        let result = provider
            .classify("The sky is blue", "The sky is not blue")
            .await
            .unwrap();

        assert_eq!(
            result.label,
            NliLabel::Contradiction,
            "Expected Contradiction label, got {:?} (e={}, n={}, c={})",
            result.label,
            result.entailment,
            result.neutral,
            result.contradiction
        );
        assert!(
            result.contradiction > 0.5,
            "Expected contradiction > 0.5, got {}",
            result.contradiction
        );
    }

    #[tokio::test]
    async fn test_label_neutral() {
        let provider = match try_provider() {
            Some(p) => p,
            None => return,
        };

        let result = provider
            .classify("A cat sits on a mat", "The weather is sunny today")
            .await
            .unwrap();

        assert_eq!(
            result.label,
            NliLabel::Neutral,
            "Expected Neutral label, got {:?} (e={}, n={}, c={})",
            result.label,
            result.entailment,
            result.neutral,
            result.contradiction
        );
        assert!(
            result.neutral > 0.5,
            "Expected neutral > 0.5, got {}",
            result.neutral
        );
    }

    #[tokio::test]
    async fn test_entailment_is_asymmetric() {
        let provider = match try_provider() {
            Some(p) => p,
            None => return,
        };

        // Forward: "A dog is running" entails "An animal is moving"
        let forward = provider
            .classify("A dog is running", "An animal is moving")
            .await
            .unwrap();
        assert_eq!(
            forward.label,
            NliLabel::Entailment,
            "Forward should be Entailment, got {:?} (e={}, n={}, c={})",
            forward.label,
            forward.entailment,
            forward.neutral,
            forward.contradiction
        );

        // Reverse: "An animal is moving" does NOT entail "A dog is running"
        let reverse = provider
            .classify("An animal is moving", "A dog is running")
            .await
            .unwrap();
        assert_ne!(
            reverse.label,
            NliLabel::Entailment,
            "Reverse should NOT be Entailment, got {:?} (e={}, n={}, c={})",
            reverse.label,
            reverse.entailment,
            reverse.neutral,
            reverse.contradiction
        );
    }

    #[tokio::test]
    async fn test_identical_sentences_entail() {
        let provider = match try_provider() {
            Some(p) => p,
            None => return,
        };

        let result = provider
            .classify(
                "The server crashed at midnight",
                "The server crashed at midnight",
            )
            .await
            .unwrap();

        assert_eq!(
            result.label,
            NliLabel::Entailment,
            "Identical sentences should be Entailment, got {:?} (e={}, n={}, c={})",
            result.label,
            result.entailment,
            result.neutral,
            result.contradiction
        );
        assert!(
            result.entailment > 0.8,
            "Identical sentences should have entailment > 0.8, got {}",
            result.entailment
        );
    }

    #[tokio::test]
    async fn test_antonym_contradiction() {
        let provider = match try_provider() {
            Some(p) => p,
            None => return,
        };

        let result = provider
            .classify("The restaurant is open", "The restaurant is closed")
            .await
            .unwrap();

        assert_eq!(
            result.label,
            NliLabel::Contradiction,
            "Antonym pair should be Contradiction, got {:?} (e={}, n={}, c={})",
            result.label,
            result.entailment,
            result.neutral,
            result.contradiction
        );
        assert!(
            result.contradiction > 0.5,
            "Expected contradiction > 0.5 for antonym pair, got {}",
            result.contradiction
        );
    }

    #[tokio::test]
    async fn test_batch_matches_individual() {
        let provider = match try_provider() {
            Some(p) => p,
            None => return,
        };

        let pairs: Vec<(&str, &str)> = vec![
            ("A person is eating pizza", "A person is having a meal"),
            ("The sky is blue", "The sky is not blue"),
            ("A cat sits on a mat", "The weather is sunny today"),
        ];

        // Classify individually
        let mut individual_results = Vec::new();
        for (premise, hypothesis) in &pairs {
            let result = provider.classify(premise, hypothesis).await.unwrap();
            individual_results.push(result);
        }

        // Classify as batch
        let batch_results = provider.classify_batch(&pairs).await.unwrap();

        for (i, (ind, batch)) in individual_results.iter().zip(&batch_results).enumerate() {
            assert_eq!(
                ind.label, batch.label,
                "Pair {}: individual label {:?} != batch label {:?}",
                i, ind.label, batch.label
            );
            assert!(
                (ind.entailment - batch.entailment).abs() < 1e-6,
                "Pair {}: entailment mismatch: {} vs {}",
                i,
                ind.entailment,
                batch.entailment
            );
            assert!(
                (ind.neutral - batch.neutral).abs() < 1e-6,
                "Pair {}: neutral mismatch: {} vs {}",
                i,
                ind.neutral,
                batch.neutral
            );
            assert!(
                (ind.contradiction - batch.contradiction).abs() < 1e-6,
                "Pair {}: contradiction mismatch: {} vs {}",
                i,
                ind.contradiction,
                batch.contradiction
            );
        }
    }

    #[tokio::test]
    async fn test_batch_empty() {
        let provider = match try_provider() {
            Some(p) => p,
            None => return,
        };

        let pairs: Vec<(&str, &str)> = vec![];
        let results = provider.classify_batch(&pairs).await.unwrap();
        assert!(
            results.is_empty(),
            "Empty batch should return empty results, got {} results",
            results.len()
        );
    }

    #[tokio::test]
    async fn test_empty_strings_do_not_panic() {
        let provider = match try_provider() {
            Some(p) => p,
            None => return,
        };

        // Empty premise and hypothesis should not panic
        let result = provider.classify("", "").await.unwrap();
        let sum = result.entailment + result.neutral + result.contradiction;
        assert!(
            (sum - 1.0).abs() < 1e-4,
            "Probabilities should still sum to 1.0, got {}",
            sum
        );

        // One empty, one non-empty
        let result = provider.classify("", "A person is eating").await.unwrap();
        let sum = result.entailment + result.neutral + result.contradiction;
        assert!(
            (sum - 1.0).abs() < 1e-4,
            "Probabilities should still sum to 1.0, got {}",
            sum
        );
    }
}
