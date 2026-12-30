//! Cross-encoder reranking abstraction and its local loader.
//!
//! The retrieval engine refines its initial bi-encoder ranking with an optional
//! cross-encoder. Hiding the model behind a trait lets it live either
//! in-process ([`LocalReranker`], on the `engram-burn` engine) or in the shared
//! embedding daemon (the core's `daemon::remote::RemoteReranker`), so an MCP
//! process that delegates to the daemon never loads the reranker model itself.
//!
//! This lives in `engram-models` next to its embedding / NLI / T5 siblings; the
//! core re-exports it as `engramdb::retrieval::reranker` so callers keep their
//! historical import path.

use anyhow::Result;
use async_trait::async_trait;
#[cfg(feature = "burn")]
use engram_types::DEFAULT_RERANK_MODEL;
#[cfg(feature = "burn")]
use std::sync::Arc;

/// A cross-encoder on the HuggingFace Hub.
#[derive(Debug, Clone, Copy)]
pub struct RerankModelSpec {
    /// Config name users select with `[rerank].model`.
    pub name: &'static str,
    /// HuggingFace repo id.
    pub repo: &'static str,
    /// ONNX file within the repo.
    pub model_file: &'static str,
}

/// `jina-reranker-v1-turbo-en`, uint8-quantized (~36.5 MB vs ~144 MB fp32).
///
/// Same quantization scheme as the shipped uint8 embedding model. Selectable as
/// `[rerank].model = "jina-turbo-q"`.
pub const RERANK_JINA_TURBO_Q: RerankModelSpec = RerankModelSpec {
    name: "jina-turbo-q",
    repo: "jinaai/jina-reranker-v1-turbo-en",
    model_file: "onnx/model_uint8.onnx",
};

/// Every reranker the local engine runs.
///
/// The fp32 registry models (`jina-reranker-v1-turbo-en`,
/// `jina-reranker-v2-base-multilingual`, `bge-reranker-base`,
/// `bge-reranker-v2-m3`) were selectable in 0.9 and earlier; a config naming one now
/// loads the default, with a warning.
pub const RERANKERS: &[RerankModelSpec] = &[RERANK_JINA_TURBO_Q];

/// The shipped reranker, as a spec.
///
/// Mirrors [`crate::nli::DEFAULT_NLI_MODEL`] and `title::DEFAULT_T5_MODEL`:
/// the default is anchored to a **spec**, not a bare string, so the name, repo
/// and ONNX file can never disagree. `engram_types::DEFAULT_RERANK_MODEL` is
/// the same value flattened to a `&str` for `RerankConfig` (which lives in the
/// `types` foundation and cannot see this crate); a test pins the two
/// together, exactly as NLI does.
pub const DEFAULT_RERANK_SPEC: RerankModelSpec = RERANK_JINA_TURBO_Q;

/// A cross-encoder score for one input document.
#[derive(Debug, Clone, Copy)]
pub struct RerankScore {
    /// Index of the document in the slice passed to [`Reranker::rerank`].
    pub index: usize,
    /// Raw (unbounded) cross-encoder logit. Callers normalize as needed.
    pub score: f32,
}

/// Jointly scores a query against candidate documents.
#[async_trait]
pub trait Reranker: Send + Sync {
    /// Score every `document` against `query`. The returned scores carry the
    /// original document index and may be in any order. Implementations must
    /// not reorder or drop the caller's candidate list themselves.
    async fn rerank(&self, query: &str, documents: &[String]) -> Result<Vec<RerankScore>>;
}

/// In-process reranker on the `engram-burn` engine.
#[cfg(feature = "burn")]
pub struct LocalReranker {
    model: Arc<engram_burn::rerank::CrossEncoder>,
}

#[cfg(feature = "burn")]
impl LocalReranker {
    /// Load the cross-encoder named by `model_name` and return it as a shared
    /// trait object. An unknown name loads [`DEFAULT_RERANK_SPEC`], with a
    /// warning: an invalid config lands on the same model a fresh config
    /// would, not on a third behaviour nobody chose. Files cache under
    /// [`engram_storage::paths::model_cache_dir`].
    pub fn load(model_name: &str) -> Result<Arc<dyn Reranker>> {
        let spec = resolve_spec(model_name);
        Ok(Arc::new(Self::with_spec(&spec, None)?))
    }

    /// Load an explicit spec, with `threads` threads per call (`None` =
    /// every CPU).
    pub fn with_spec(spec: &RerankModelSpec, threads: Option<usize>) -> Result<Self> {
        use anyhow::Context;
        let paths = crate::hub::fetch(
            &format!("reranker model '{}'", spec.name),
            spec.repo,
            &[
                spec.model_file,
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
            ],
        )?;
        let mut model = engram_burn::rerank::CrossEncoder::load(&engram_burn::embed::ModelFiles {
            onnx: &paths[0],
            config: &paths[1],
            tokenizer: &paths[2],
            tokenizer_config: &paths[3],
            special_tokens_map: &paths[4],
        })
        .with_context(|| format!("Failed to initialize reranker '{}'", spec.name))?;
        if let Some(n) = threads {
            model.set_threads(n.max(1));
        }
        Ok(Self {
            model: Arc::new(model),
        })
    }
}

/// The spec `[rerank].model = name` loads: its own, or the default.
#[cfg(feature = "burn")]
fn resolve_spec(name: &str) -> RerankModelSpec {
    match RERANKERS.iter().find(|s| s.name == name) {
        Some(spec) => *spec,
        None => {
            let known: Vec<&str> = RERANKERS.iter().map(|s| s.name).collect();
            tracing::warn!(
                "unknown rerank.model '{name}'; using the default '{DEFAULT_RERANK_MODEL}' \
                 (known: {})",
                known.join(", ")
            );
            DEFAULT_RERANK_SPEC
        }
    }
}

#[cfg(feature = "burn")]
#[async_trait]
impl Reranker for LocalReranker {
    async fn rerank(&self, query: &str, documents: &[String]) -> Result<Vec<RerankScore>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let model = Arc::clone(&self.model);
        let query = query.to_string();
        let documents = documents.to_vec();
        tokio::task::spawn_blocking(move || {
            let docs: Vec<&str> = documents.iter().map(String::as_str).collect();
            let scores = model
                .score(&query, &docs)
                .map_err(|e| anyhow::anyhow!("Reranking failed: {e:#}"))?;
            Ok(scores
                .into_iter()
                .enumerate()
                .map(|(index, score)| RerankScore { index, score })
                .collect())
        })
        .await
        .map_err(|e| anyhow::anyhow!("Rerank task panicked: {}", e))?
    }
}

#[cfg(all(test, feature = "burn"))]
mod tests {
    use super::*;

    /// The quantized spec must be reachable by its config name.
    #[test]
    fn quantized_spec_is_reachable_by_name() {
        let spec = resolve_spec("jina-turbo-q");
        assert_eq!(spec.repo, "jinaai/jina-reranker-v1-turbo-en");
        assert!(
            spec.model_file.contains("uint8"),
            "spec must name a quantized export, got {}",
            spec.model_file
        );
    }

    /// The shipped default is anchored to a spec, and an invalid config lands
    /// on that same default rather than a third behaviour nobody chose.
    #[test]
    fn default_is_spec_anchored_and_is_the_invalid_config_fallback() {
        assert_eq!(
            DEFAULT_RERANK_SPEC.name, DEFAULT_RERANK_MODEL,
            "the flattened `types` string must match the spec it stands for"
        );
        assert_eq!(
            resolve_spec("bge-reranker-v2-m3").name,
            DEFAULT_RERANK_MODEL
        );
        assert_eq!(
            resolve_spec("definitely-not-a-model").name,
            DEFAULT_RERANK_MODEL
        );
    }

    /// The `.engw` engine gives the scores of `engram-burn` for the default
    /// model, bit for bit, and the same score for a pair alone and in a batch.
    #[cfg(feature = "engw")]
    #[tokio::test]
    async fn engw_scores_equal_the_local_reranker() {
        use crate::custom::EngwReranker;
        let spec = DEFAULT_RERANK_SPEC;
        let Some(local) = engram_test_support::model_or_skip(
            "default reranker",
            LocalReranker::with_spec(&spec, None),
        ) else {
            return;
        };
        let files = crate::hub::fetch(
            "default reranker",
            spec.repo,
            &[spec.model_file, "config.json", "tokenizer.json"],
        )
        .unwrap();
        let engw = engram_infer::convert_bert_classifier_onnx_to_engw(
            &std::fs::read(&files[0]).unwrap(),
            &std::fs::read_to_string(&files[1]).unwrap(),
            engram_infer::ConvertOptions::default(),
        )
        .unwrap();
        let engw =
            EngwReranker::from_engw_bytes(&engw, &std::fs::read(&files[2]).unwrap()).unwrap();

        let data: serde_json::Value =
            serde_json::from_str(include_str!("../../../examples/data/embed_eval.json")).unwrap();
        let text = |v: &serde_json::Value, k: &str| v[k].as_str().unwrap_or("").to_string();
        let mut docs: Vec<String> = data["memories"]
            .as_array()
            .unwrap()
            .iter()
            .take(24)
            .map(|m| format!("{}. {}", text(m, "summary"), text(m, "content")))
            .collect();
        // Longer than a pair may be, and empty.
        docs.push(docs.join(" "));
        docs.push(String::new());
        let queries = data["queries"].as_array().unwrap();
        for query in queries.iter().step_by(12).map(|q| text(q, "text")) {
            assert!(!query.is_empty());
            let expected = local.rerank(&query, &docs).await.unwrap();
            let got = engw.rerank(&query, &docs).await.unwrap();
            assert_eq!(got.len(), docs.len());
            for (e, g) in expected.iter().zip(&got) {
                assert_eq!(e.index, g.index);
                assert_eq!(e.score, g.score, "{query}: document {}", e.index);
            }
            for i in [0, docs.len() - 2, docs.len() - 1] {
                let alone = engw.rerank(&query, &docs[i..=i]).await.unwrap();
                assert_eq!(alone[0].score, got[i].score, "{query}: document {i}");
            }
        }
    }

    /// Scores come back one per document, in document order, and rank a
    /// relevant document above an unrelated one.
    #[tokio::test]
    async fn scores_rank_the_relevant_document_first() {
        let Some(r) = engram_test_support::model_or_skip(
            "default reranker",
            LocalReranker::with_spec(&DEFAULT_RERANK_SPEC, None),
        ) else {
            return;
        };
        let docs = vec![
            "The dashboard draws the memory graph on a canvas".to_string(),
            "Run the test suite with cargo nextest run --workspace".to_string(),
        ];
        let scores = r.rerank("how do I run the tests", &docs).await.unwrap();
        assert_eq!(scores.len(), 2);
        assert_eq!(scores[0].index, 0);
        assert_eq!(scores[1].index, 1);
        assert!(scores[1].score > scores[0].score, "{scores:?}");
        assert!(r.rerank("q", &[]).await.unwrap().is_empty());
    }
}
