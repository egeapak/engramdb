//! Provider implementations that delegate model work to the daemon.
//!
//! These satisfy the same trait seams as the in-process providers
//! (`EmbeddingProvider`, `NliProvider`, `Reranker`), so the retrieval engine,
//! create/ingest path, and query path call them without knowing the model
//! actually runs in another process. An MCP wired with these loads no models.

use std::sync::Arc;

use anyhow::Result;
use async_trait::async_trait;

use super::client::DaemonHandle;
use super::protocol::{DaemonOp, DaemonRequest, DaemonResponse, ModelSelection};
use crate::embeddings::EmbeddingProvider;
use crate::nli::{NliProvider, NliResult};
use crate::ops::EngineProviders;
use crate::retrieval::reranker::{RerankScore, Reranker};
use crate::types::EngramConfig;

/// Short discriminant for a response, for error messages — never dump a full
/// `DaemonResponse` (an `Embedded` carries every chunk vector).
fn response_kind(resp: &DaemonResponse) -> &'static str {
    match resp {
        DaemonResponse::Pong { .. } => "pong",
        DaemonResponse::Meta { .. } => "meta",
        DaemonResponse::Embedded { .. } => "embedded",
        DaemonResponse::Classified { .. } => "classified",
        DaemonResponse::Reranked { .. } => "reranked",
        DaemonResponse::Title { .. } => "title",
        DaemonResponse::Status(_) => "status",
        DaemonResponse::HookOutput { .. } => "hook_output",
        DaemonResponse::ShuttingDown => "shutting_down",
        DaemonResponse::Error { .. } => "error",
    }
}

/// Shared routing state for the remote providers: the daemon handle and the
/// model selection every request carries.
struct RemoteCtx {
    handle: Arc<DaemonHandle>,
    models: ModelSelection,
}

impl RemoteCtx {
    async fn send(&self, op: DaemonOp) -> Result<DaemonResponse> {
        self.handle
            .request(DaemonRequest {
                models: Some(self.models.clone()),
                op,
            })
            .await
    }
}

/// Embedding provider that forwards inference to the daemon.
pub struct RemoteEmbeddingProvider {
    ctx: Arc<RemoteCtx>,
    dimensions: usize,
    max_tokens: usize,
    model_id: String,
}

#[async_trait]
impl EmbeddingProvider for RemoteEmbeddingProvider {
    async fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let mut v = self.embed_batch(&[text]).await?;
        v.pop()
            .ok_or_else(|| anyhow::anyhow!("daemon returned no embedding"))
    }

    async fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let texts = texts.iter().map(|s| s.to_string()).collect();
        match self.ctx.send(DaemonOp::Embed { texts }).await? {
            DaemonResponse::Embedded { vectors, model_id } => match model_id {
                // Vectors of another model than the one this provider
                // reports would be stamped (fingerprint, `embed_sha256`)
                // as this one's: refuse them. The caller treats it like any
                // embed failure (no vectors written); the next resolve
                // re-reads `Meta` and gets the new model.
                Some(served) if served != self.model_id => Err(anyhow::anyhow!(
                    "the daemon embedded with model {served}, not {}: the active \
                     embedding model changed; retry",
                    self.model_id
                )),
                _ => Ok(vectors),
            },
            DaemonResponse::Error { message } => Err(anyhow::anyhow!(message)),
            other => Err(anyhow::anyhow!(
                "unexpected daemon response: {}",
                response_kind(&other)
            )),
        }
    }

    fn dimensions(&self) -> usize {
        self.dimensions
    }

    fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    fn model_id(&self) -> String {
        self.model_id.clone()
    }
}

/// NLI provider that forwards classification to the daemon.
pub struct RemoteNliProvider {
    ctx: Arc<RemoteCtx>,
}

#[async_trait]
impl NliProvider for RemoteNliProvider {
    async fn classify(&self, premise: &str, hypothesis: &str) -> Result<NliResult> {
        let mut r = self.classify_batch(&[(premise, hypothesis)]).await?;
        r.pop()
            .ok_or_else(|| anyhow::anyhow!("daemon returned no NLI result"))
    }

    async fn classify_batch(&self, pairs: &[(&str, &str)]) -> Result<Vec<NliResult>> {
        let pairs = pairs
            .iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect();
        match self.ctx.send(DaemonOp::Classify { pairs }).await? {
            DaemonResponse::Classified { results } => Ok(results
                .into_iter()
                .map(|w| NliResult::from_probs(w.entailment, w.neutral, w.contradiction))
                .collect()),
            DaemonResponse::Error { message } => Err(anyhow::anyhow!(message)),
            other => Err(anyhow::anyhow!(
                "unexpected daemon response: {}",
                response_kind(&other)
            )),
        }
    }
}

/// Reranker that forwards cross-encoder scoring to the daemon.
pub struct RemoteReranker {
    ctx: Arc<RemoteCtx>,
}

#[async_trait]
impl Reranker for RemoteReranker {
    async fn rerank(&self, query: &str, documents: &[String]) -> Result<Vec<RerankScore>> {
        let op = DaemonOp::Rerank {
            query: query.to_string(),
            documents: documents.to_vec(),
        };
        match self.ctx.send(op).await? {
            DaemonResponse::Reranked { scores } => Ok(scores
                .into_iter()
                .map(|(index, score)| RerankScore { index, score })
                .collect()),
            DaemonResponse::Error { message } => Err(anyhow::anyhow!(message)),
            other => Err(anyhow::anyhow!(
                "unexpected daemon response: {}",
                response_kind(&other)
            )),
        }
    }
}

/// Title generator that forwards abstractive (T5) generation to the daemon.
pub struct RemoteTitleProvider {
    ctx: Arc<RemoteCtx>,
}

#[async_trait]
impl crate::title::TitleGenerator for RemoteTitleProvider {
    async fn generate(&self, text: &str) -> Result<String> {
        let op = DaemonOp::Title {
            text: text.to_string(),
        };
        match self.ctx.send(op).await? {
            DaemonResponse::Title { title } => Ok(title),
            DaemonResponse::Error { message } => Err(anyhow::anyhow!(message)),
            other => Err(anyhow::anyhow!(
                "unexpected daemon response: {}",
                response_kind(&other)
            )),
        }
    }
}

/// Build the [`EngineProviders`] backed by the daemon for `models`
/// (taken from the client's project `config`).
///
/// One round-trip fetches the embedding model's dimensionality and token
/// limit (needed synchronously for chunking and vector-store schema
/// agreement) and doubles as the trigger that loads the model in the daemon.
/// Returns `None` if that round-trip fails, so the caller falls back to
/// in-process providers. NLI and reranker are wired only when enabled in
/// `config`, mirroring `resolve_engine_providers`.
pub async fn remote_providers(
    handle: Arc<DaemonHandle>,
    models: ModelSelection,
    config: &EngramConfig,
) -> Option<EngineProviders> {
    let ctx = Arc::new(RemoteCtx { handle, models });

    let (dimensions, max_tokens, model_id) = match ctx.send(DaemonOp::Meta).await {
        Ok(DaemonResponse::Meta {
            dimensions,
            max_tokens,
            model_id,
        }) => (dimensions, max_tokens, model_id),
        Ok(DaemonResponse::Error { message }) => {
            tracing::warn!("daemon has no embedding model ({message}); using in-process models");
            return None;
        }
        Ok(other) => {
            tracing::warn!(
                "unexpected daemon meta response: {}; using in-process models",
                response_kind(&other)
            );
            return None;
        }
        Err(e) => {
            tracing::warn!("daemon meta request failed ({e}); using in-process models");
            return None;
        }
    };

    let embedding = Some(Arc::new(RemoteEmbeddingProvider {
        ctx: Arc::clone(&ctx),
        dimensions,
        max_tokens,
        model_id,
    }) as Arc<dyn EmbeddingProvider>);

    // The same policy the daemon applies: for a repository it will not load,
    // no remote NLI is wired, so the project simply has no NLI.
    let nli_permitted = crate::ops::model_policy::permitted_nli_model(&config.nli).is_some();
    let nli = nli_permitted.then(|| {
        Arc::new(RemoteNliProvider {
            ctx: Arc::clone(&ctx),
        }) as Arc<dyn NliProvider>
    });

    let reranker = config.rerank.enabled.then(|| {
        Arc::new(RemoteReranker {
            ctx: Arc::clone(&ctx),
        }) as Arc<dyn Reranker>
    });

    // T5 titling is delegated only when it's the configured strategy, so the
    // daemon loads (and pools) the heavy encoder+decoder once machine-wide
    // instead of every MCP process rebuilding it per `create`.
    let title = (config.title.strategy == crate::title::TitleStrategy::T5).then(|| {
        Arc::new(RemoteTitleProvider {
            ctx: Arc::clone(&ctx),
        }) as Arc<dyn crate::title::TitleGenerator>
    });

    Some(EngineProviders {
        embedding,
        nli,
        reranker,
        title,
    })
}
