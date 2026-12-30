//! Operations layer for EngramDB.
//!
//! This module provides shared operation functions that both the CLI and MCP server
//! call into. Each operation takes typed input parameters and returns typed output
//! results — no CLI formatting or MCP serialization happens here.

pub mod challenge;
pub mod claude_code;
pub mod compress;
pub mod config;
pub mod create;
pub(crate) mod custom_models;
pub mod delete;
pub mod discover;
pub mod doctor;
pub mod gc;
pub mod get;
pub mod handoff;
pub mod harvest;
pub mod harvest_archive;
pub mod harvest_index;
pub mod harvest_pin;
pub mod link_proposals;
pub mod links;
pub mod list;
pub mod maintenance;
pub mod model_policy;
pub mod parsing;
pub mod projects;
pub(crate) mod provider_cache;
pub mod query;
pub mod reindex;
pub mod repair;
pub mod resolve;
pub mod review;
pub mod stats;
pub mod sync_apply;
pub mod task;
pub mod update;
pub mod usage;
pub mod verify;
mod watched_files;

pub use challenge::{
    challenge_for_contradictions, challenge_memory, route_contradiction, ChallengeResult,
    ConflictAction, NewMemoryMeta,
};
pub use compress::{
    compress_apply, compress_candidates, consolidate_cluster_apply, consolidation_pass,
    CompressApplyParams, CompressApplyResult, CompressCandidate, CompressCandidatesResult,
    ConsolidationCluster, ConsolidationReport,
};
pub use config::{top_tags, AgentConfigView, TagCount, DEFAULT_TOP_TAGS};
pub use create::{create_memory, validate_summary, CreateParams, CreateResult};
pub use delete::delete_memory;
// `discover` is deliberately NOT flat-re-exported, matching its sibling
// `projects` (the registry-management family it belongs to): callers use
// `ops::discover::…`. A flat re-export would need `DEFAULT_MAX_DEPTH` aliased
// to something unique — the only aliased re-export in this file, and a sign the
// name is too generic for the crate-wide op surface.
pub use doctor::{
    doctor, doctor_environment, doctor_epistemic, enrichment_gaps, validate_models, CheckStatus,
    DoctorResult, DoctorSection, EnrichmentGaps, EnvironmentCheck, EnvironmentDoctorResult,
    EpistemicDoctorResult, EpistemicFinding, EpistemicFindingKind,
};
pub use gc::{
    execute_gc_plan, gc_memories, plan_gc, GcCandidate, GcMaintenance, GcPlan, GcReason, GcResult,
};
pub use get::get_memory;
pub use harvest::{
    budget_digest, digest_session, parse_since, render_digest_markdown, select_sessions,
    session_scope, DigestParams, SelectParams, SelectedSession, SessionDigest, SessionScope,
    DEFAULT_DIGEST_BUDGET,
};
pub use harvest_archive::{archive_session_end, sweep_transcript_copies};
pub use harvest_index::{
    forget_session, index_pending, index_session, index_sessions, open_index_for_rebuild,
    reindex_from_copies, search as search_conversations, set_summary as set_conversation_summary,
    IndexAction, IndexReport,
};
pub use harvest_pin::{
    evidence_links, expired_evidence, link_memories, sessions_with_bytes, EvidenceLinks,
    ExpiredEvidence, LinkReport,
};
pub use links::{
    confirm_contradiction_direction, link, links_of, load_graph, set_link_status, unlink,
    ContradictionVerdict, EdgeRef, GraphFilter, LinkFilter, LinkParams, LinksView, StoreGraph,
};
pub use list::{list_memories, parse_sort_field, ListParams, SortField};
pub use maintenance::{
    auto_maintain, auto_maintain_with_engine, maintain_hook_events, maintain_store,
    maintenance_status, maintenance_would_run, MaintenanceReport, MaintenanceStatus,
};
pub use parsing::{
    decay_seconds, parse_decay_strategy, parse_detail_level, parse_detail_level_or_default,
    parse_epistemic, parse_epistemic_filter, parse_generality, parse_memory_type, parse_situation,
    parse_status, parse_type_filter, parse_visibility, validate_score,
};
pub use provider_cache::{provider_cache_key, ProviderCache};
pub use query::{
    audience_allows, merge_scored_memories, query_memories, query_memories_with_extra_stores,
    query_memories_with_extra_stores_reranked_once, query_memories_with_global, ExtraStoresResult,
};
pub use reindex::{reindex, reindex_dry_run, ReindexOptions, ReindexPlan, ReindexResult};
pub use resolve::{resolve_memory, ResolveAction, ResolveParams, ResolveResult};
pub use review::{count_recency_stale, review_memories, ReviewParams};
pub use stats::{compute_stats, StoreStats};
pub use task::{
    count_retrieval_sessions, promote_reconfirmed_memories, task_complete, task_current,
    PromotionReport, TaskCompleteResult, TaskCurrentResult,
};
pub use update::{update_memory, UpdateParams};
pub use usage::{
    maintain_memory_events, memory_usage_report, memory_usage_report_in, record_fetched,
    record_returned, top_used, MemoryUsageReport, StoreRef, Surface, TopMemory, UsageKind,
    UsageSort,
};
pub use verify::{verify_memory, VerifyResult};

use crate::embeddings::EmbeddingProvider;
#[cfg(feature = "burn")]
use crate::embeddings::{BurnModelSpec, BurnProvider, BURN_ALL_MINILM_L6_U8, DEFAULT_EMBEDDING};
#[cfg(feature = "ollama")]
use crate::embeddings::{
    OllamaModelSpec, OllamaProvider, ALL_MINILM, MXBAI_EMBED_LARGE, NOMIC_EMBED_TEXT,
};
#[cfg(feature = "burn")]
use crate::nli::LocalNliProvider;
use crate::nli::NliProvider;
use crate::retrieval::engine::RetrievalEngine;
#[cfg(feature = "burn")]
use crate::retrieval::reranker::LocalReranker;
use crate::retrieval::reranker::Reranker;
use crate::storage::{embedding_status, EmbeddingFingerprint, EmbeddingModelStatus, MemoryStore};
use crate::types::{EmbeddingBackend, EngramConfig};
use std::sync::Arc;

/// Resolve a caller-supplied `supersedes` list to full memory ids.
///
/// Each entry is either a full id or a unique prefix. An entry that matches
/// nothing, or more than one memory, fails the whole call (before anything is
/// written): a `supersedes` that supersedes nothing is never what the caller
/// meant, and storing it verbatim left the old memory live and a permanent
/// dangling entry, both silently. Entries listed in `keep` are kept verbatim
/// without a lookup, so an update that re-sends a list naming a since-deleted
/// target does not start failing. An entry equal to `own_id` is refused. The
/// result is de-duplicated, order preserved.
pub(crate) async fn resolve_supersedes(
    store: &MemoryStore,
    ids: &[String],
    own_id: Option<&str>,
    keep: &[String],
) -> anyhow::Result<Vec<String>> {
    // An exact id whose file is on disk is taken as is: the prefix lookup
    // below reads the index, which can lack a row for a file that exists
    // (a crash between the file write and the index write; `compress`
    // supersedes such sources by their full ids).
    let on_disk = store.batch_exists(ids).await.unwrap_or_default();
    let mut out: Vec<String> = Vec::with_capacity(ids.len());
    for raw in ids {
        let id = raw.trim();
        let full = if keep.iter().any(|k| k == id) || on_disk.contains(id) {
            id.to_string()
        } else {
            match store.resolve_id(id).await {
                Ok(full) => full,
                Err(crate::storage::StorageError::NotFound(_)) => {
                    anyhow::bail!("supersedes: no memory matches '{id}'")
                }
                Err(e) => return Err(anyhow::anyhow!("supersedes: {e}")),
            }
        };
        if own_id == Some(full.as_str()) {
            anyhow::bail!("supersedes: a memory cannot supersede itself ('{id}')");
        }
        // A handoff ends by being continued or closed (`handoff save`,
        // `handoff close`), never by an unrelated memory invalidating it.
        if !keep.iter().any(|k| k == &full) {
            if let Ok(m) = store.get(&full).await {
                if m.type_ == crate::types::MemoryType::Handoff {
                    anyhow::bail!(
                        "supersedes: '{id}' is a handoff; continue it with `handoff save` or close it with `handoff close`"
                    );
                }
                if !m.type_.is_known() {
                    anyhow::bail!(
                        "supersedes: '{id}' has type {}, which this version does not know",
                        m.type_.as_str()
                    );
                }
            }
        }
        if !out.contains(&full) {
            out.push(full);
        }
    }
    Ok(out)
}

/// Close the validity windows of memories superseded by `new_id` (§2.4
/// writer 1): each referenced LIVE memory gets `invalidated_at = now`,
/// `superseded_by = new_id`. Missing and already-invalidated ids are skipped
/// with a log line, matching the existing tolerance in `compress_apply` —
/// supersession is best-effort metadata maintenance, never a reason to fail
/// the create/update that carried it.
pub(crate) async fn close_superseded_windows(
    store: &MemoryStore,
    supersedes: &[String],
    new_id: &str,
) {
    if supersedes.is_empty() {
        return;
    }
    let now = chrono::Utc::now();
    // One batched read for the whole supersedes list. `supersedes` is
    // caller-supplied and unbounded (an agent can pass an arbitrarily long
    // list via `compress apply`), and each `get` is a full directory scan.
    let targets: Vec<&str> = supersedes
        .iter()
        .map(String::as_str)
        .filter(|id| *id != new_id)
        .collect();
    let loaded: std::collections::HashMap<String, crate::types::Memory> = store
        .get_batch(&targets)
        .await
        .unwrap_or_default()
        .into_iter()
        .collect();
    for old_id in supersedes {
        if old_id.as_str() == new_id {
            tracing::debug!(id = %new_id, "memory lists itself in supersedes; skipping");
            continue;
        }
        match loaded.get(old_id).ok_or(()) {
            Ok(old) if old.is_invalidated_at(now) => {
                tracing::debug!(
                    superseded = %old_id,
                    by = %new_id,
                    "supersedes target already invalidated; skipping window close"
                );
            }
            Ok(_) => {
                if let Err(e) = store
                    .invalidate_with(old_id, Some(new_id.to_string()), now)
                    .await
                {
                    tracing::warn!(
                        superseded = %old_id,
                        by = %new_id,
                        "failed to close superseded memory's validity window: {e}"
                    );
                }
            }
            Err(()) => {
                tracing::debug!(
                    superseded = %old_id,
                    by = %new_id,
                    "supersedes target not found; skipping window close"
                );
            }
        }
    }
}

/// Resolve the effective embedding backend from the layered override chain.
///
/// Priority: `cli_override` > `ENGRAMDB_EMBEDDING_BACKEND` env var > config value.
pub fn resolve_backend(
    config_backend: EmbeddingBackend,
    cli_override: Option<EmbeddingBackend>,
) -> EmbeddingBackend {
    if let Some(b) = cli_override {
        return b;
    }
    if let Ok(val) = std::env::var("ENGRAMDB_EMBEDDING_BACKEND") {
        if let Ok(b) = val.parse::<EmbeddingBackend>() {
            return b;
        }
        eprintln!(
            "Warning: invalid ENGRAMDB_EMBEDDING_BACKEND='{}', ignoring",
            val
        );
    }
    config_backend
}

/// The model specs a configured `provider` string maps to.
///
/// **Single source of truth** for the provider→model table. Both
/// [`expected_embedding_fingerprint`] (cheap, no model load) and
/// [`resolve_provider`] (loads the model) derive from this one map, so the
/// fingerprint recorded for a store and the provider that actually runs can
/// never disagree on *which* model a config selects — adding a provider in
/// one place but not the other was a silent-vector-corruption footgun
/// flagged in branch review.
struct ProviderSpecs {
    #[cfg(feature = "ollama")]
    ollama: OllamaModelSpec,
    /// The local engine's model. `None` ⇒ the provider runs only on Ollama
    /// (under `backend = "burn"` embeddings are disabled, never a substitute
    /// model; `auto` uses Ollama).
    #[cfg(feature = "burn")]
    local: Option<BurnModelSpec>,
    /// Rough download size of the local model, for `init`'s progress line;
    /// `None` when the provider has no local model.
    approx_download: Option<&'static str>,
}

/// Every provider string [`provider_specs`] accepts, in documentation order:
/// the names of [`engram_types::EMBEDDING_PROVIDERS`], the one provider list
/// (it also carries each provider's width, which `[embeddings].dimensions`
/// defaults to).
///
/// The `match` cannot be iterated, so this list is the enumeration and
/// `known_providers_all_resolve` ties the two together: a name added to one
/// and not the other fails that test.
pub const KNOWN_PROVIDERS: &[&str] = &KNOWN_PROVIDER_NAMES;

const KNOWN_PROVIDER_NAMES: [&str; engram_types::EMBEDDING_PROVIDERS.len()] = {
    let table = engram_types::EMBEDDING_PROVIDERS;
    let mut names = [""; engram_types::EMBEDDING_PROVIDERS.len()];
    let mut i = 0;
    while i < table.len() {
        names[i] = table[i].0;
        i += 1;
    }
    names
};

/// What a front end needs to know about a configured provider string, read
/// from the one [`provider_specs`] table (so `stats` and `init` can never
/// accept a different set of names than the resolver).
#[derive(Debug, Clone)]
pub struct ProviderInfo {
    /// The name to show: `"all-minilm"` for the `onnx` alias, else the
    /// configured string.
    pub display_name: &'static str,
    #[cfg(feature = "ollama")]
    pub ollama: OllamaModelSpec,
    /// Rough download size of the local model (e.g. `"~33MB"`); `None` when
    /// the provider runs only on Ollama.
    pub approx_download: Option<&'static str>,
}

/// Look up a configured provider string. `None` ⇒ unknown provider.
pub fn provider_info(provider: &str) -> Option<ProviderInfo> {
    let specs = provider_specs(provider)?;
    let display_name = KNOWN_PROVIDERS
        .iter()
        .copied()
        .find(|name| *name == provider)
        .map(|name| if name == "onnx" { "all-minilm" } else { name })?;
    Some(ProviderInfo {
        display_name,
        #[cfg(feature = "ollama")]
        ollama: specs.ollama,
        approx_download: specs.approx_download,
    })
}

/// The name to show for a configured provider: `"onnx"`, the default's old
/// name, reads as an ONNX Runtime no release since 0.10 has. An unknown name
/// stays as it is.
pub fn provider_display_name(provider: &str) -> &str {
    provider_info(provider).map_or(provider, |info| info.display_name)
}

/// Map a configured provider string to its local / Ollama model spec
/// (whichever backends are compiled in). `None` ⇒ unknown provider string
/// (embeddings disabled). The ONE place the provider→spec table lives.
///
/// Removed in 0.10 with ONNX Runtime, so now unknown (embeddings disabled,
/// reported by `doctor` and the config check): `all-minilm-l12-int8`,
/// `all-minilm-l6-int8`, `all-minilm-l12-fp32`, `mxbai-embed-large-q`,
/// `bge-large-en-q`, `gte-large-en-q`.
fn provider_specs(provider: &str) -> Option<ProviderSpecs> {
    Some(match provider {
        // `all-minilm` tracks whatever the shipped default is (today L12);
        // `all-minilm-l6` / `-l12` pin a specific depth, so a store can stay on
        // the old model — and skip the reindex — across a default change.
        "onnx" | "all-minilm" | "all-minilm-l12" => ProviderSpecs {
            #[cfg(feature = "ollama")]
            ollama: ALL_MINILM,
            #[cfg(feature = "burn")]
            local: Some(DEFAULT_EMBEDDING),
            approx_download: Some("~33MB"),
        },
        "all-minilm-l6" => ProviderSpecs {
            #[cfg(feature = "ollama")]
            ollama: ALL_MINILM,
            #[cfg(feature = "burn")]
            local: Some(BURN_ALL_MINILM_L6_U8),
            approx_download: Some("~22MB"),
        },
        "nomic-embed-text" => ProviderSpecs {
            #[cfg(feature = "ollama")]
            ollama: NOMIC_EMBED_TEXT,
            #[cfg(feature = "burn")]
            local: None,
            approx_download: None,
        },
        "mxbai-embed-large" => ProviderSpecs {
            #[cfg(feature = "ollama")]
            ollama: MXBAI_EMBED_LARGE,
            #[cfg(feature = "burn")]
            local: None,
            approx_download: None,
        },
        _ => return None,
    })
}

/// The local engine's model for a configured `provider` string: the `local`
/// column of [`provider_specs`].
#[cfg(feature = "burn")]
fn local_spec(provider: &str) -> Option<BurnModelSpec> {
    provider_specs(provider)?.local
}

/// Loads `provider` on the local engine once, downloading its files unless
/// offline: what `init` warms and `stats` reports. Errors when the provider
/// has no local model or the engine is not compiled in.
pub fn load_local_embedding(provider: &str) -> anyhow::Result<()> {
    #[cfg(feature = "burn")]
    {
        let spec = local_spec(provider).ok_or_else(|| {
            anyhow::anyhow!("embedding model '{provider}' has no local model (it runs on Ollama)")
        })?;
        BurnProvider::with_model(spec, Some(1)).map(|_| ())
    }
    #[cfg(not(feature = "burn"))]
    {
        let _ = provider;
        anyhow::bail!("the local model engine is not compiled into this build")
    }
}

/// Whether `backend` would run `provider` on the local engine: `burn` (and
/// its `onnx` alias) always, `auto` when the provider has a local model and
/// the engine is compiled in, `ollama` never.
pub fn uses_local_engine(provider: &str, backend: EmbeddingBackend) -> bool {
    match backend {
        EmbeddingBackend::Burn => true,
        EmbeddingBackend::Ollama => false,
        EmbeddingBackend::Auto => {
            #[cfg(feature = "burn")]
            return local_spec(provider).is_some();
            #[cfg(not(feature = "burn"))]
            {
                let _ = provider;
                false
            }
        }
    }
}

/// The embedding fingerprint `config` *would* produce, computed WITHOUT
/// loading the model — derived from the same [`provider_specs`] table and
/// backend preference [`resolve_provider`] uses. Used by `doctor` and the
/// open-time check (cheap); the enforcement guard uses the live provider's
/// `model_id()` instead. Returns `None` for an unknown provider string
/// (embeddings disabled).
///
/// The local model's id is `onnx/<name>`, the id ONNX Runtime builds
/// recorded for the same file, so a store embedded by them needs no reindex.
pub fn expected_embedding_fingerprint(config: &EngramConfig) -> Option<EmbeddingFingerprint> {
    let backend = resolve_backend(config.embeddings.backend, None);
    let provider = config.embeddings.provider.as_str();
    let specs = provider_specs(provider)?;
    let composition = config.embeddings.composition_id();
    if uses_local_engine(provider, backend) {
        // A model activated with `engramdb train` replaces the local model:
        // its own id, so switching to or from it reads as a model change.
        if let Some((model, dimensions)) =
            custom_models::embedding(provider, backend, config.embeddings.dimensions)
        {
            return Some(EmbeddingFingerprint {
                model,
                dimensions,
                composition,
            });
        }
        #[cfg(feature = "burn")]
        {
            let spec = specs.local?;
            Some(EmbeddingFingerprint {
                model: spec.model_id(),
                dimensions: spec.dimensions,
                composition,
            })
        }
        #[cfg(not(feature = "burn"))]
        {
            let _ = (specs, composition);
            None
        }
    } else {
        #[cfg(feature = "ollama")]
        {
            Some(EmbeddingFingerprint {
                model: format!("ollama/{}", specs.ollama.model_name),
                dimensions: specs.ollama.dimensions,
                composition,
            })
        }
        #[cfg(not(feature = "ollama"))]
        {
            let _ = (specs, composition);
            None
        }
    }
}

/// Read the embedding fingerprint stamped in a shared store's index state.
///
/// `store_id` is a group id (`__g_…`) or the global store id
/// (`GLOBAL_PROJECT_ID`); the paths are resolved accordingly. Returns `None`
/// when the store doesn't exist or carries no fingerprint (an unstamped
/// store — the first embed or `reindex` stamps one). One cheap file read, no
/// store open (so it never creates the store).
pub async fn shared_store_fingerprint(store_id: &str) -> Option<EmbeddingFingerprint> {
    let store_dir = if crate::storage::paths::is_group_id(store_id) {
        crate::storage::paths::group_store_dir(store_id).ok()?
    } else {
        crate::storage::paths::global_store_dir().ok()?
    };
    let state_path = crate::storage::paths::index_state_path(store_id).ok()?;
    crate::storage::index_state::read(&state_path, &store_dir)
        .await?
        .embedding
}

/// Decide whether a cross-store fan-in warrants post-merge rerank
/// **equalization** (P2, multi-project memories).
///
/// Returns `true` iff the project resolves an embedding model *and* at least one
/// of `shared_store_ids` (subscribed group ids and/or the global store id) has a
/// stamped fingerprint that differs from the project's in **any** field — model,
/// dimensions, *or* composition. A composition difference (e.g. one store
/// embedded `"{summary} {content}"` and another added title/tag signal) skews
/// cross-store ranking exactly like a model change does — the same condition
/// `embedding_status` reports as `CompositionMismatch` — so it must trigger
/// equalization too. When every shared store either matches or is unstamped, this
/// returns `false` (the same-fingerprint fast path: no extra cross-encoder pass).
/// Conservative by design: an *unstamped* store does not trigger equalization (we
/// can't prove drift; the `doctor` group check nudges a reindex instead), and a
/// keyword-only project (no embedding model) never needs it because keyword
/// scores are model-independent and already comparable.
pub async fn cross_store_equalization_needed(
    config: &EngramConfig,
    shared_store_ids: &[String],
) -> bool {
    let Some(project_fp) = expected_embedding_fingerprint(config) else {
        return false;
    };
    for id in shared_store_ids {
        if let Some(store_fp) = shared_store_fingerprint(id).await {
            // Whole-fingerprint compare (`EmbeddingFingerprint: PartialEq`) so a
            // composition-only drift is caught alongside model/dimension drift.
            if project_fp != store_fp {
                return true;
            }
        }
    }
    false
}

/// Comparison of a store's stored embedding fingerprint vs the model in use.
pub struct EmbeddingModelReport {
    pub status: EmbeddingModelStatus,
    /// Actionable, user-facing message when not consistent (else `None`).
    pub warning: Option<String>,
}

/// Evaluate a store's stored embedding fingerprint against `current` (the
/// live provider's fingerprint, or `None` when embeddings are disabled).
/// One cheap manifest read; `status` is `Match` when embeddings are off.
pub async fn embedding_model_report(
    store: &MemoryStore,
    current: Option<EmbeddingFingerprint>,
) -> EmbeddingModelReport {
    let Some(current) = current else {
        return EmbeddingModelReport {
            status: EmbeddingModelStatus::Match,
            warning: None,
        };
    };
    let stored = store.embedding_fingerprint().await.ok().flatten();
    let status = embedding_status(
        stored.as_ref(),
        &current.model,
        current.dimensions,
        current.composition.as_deref(),
    );
    // Untracked warns about vectors of unknown model vintage — but a store
    // with NO vectors has nothing stale to warn about. A brand-new project
    // is unstamped until its first embed (which stamps it — see
    // `embed_memory_with`), and without this gate every query on it claimed
    // "legacy store" and prescribed a pointless `reindex --embeddings-only`.
    // On a count failure keep the warning: false alarm beats false silence.
    if matches!(status, EmbeddingModelStatus::Untracked { .. })
        && matches!(store.has_any_chunks().await, Ok(false))
    {
        return EmbeddingModelReport {
            status: EmbeddingModelStatus::Match,
            warning: None,
        };
    }
    let warning = match &status {
        EmbeddingModelStatus::Match => None,
        EmbeddingModelStatus::Untracked { current } => Some(format!(
            "EngramDB: this store has no recorded embedding model (legacy store; \
             current model {current}). Memory search may use stale vectors — run \
             `engramdb reindex --embeddings-only` to re-embed and stamp it."
        )),
        EmbeddingModelStatus::Mismatch { stored, current } => Some(format!(
            "EngramDB: the embedding model changed (stored {stored}, current {current}). \
             Memory search is degraded until you run \
             `engramdb reindex --embeddings-only`."
        )),
        EmbeddingModelStatus::DimensionMismatch { stored, current } => Some(format!(
            "EngramDB: embedding dimensionality changed (stored {stored}, current \
             {current}). Run `engramdb reindex --embeddings-only` before using \
             memory search."
        )),
        EmbeddingModelStatus::CompositionMismatch { stored, current } => {
            let stored = stored.as_deref().unwrap_or("legacy");
            let current = current.as_deref().unwrap_or("legacy");
            Some(format!(
                "EngramDB: the embedding text composition changed (stored {stored}, \
                 current {current} — e.g. the metadata-vector default). Vectors \
                 embedded before the change are ranked inconsistently with new \
                 ones — run `engramdb reindex --embeddings-only` to re-embed."
            ))
        }
    };
    EmbeddingModelReport { status, warning }
}

/// Try to create an embedding provider for the given model name and backend.
///
/// Goes through [`provider_specs`] — the same table
/// [`expected_embedding_fingerprint`] uses — so the loaded model's identity
/// always matches the fingerprint recorded for the store. `auto` runs the
/// local model when the provider has one and falls back to Ollama when it
/// does not load (or does not exist); `burn` never falls back.
///
/// `threads` is the local model's thread count per call (`None` = every
/// CPU); see [`embedding_session_intra_threads`].
///
/// `custom` is the id of the model activated with `engramdb train` that
/// replaces the local model ([`custom_models::embedding`]) and the configured
/// width; when it does not load, the built-in model is used (warned).
fn resolve_provider(
    model: &str,
    backend: EmbeddingBackend,
    threads: Option<usize>,
    custom: Option<(&str, usize)>,
) -> Option<Arc<dyn EmbeddingProvider>> {
    #[cfg(not(feature = "custom-models"))]
    let _ = custom;
    let Some(specs) = provider_specs(model) else {
        eprintln!(
            "Warning: unknown embedding model '{}', embeddings disabled",
            model
        );
        return None;
    };
    if uses_local_engine(model, backend) {
        #[cfg(feature = "burn")]
        {
            let Some(spec) = specs.local else {
                eprintln!(
                    "Warning: embedding model '{model}' has no local model (set \
                     [embeddings].backend = \"ollama\"), embeddings disabled"
                );
                return None;
            };
            #[cfg(feature = "custom-models")]
            if let Some((id, dimensions)) = custom {
                if let Some(p) = custom_models::load_embedding(id, spec.max_tokens, dimensions) {
                    return Some(p);
                }
                tracing::warn!(
                    "the activated custom embedding model {id} did not load; using the \
                     built-in model"
                );
            }
            match BurnProvider::with_model(spec, threads) {
                Ok(p) => return Some(Arc::new(p)),
                // Debug, not warn: an offline machine with no cached model
                // takes this path on every command (the documented fallback,
                // which `doctor` reports). `RUST_LOG=debug` shows why.
                Err(e) => tracing::debug!("local embedding model unavailable: {e:#}"),
            }
        }
        #[cfg(not(feature = "burn"))]
        {
            let _ = (threads, custom);
            if backend == EmbeddingBackend::Burn {
                eprintln!(
                    "Warning: embedding backend 'burn' selected but the local model engine is \
                     not compiled in"
                );
            }
        }
        if backend == EmbeddingBackend::Burn {
            return None; // explicit local engine: no fallback
        }
    }
    #[cfg(feature = "ollama")]
    {
        OllamaProvider::try_new(specs.ollama).map(|p| Arc::new(p) as _)
    }
    #[cfg(not(feature = "ollama"))]
    {
        let _ = specs;
        if backend == EmbeddingBackend::Ollama {
            eprintln!(
                "Warning: embedding backend 'ollama' selected but Ollama support is not compiled in"
            );
        }
        None
    }
}

/// The configured embedding model on the local engine, **only when its
/// files are already in the model cache**; otherwise `None`.
///
/// For latency-bound callers (the UserPromptSubmit hook) that would rather do
/// without a model than wait: unlike [`resolve_engine_providers`] this never
/// downloads a model and never falls back to Ollama (whose client waits up to
/// its request timeout when no server answers). It loads nothing else — no
/// NLI, reranker or T5. Blocking: run it off the async runtime.
pub fn cached_local_embedding_provider(
    config: &crate::types::EngramConfig,
) -> Option<Arc<dyn EmbeddingProvider>> {
    let backend = resolve_backend(config.embeddings.backend, None);
    if !local_embedding_cached(config, backend) {
        return None;
    }
    #[cfg(feature = "burn")]
    {
        let spec = local_spec(config.embeddings.provider.as_str())?;
        BurnProvider::try_with_model(spec, None).map(|p| Arc::new(p) as _)
    }
    #[cfg(not(feature = "burn"))]
    None
}

/// Whether `config`'s embedding model can be loaded locally without a
/// download or an Ollama fallback: the backend runs it on the local engine,
/// the engine is compiled in, and the model files are already in the cache.
///
/// The daemon's UserPromptSubmit path uses this to decide whether warming
/// the model in the background is worth starting.
pub fn local_embedding_cached(
    config: &crate::types::EngramConfig,
    backend: crate::types::EmbeddingBackend,
) -> bool {
    let provider = config.embeddings.provider.as_str();
    if !uses_local_engine(provider, backend) {
        return false;
    }
    #[cfg(feature = "burn")]
    return local_spec(provider).is_some_and(|s| s.is_cached());
    #[cfg(not(feature = "burn"))]
    false
}

/// Threads per member of an embedding pool:
/// [`EmbeddingsConfig::session_intra_threads`](crate::types::config::EmbeddingsConfig::session_intra_threads)
/// (every CPU for a single member, `cores / pool` for a pool).
fn embedding_session_intra_threads(pool_size: usize, cores: usize) -> Option<usize> {
    crate::types::config::EmbeddingsConfig::session_intra_threads(pool_size, cores)
}

/// The model-backed providers a [`RetrievalEngine`] is wired with.
///
/// Each field is an `Arc` over an in-memory model (embedding
/// model, NLI classifier, cross-encoder reranker). Building these is the
/// expensive part of engine construction — loading the embedding model alone
/// takes a few hundred ms. The providers carry no per-store state, so
/// each model is safely shared across every project and every tool call:
/// [`ProviderCache`] keeps one copy of each model per process and assembles a
/// project's providers from those shared copies.
#[derive(Clone, Default)]
pub struct EngineProviders {
    pub embedding: Option<Arc<dyn EmbeddingProvider>>,
    pub nli: Option<Arc<dyn NliProvider>>,
    pub reranker: Option<Arc<dyn Reranker>>,
    /// Abstractive (T5) title generator, when `title.strategy = "t5"`.
    /// Keyword titling is in-process and cheap so it is never cached here;
    /// caching exists precisely because building T5 is an
    /// encoder+decoder load that otherwise ran on *every* `create`.
    pub title: Option<Arc<dyn crate::title::TitleGenerator>>,
}

/// `config` with only the models a read uses switched on: the embedding
/// model and the reranker. NLI and T5 titles serve writes only (contradiction
/// checks, link proposals, titles), so a read that resolves its providers
/// from the full config loads them for nothing: on the network server the
/// first all-stores query loaded the NLI model and a T5 pool (each T5 member
/// a ~66 MB model and a ~43 MB tokenizer), several hundred MiB of RSS that a
/// read-only workload never used. Resolve a read's providers from this, and
/// build its engine from the unchanged `config`.
pub fn read_model_config(config: &EngramConfig) -> EngramConfig {
    let mut c = config.clone();
    c.nli.enabled = false;
    c.title.strategy = crate::types::TitleStrategy::Keyword;
    c
}

/// `config` with only the embedding model switched on: what an engine needs
/// to embed memories a sync apply wrote ([`read_model_config`] without the
/// reranker, which ranks query results only).
pub fn embed_model_config(config: &EngramConfig) -> EngramConfig {
    let mut c = read_model_config(config);
    c.rerank.enabled = false;
    c
}

/// Load the model-backed providers selected by `config`.
///
/// This is the heavyweight step: it loads the local models for the
/// embedding model (always attempted) and, when enabled, the NLI, reranker and
/// T5 title models. It performs blocking model loading. One-shot callers (the
/// CLI) call it once and exit; long-lived ones go through [`ProviderCache`],
/// which loads each model through the same per-model builders below and
/// shares it between every project whose settings select it.
pub fn resolve_engine_providers(
    config: &crate::types::EngramConfig,
    backend_override: Option<EmbeddingBackend>,
    embedding_pool_size: usize,
) -> EngineProviders {
    let backend = resolve_backend(config.embeddings.backend, backend_override);
    let provider = config.embeddings.provider.as_str();
    let custom_embedding =
        custom_models::embedding(provider, backend, config.embeddings.dimensions).map(|(id, _)| id);
    let mut providers = EngineProviders {
        embedding: build_embedding_pool(
            provider,
            backend,
            config.embeddings.dimensions,
            embedding_pool_size,
            custom_embedding.as_deref(),
        )
        .map(|(pool, _)| pool),
        ..EngineProviders::default()
    };
    if let Some(model) = model_policy::permitted_nli_model(&config.nli) {
        let custom = custom_models::active_id(custom_models::Role::Nli);
        providers.nli = build_nli(model, custom.as_deref());
    }
    if config.rerank.enabled {
        let custom = custom_models::active_id(custom_models::Role::Rerank);
        providers.reranker = build_reranker(&config.rerank.model, custom.as_deref());
    }
    if config.title.strategy == crate::title::TitleStrategy::T5 {
        providers.title = build_t5_pool(t5_pool_request(
            config,
            embedding_pool_size,
            crate::types::config::available_cores(),
        ))
        .map(|(pool, _)| pool);
    }
    providers
}

/// The T5 title pool size a caller asks for. The CLI passes
/// `embedding_pool_size == 1` (one-shot, no concurrency) — don't pay N× the
/// heavy T5 load there; long-lived daemon / MCP callers (pool > 1) pool T5 too.
pub(crate) fn t5_pool_request(
    config: &EngramConfig,
    embedding_pool_size: usize,
    cores: usize,
) -> usize {
    if embedding_pool_size <= 1 {
        1
    } else {
        config.title.resolved_pool_size(cores)
    }
}

/// Build an embedding pool of `pool_size` independent sessions of one model.
///
/// Round-robining across several sessions keeps concurrent callers (the
/// daemon serving N agent sessions) from all serializing behind one session's
/// mutex. A first-load failure leaves the pool empty → embeddings disabled,
/// exactly as a single-load failure behaved before; a later session failing
/// just yields a smaller pool (graceful degradation). Returns the pool and
/// how many sessions it really has. Blocking.
///
/// `custom` names the model activated with `engramdb train` that replaces
/// the local model ([`custom_models::embedding`]); `None` loads the built-in
/// model exactly as before.
pub(crate) fn build_embedding_pool(
    provider_name: &str,
    backend: EmbeddingBackend,
    configured_dimensions: usize,
    pool_size: usize,
    custom: Option<&str>,
) -> Option<(Arc<dyn EmbeddingProvider>, usize)> {
    let custom = custom.map(|id| (id, configured_dimensions));
    let intra_threads =
        embedding_session_intra_threads(pool_size, crate::types::config::available_cores());
    let mut sessions: Vec<Arc<dyn EmbeddingProvider>> = Vec::with_capacity(pool_size.max(1));
    for _ in 0..pool_size.max(1) {
        // Members after the first share its weights when the provider can
        // (`EmbeddingProvider::share_weights`): one copy of the model, one
        // thread team per member.
        let member = match sessions.first() {
            Some(first) => first
                .share_weights()
                .or_else(|| resolve_provider(provider_name, backend, intra_threads, custom)),
            None => resolve_provider(provider_name, backend, intra_threads, custom),
        };
        match member {
            Some(p) => sessions.push(p),
            None => break,
        }
    }
    let built = sessions.len();
    let provider = crate::embeddings::PooledEmbeddingProvider::build(sessions)?;
    if provider.dimensions() != configured_dimensions {
        // Deliberately a warning, not a hard error: the Auto backend can
        // legitimately fall back to a provider with different dimensions
        // (e.g. the local model unavailable → Ollama) and graceful
        // degradation is the contract — operations must keep working.
        // Corruption is impossible regardless: the index is sized
        // from the config value, `LmdbIndex::upsert_chunks` rejects
        // wrong-width vectors at write time, `vector_search` rejects them
        // at read time, and the embedding-fingerprint check reports the
        // drift via `doctor`/open-time warnings.
        tracing::warn!(
            "Embedding provider '{}' produces {}-dimensional vectors but \
             [embeddings].dimensions = {}. Embeddings will be rejected at write \
             time until this is fixed — set [embeddings].dimensions = {} in \
             config.toml, then run `engramdb reindex --embeddings-only`.",
            provider_name,
            provider.dimensions(),
            configured_dimensions,
            provider.dimensions(),
        );
    }
    Some((provider, built))
}

/// Load the NLI contradiction model on the local engine. Blocking.
///
/// Refuses a repository the model policy does not permit
/// ([`model_policy::nli_repo_permitted`]) before anything touches the model
/// cache or the network. The callers ask the policy first; this is the last
/// line, so no path can load an unlisted repository by calling here directly.
///
/// `custom` names the NLI model activated with `engramdb train`, which
/// replaces `model` once the policy permitted `model`; when it does not load,
/// `model` is loaded (warned).
pub(crate) fn build_nli(model: &str, custom: Option<&str>) -> Option<Arc<dyn NliProvider>> {
    if let Err(reason) =
        model_policy::nli_repo_permitted(model, model_policy::custom_repos_allowed())
    {
        tracing::warn!("{reason}");
        return None;
    }
    #[cfg(feature = "custom-models")]
    if let Some(id) = custom {
        if let Some(p) = custom_models::load_nli(id) {
            return Some(p);
        }
        tracing::warn!("the activated custom NLI model {id} did not load; using {model}");
    }
    #[cfg(not(feature = "custom-models"))]
    let _ = custom;
    #[cfg(feature = "burn")]
    {
        match LocalNliProvider::try_new(model) {
            Some(provider) => Some(Arc::new(provider)),
            None => {
                eprintln!("Warning: NLI contradiction detection enabled but model unavailable");
                None
            }
        }
    }
    #[cfg(not(feature = "burn"))]
    {
        let _ = model;
        eprintln!(
            "Warning: NLI contradiction detection is enabled but unavailable on a build \
             without the local model engine; continuing without it"
        );
        None
    }
}

/// Load the cross-encoder reranker on the local engine. Blocking.
///
/// `custom` names the reranker activated with `engramdb train`, which
/// replaces `model`; when it does not load, `model` is loaded (warned).
pub(crate) fn build_reranker(model: &str, custom: Option<&str>) -> Option<Arc<dyn Reranker>> {
    #[cfg(feature = "custom-models")]
    if let Some(id) = custom {
        if let Some(r) = custom_models::load_reranker(id) {
            return Some(r);
        }
        tracing::warn!("the activated custom reranker {id} did not load; using {model}");
    }
    #[cfg(not(feature = "custom-models"))]
    let _ = custom;
    #[cfg(feature = "burn")]
    {
        match LocalReranker::load(model) {
            Ok(reranker) => Some(reranker),
            Err(e) => {
                eprintln!("Warning: reranker init failed, continuing without: {e:#}");
                None
            }
        }
    }
    #[cfg(not(feature = "burn"))]
    {
        let _ = model;
        eprintln!("Warning: reranker is enabled but unavailable on this build");
        None
    }
}

/// Build the T5 title generator pool on the local engine. Blocking.
///
/// Caching it (rather than building it per `create`) means the long-lived
/// daemon / MCP server loads it once instead of on every `create`, and under
/// concurrency, pooling it cuts the dominant create-path tail latency. Each
/// member gets `cores / pool_size` threads so `pool × threads ≤ cores`.
/// Returns the pool and how many members it really has.
pub(crate) fn build_t5_pool(
    pool_size: usize,
) -> Option<(Arc<dyn crate::title::TitleGenerator>, usize)> {
    #[cfg(feature = "burn")]
    {
        let cores = crate::types::config::available_cores();
        let pool_size = pool_size.max(1);
        let threads = (pool_size > 1).then(|| (cores / pool_size).max(1));
        let mut generators: Vec<Arc<dyn crate::title::TitleGenerator>> =
            Vec::with_capacity(pool_size);
        // One model; every further member shares its weights and tokenizer
        // with its own thread team (`T5TitleGenerator::share`).
        if let Some(first) = crate::title::t5::T5TitleGenerator::try_with_threads(threads) {
            for _ in 1..pool_size {
                generators.push(Arc::new(first.share()));
            }
            generators.insert(0, Arc::new(first));
        }
        let built = generators.len();
        let pool = crate::title::PooledTitleGenerator::build(generators);
        if pool.is_none() {
            eprintln!("Warning: title strategy 't5' configured but the T5 model is unavailable");
        }
        pool.map(|pool| (pool, built))
    }
    #[cfg(not(feature = "burn"))]
    {
        let _ = pool_size;
        None
    }
}

/// Assemble a [`RetrievalEngine`] from a store, config, and pre-built
/// providers. This is the cheap part of engine construction — it just wires
/// already-loaded model sessions onto the per-store engine, doing no I/O or
/// model loading.
pub fn assemble_engine(
    store: MemoryStore,
    config: crate::types::EngramConfig,
    providers: EngineProviders,
) -> RetrievalEngine {
    let mut engine = RetrievalEngine::new(store, config);
    if let Some(p) = providers.embedding {
        engine = engine.with_embedding_provider(p);
    }
    if let Some(p) = providers.nli {
        engine = engine.with_nli_provider(p);
    }
    if let Some(r) = providers.reranker {
        engine = engine.with_reranker(r);
    }
    if let Some(t) = providers.title {
        engine = engine.with_title_provider(t);
    }
    engine
}

/// Build a `RetrievalEngine` with optional embeddings and reranker from a store + config path.
///
/// This is the shared helper that CLI and MCP callers use so they don't duplicate
/// the provider wiring.  Returns an engine that always works for storage operations;
/// embeddings and reranking are attached on a best-effort basis.  Vector storage is
/// handled by the MemoryStore's integrated index.
///
/// This rebuilds the model providers on every call. Long-lived callers that
/// invoke this per request (the MCP server) should instead cache
/// [`resolve_engine_providers`] and use [`assemble_engine`] so the embedding
/// model isn't reloaded on every tool call.
pub async fn build_engine(
    store: MemoryStore,
    config_path: &std::path::Path,
    backend_override: Option<EmbeddingBackend>,
) -> RetrievalEngine {
    let config = crate::storage::config::load_config_or_default(config_path).await;
    // The CLI is one-shot (one op, then exit) with no concurrency, so a pool
    // would only pay N× the ~240ms model load for no throughput gain. Force
    // a single embedding session here regardless of config; pool auto-sizing
    // is for the long-lived daemon / MCP server.
    let providers = resolve_engine_providers(&config, backend_override, 1);
    assemble_engine(store, config, providers)
}

/// Build a `RetrievalEngine` with **no** model providers from a store + config path.
///
/// For callers that provably never exercise embeddings, NLI, reranking, or
/// title generation — e.g. the Claude Code hook handlers, whose queries carry
/// no query text (`query: None` → the engine's semantic step is skipped and
/// scoring is `scope_only`) and which never create memories. Unlike
/// [`build_engine`], this skips [`resolve_engine_providers`] entirely,
/// avoiding the embedding model load (plus the T5
/// encoder+decoder init when `title.strategy = "t5"`) on every invocation.
pub async fn build_engine_without_providers(
    store: MemoryStore,
    config_path: &std::path::Path,
) -> RetrievalEngine {
    let config = crate::storage::config::load_config_or_default(config_path).await;
    assemble_engine(store, config, EngineProviders::default())
}

#[cfg(test)]
mod sync_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// The direct path refuses an unlisted NLI repository on policy, before
    /// the loader looks at the model cache or the network. (One process per
    /// test under nextest, so the env changes are isolated.)
    #[test]
    fn build_nli_refuses_an_unlisted_repo_without_touching_the_cache() {
        let cache = tempfile::tempdir().unwrap();
        std::env::set_var("ENGRAMDB_MODEL_CACHE_DIR", cache.path());
        std::env::set_var("ENGRAMDB_OFFLINE", "1");

        assert!(model_policy::nli_repo_permitted(
            "attacker/repo",
            model_policy::custom_repos_allowed()
        )
        .unwrap_err()
        .contains("allow_custom_model_repos"));
        assert!(build_nli("attacker/repo", None).is_none());
        assert_eq!(
            std::fs::read_dir(cache.path()).unwrap().count(),
            0,
            "a refused repository must leave the model cache untouched"
        );

        let mut config = EngramConfig::default();
        config.nli.enabled = true;
        config.nli.model = "attacker/repo".to_string();
        assert!(model_policy::permitted_nli_model(&config.nli).is_none());
    }

    /// Pooled embedding members split the cores; a single member uses
    /// every CPU (`None`).
    #[test]
    fn embedding_session_threads_split_the_cores() {
        assert_eq!(embedding_session_intra_threads(1, 8), None);
        assert_eq!(embedding_session_intra_threads(2, 4), Some(2));
        assert_eq!(embedding_session_intra_threads(4, 8), Some(2));
    }

    fn local_config(provider: &str) -> EngramConfig {
        let mut config = EngramConfig::default();
        provider.clone_into(&mut config.embeddings.provider);
        // Pin the backend so the expected fingerprint is deterministic
        // regardless of the `ollama` feature / backend auto-resolution.
        config.embeddings.backend = EmbeddingBackend::Burn;
        config
    }

    /// `KNOWN_PROVIDERS` is the only enumeration of the `provider_specs`
    /// match: every entry must resolve (spec and fingerprint), and a name
    /// outside it must not.
    #[test]
    fn known_providers_all_resolve() {
        for name in KNOWN_PROVIDERS {
            let info = provider_info(name).unwrap_or_else(|| panic!("{name} does not resolve"));
            if let Some(size) = info.approx_download {
                assert!(size.starts_with('~'), "{name}");
            }
            let mut config = EngramConfig::default();
            config.embeddings.provider = (*name).to_string();
            #[cfg(all(feature = "burn", feature = "ollama"))]
            assert!(
                expected_embedding_fingerprint(&config).is_some(),
                "{name} has no fingerprint"
            );
        }
        assert_eq!(provider_info("onnx").unwrap().display_name, "all-minilm");
        assert!(provider_info("definitely-not-a-model").is_none());
        assert!(provider_specs("definitely-not-a-model").is_none());
    }

    /// The provider table in `engram-types` (which `[embeddings].dimensions`
    /// defaults from) and `provider_specs` must agree on every name and on
    /// every backend's width; a name outside the table must resolve to
    /// nothing, the documented off switch included.
    #[test]
    fn provider_specs_covers_exactly_the_known_providers() {
        for (name, width) in engram_types::EMBEDDING_PROVIDERS {
            let _specs = provider_specs(name).unwrap_or_else(|| panic!("{name} does not resolve"));
            #[cfg(feature = "ollama")]
            assert_eq!(_specs.ollama.dimensions, *width, "{name} (ollama)");
            #[cfg(feature = "burn")]
            {
                if let Some(l) = _specs.local {
                    assert_eq!(l.dimensions, *width, "{name} (local)");
                }
                assert_eq!(
                    _specs.local.is_some(),
                    _specs.approx_download.is_some(),
                    "{name}: a download size exactly when there is a local model"
                );
            }
            let _ = width;
        }
        assert_eq!(
            KNOWN_PROVIDERS.len(),
            engram_types::EMBEDDING_PROVIDERS.len()
        );
        assert!(provider_specs(engram_types::EMBEDDINGS_OFF).is_none());
        assert!(provider_specs("definitely-not-a-model").is_none());
    }

    #[test]
    fn provider_specs_table_resolves_known_and_rejects_unknown() {
        for known in [
            "onnx",
            "all-minilm",
            "all-minilm-l6",
            "all-minilm-l12",
            "nomic-embed-text",
            "mxbai-embed-large",
        ] {
            assert!(provider_specs(known).is_some(), "{known}");
        }
        // Removed with ONNX Runtime: now unknown, so embeddings are disabled
        // and the config check reports it, rather than a substitute model.
        for removed in [
            "all-minilm-l12-fp32",
            "all-minilm-l12-int8",
            "all-minilm-l6-int8",
            "mxbai-embed-large-q",
            "bge-large-en-q",
            "gte-large-en-q",
        ] {
            assert!(provider_specs(removed).is_none(), "{removed}");
        }
        assert!(provider_specs("definitely-not-a-model").is_none());
    }

    /// The depth pins must select genuinely different models, and `all-minilm`
    /// must track the shipped default. Without this, a user pinning
    /// `all-minilm-l6` to avoid the L12 reindex would silently get L12 anyway.
    /// The ids are the ones ONNX Runtime builds recorded for the same files,
    /// so their stores need no reindex.
    #[cfg(feature = "burn")]
    #[test]
    fn minilm_depth_pins_are_distinct_and_default_tracks_l12() {
        let l6 = expected_embedding_fingerprint(&local_config("all-minilm-l6")).unwrap();
        let l12 = expected_embedding_fingerprint(&local_config("all-minilm-l12")).unwrap();
        let default = expected_embedding_fingerprint(&local_config("all-minilm")).unwrap();
        let alias = expected_embedding_fingerprint(&local_config("onnx")).unwrap();
        assert_eq!(l6.model, "onnx/all-MiniLM-L6-v2-u8");
        assert_eq!(l12.model, "onnx/all-MiniLM-L12-v2-u8");
        assert_ne!(l6.model, l12.model);
        assert_eq!(default.model, l12.model, "default must be L12");
        assert_eq!(alias, default);
        // Same dimensionality across the family: swapping depth needs a
        // re-embed, never a schema or config change.
        assert_eq!(l6.dimensions, l12.dimensions);
    }

    /// `auto` records the local model when the provider has one and the
    /// Ollama model when it does not; `burn` never records a stand-in.
    #[cfg(all(feature = "burn", feature = "ollama"))]
    #[test]
    fn auto_records_the_local_model_else_ollama() {
        let mut auto = local_config("all-minilm");
        auto.embeddings.backend = EmbeddingBackend::Auto;
        assert_eq!(
            expected_embedding_fingerprint(&auto),
            expected_embedding_fingerprint(&local_config("all-minilm"))
        );
        let mut nomic = local_config("nomic-embed-text");
        assert!(expected_embedding_fingerprint(&nomic).is_none());
        nomic.embeddings.backend = EmbeddingBackend::Auto;
        assert_eq!(
            expected_embedding_fingerprint(&nomic).unwrap().model,
            "ollama/nomic-embed-text"
        );
    }

    #[test]
    fn expected_fingerprint_is_none_for_unknown_provider() {
        assert!(expected_embedding_fingerprint(&local_config("nope")).is_none());
    }

    /// An unstamped store with NO vectors is a fresh project, not a "legacy
    /// store": the report must say Match with no warning (there is nothing
    /// stale to re-embed). Once unknown-vintage vectors exist, the Untracked
    /// warning — and its `reindex --embeddings-only` remediation — is real
    /// and must come back.
    #[tokio::test]
    async fn untracked_report_requires_existing_vectors() {
        use crate::storage::manifest::EmbeddingFingerprint;

        let temp_dir = tempfile::TempDir::new().unwrap();
        let store = MemoryStore::init(temp_dir.path(), &crate::storage::InMemoryRegistry::new())
            .await
            .unwrap();
        let current = EmbeddingFingerprint {
            model: "onnx/all-MiniLM-L6-v2-q".to_string(),
            dimensions: 384,
            composition: None,
        };

        // Fresh store: unstamped, zero vectors — quiet.
        let report = embedding_model_report(&store, Some(current.clone())).await;
        assert!(matches!(report.status, EmbeddingModelStatus::Match));
        assert!(report.warning.is_none(), "fresh store must not warn");

        // Same store with vectors of unknown vintage — the warning is real.
        let mut memory = crate::types::Memory::new(
            crate::types::MemoryType::Context,
            "legacy",
            "body",
            crate::types::Provenance::human(),
        );
        memory.visibility = crate::types::Visibility::Shared;
        store.create(&memory).await.unwrap();
        store
            .upsert_chunks(&memory.id, vec![vec![0.3f32; 384]])
            .await
            .unwrap();

        let report = embedding_model_report(&store, Some(current)).await;
        assert!(matches!(
            report.status,
            EmbeddingModelStatus::Untracked { .. }
        ));
        assert!(
            report.warning.is_some(),
            "unknown-vintage vectors must warn"
        );
    }

    /// The hook handlers' construction path: no embedding/NLI/reranker/title
    /// provider may be wired, regardless of config (the default config has
    /// embeddings enabled and `title.strategy = "t5"`, which `build_engine`
    /// would resolve). This is what keeps hook invocations free of any
    /// model load.
    #[tokio::test]
    async fn build_engine_without_providers_wires_no_models() {
        let temp_dir = tempfile::TempDir::new().unwrap();
        let store = MemoryStore::init(temp_dir.path(), &crate::storage::InMemoryRegistry::new())
            .await
            .unwrap();
        let config_path = temp_dir.path().join(".engramdb").join("config.toml");

        let engine = build_engine_without_providers(store, &config_path).await;

        assert!(!engine.embeddings_available());
        assert!(!engine.nli_available());
        assert!(engine.title_generator().is_none());
    }

    /// Pins the hook-safety guarantee the reranking-on-by-default change
    /// depends on: even with `[rerank].enabled = true` explicitly configured
    /// (the new shipped default, not just an omitted section), the hook
    /// construction path never wires a reranker, so `reranking_available()`
    /// must stay false. `EngineProviders::default()` has no reranker
    /// regardless of config — this is what keeps `PreToolUse` / `SessionStart`
    /// / `UserPromptSubmit` (which fire on every Read/Write/Edit) free of the
    /// ~150 ms/query cross-encoder cost.
    #[tokio::test]
    async fn hook_engine_never_reranks() {
        let temp_dir = tempfile::TempDir::new().unwrap();
        let store = MemoryStore::init(temp_dir.path(), &crate::storage::InMemoryRegistry::new())
            .await
            .unwrap();
        let config_path = temp_dir.path().join(".engramdb").join("config.toml");

        let mut config = crate::types::EngramConfig::default();
        assert!(
            config.rerank.enabled,
            "test assumes the shipped default is already enabled=true; \
             writing it explicitly below either way so the assertion holds \
             even if that default ever changes back"
        );
        config.rerank.enabled = true;
        config.to_toml_file(&config_path).unwrap();

        let engine = build_engine_without_providers(store, &config_path).await;

        assert!(
            !engine.reranking_available(),
            "hook engine must never rerank, even with rerank.enabled = true in config"
        );
    }

    /// Every spec a config string can select must appear in
    /// `ALL_BURN_EMBEDDING_SPECS`, the list that maps a cached model
    /// directory back to the model that created it. A spec missing from it
    /// would read as an unattributable directory, which tooling may treat as
    /// unused and delete.
    #[cfg(feature = "burn")]
    #[test]
    fn every_configurable_embedding_spec_is_enumerable() {
        use crate::embeddings::ALL_BURN_EMBEDDING_SPECS;
        for provider in KNOWN_PROVIDERS {
            let Some(spec) = provider_specs(provider).and_then(|s| s.local) else {
                continue;
            };
            assert!(
                ALL_BURN_EMBEDDING_SPECS.iter().any(|s| s.name == spec.name),
                "provider '{provider}' selects '{}', missing from ALL_BURN_EMBEDDING_SPECS",
                spec.name
            );
        }
    }

    /// The actual safety property the `provider_specs` unification
    /// protects: the cheap, model-load-free `expected_embedding_fingerprint`
    /// must equal what the *live* provider reports via `model_id()`. If they
    /// ever diverge, model-change detection silently passes mismatched
    /// vectors. Locks the fingerprint path and the resolve path to the same
    /// table.
    #[cfg(feature = "burn")]
    #[test]
    fn expected_fingerprint_matches_live_default_provider() {
        let Some(provider) =
            engram_test_support::model_or_skip("the default embedding model", BurnProvider::new())
        else {
            return;
        };
        let fp = expected_embedding_fingerprint(&local_config("onnx")).unwrap();
        assert_eq!(fp.model, provider.model_id());
        assert_eq!(fp.dimensions, provider.dimensions());
    }

    // P2: `cross_store_equalization_needed` must fire only on a *confirmed*
    // embedding-fingerprint difference between the project and a shared store —
    // the same-fingerprint (and unstamped-store) cases take the fast path.
    #[tokio::test]
    async fn cross_store_equalization_needed_detects_drift() {
        use crate::storage::manifest::EmbeddingFingerprint;
        use crate::types::EngramConfig;

        // Stamp a shared store's index state.
        async fn stamp(store_id: &str, fp: &EmbeddingFingerprint) {
            let path = crate::storage::paths::index_state_path(store_id).unwrap();
            let mut m = crate::storage::index_state::load(&path)
                .await
                .unwrap()
                .unwrap();
            m.embedding = Some(fp.clone());
            crate::storage::index_state::save(&path, &m).await.unwrap();
        }

        let config = EngramConfig::default();
        // Skip when this build resolves no embedding model (nothing to drift).
        let Some(project_fp) = expected_embedding_fingerprint(&config) else {
            return;
        };

        // No shared stores → never needs equalization.
        assert!(!cross_store_equalization_needed(&config, &[]).await);

        // Freshly created but *unstamped* group store → conservative fast path
        // (we can't confirm drift, so we don't equalize).
        let gid_untracked = crate::storage::paths::compute_group_id("equalize-untracked");
        drop(MemoryStore::init_group(&gid_untracked).await.unwrap());
        assert!(shared_store_fingerprint(&gid_untracked).await.is_none());
        assert!(!cross_store_equalization_needed(&config, &[gid_untracked]).await);

        // Group stamped with the SAME fingerprint → fast path (false).
        let gid_same = crate::storage::paths::compute_group_id("equalize-same");
        drop(MemoryStore::init_group(&gid_same).await.unwrap());
        stamp(&gid_same, &project_fp).await;
        assert_eq!(
            shared_store_fingerprint(&gid_same).await,
            Some(project_fp.clone())
        );
        assert!(!cross_store_equalization_needed(&config, std::slice::from_ref(&gid_same)).await);

        // Group stamped with a DIFFERENT model → needs equalization (true).
        let gid_diff = crate::storage::paths::compute_group_id("equalize-diff");
        drop(MemoryStore::init_group(&gid_diff).await.unwrap());
        let drifted = EmbeddingFingerprint {
            model: format!("{}-X", project_fp.model),
            dimensions: project_fp.dimensions,
            composition: project_fp.composition.clone(),
        };
        stamp(&gid_diff, &drifted).await;
        assert!(cross_store_equalization_needed(&config, std::slice::from_ref(&gid_diff)).await);

        // Composition-only drift (same model + dims) → still needs equalization
        // (whole-fingerprint compare), because it skews cross-store ranking just
        // like a model change.
        let gid_comp = crate::storage::paths::compute_group_id("equalize-composition");
        drop(MemoryStore::init_group(&gid_comp).await.unwrap());
        let comp_drift = EmbeddingFingerprint {
            model: project_fp.model.clone(),
            dimensions: project_fp.dimensions,
            composition: Some(format!(
                "{}-alt",
                project_fp.composition.clone().unwrap_or_default()
            )),
        };
        stamp(&gid_comp, &comp_drift).await;
        assert!(
            cross_store_equalization_needed(&config, std::slice::from_ref(&gid_comp)).await,
            "composition-only drift must trigger equalization"
        );

        // Global store id routes through the `else` (global) branch of
        // `shared_store_fingerprint` — a drifted global store is detected via
        // GLOBAL_PROJECT_ID, not just group ids.
        use crate::storage::paths::GLOBAL_PROJECT_ID;
        drop(MemoryStore::open_global().await.unwrap());
        let global_id = GLOBAL_PROJECT_ID.to_string();
        stamp(&global_id, &drifted).await;
        assert_eq!(shared_store_fingerprint(&global_id).await, Some(drifted));
        assert!(
            cross_store_equalization_needed(&config, std::slice::from_ref(&global_id)).await,
            "a drifted global store must be detected via GLOBAL_PROJECT_ID"
        );

        // Mixed aligned + drifted → any single drift triggers equalization.
        assert!(cross_store_equalization_needed(&config, &[gid_same, gid_diff]).await);
    }
}
