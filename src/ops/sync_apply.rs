//! Applying ops received from another replica (server plan §6.8, Phase 1.2).
//!
//! The storage half ([`MemoryStore::apply_remote`]) folds the ops, writes
//! the materialized files and refreshes the index and edges. This half
//! starts the background embeds for the memories it wrote, with nothing
//! after them: no automatic link proposals, no NLI auto-challenges and no
//! usage events. Each of those happened once, on the replica of the
//! original write; running them again here would multiply them on every
//! replica.
//!
//! Curated summaries (§7.3) are applied here too, after the store's own
//! apply: they need the embedding model, which the storage crate lacks.

use crate::retrieval::RetrievalEngine;
use crate::storage::store::apply::ApplyOutcome;
use crate::storage::store::scan::ScanReport;
use engram_types::sync::Op;

/// Apply `ops` to the engine's store and spawn the embeds of the memories
/// it wrote (a memory whose embedding text is unchanged keeps its vectors
/// without a model call). The returned handle, when any, finishes when
/// the embeds have; callers that do not wait are still drained at shutdown
/// with the other ingests.
pub async fn apply_remote(
    engine: &RetrievalEngine,
    ops: &[Op],
) -> anyhow::Result<(ApplyOutcome, Option<tokio::task::JoinHandle<()>>)> {
    let outcome = engine.store().apply_remote(ops).await?;
    let embeds = engine.spawn_embed_applied(outcome.written.clone());
    crate::ops::harvest_index::apply_replicated_summaries(
        engine,
        &engine.store().project_id,
        &crate::storage::summary_sync::received(ops),
    )
    .await;
    Ok((outcome, embeds))
}

/// After a re-bootstrap: bring every curated summary the new fold holds
/// to the conversation index (§7.3).
pub async fn apply_all_summaries(engine: &RetrievalEngine) {
    let project_id = engine.store().project_id.clone();
    let pid = project_id.clone();
    let sessions: Vec<String> =
        match tokio::task::spawn_blocking(move || crate::storage::summary_sync::snapshot(&pid))
            .await
        {
            Ok(Ok(Some(m))) => m.into_keys().collect(),
            Ok(Ok(None)) => return,
            Ok(Err(e)) => {
                tracing::warn!("curated summaries: the op log did not answer ({e})");
                return;
            }
            Err(e) => {
                tracing::warn!("curated summaries: the op log did not answer ({e})");
                return;
            }
        };
    crate::ops::harvest_index::apply_replicated_summaries(engine, &project_id, &sessions).await;
}

/// Run the external-change scan (server plan §6.6) on the engine's store
/// and spawn the embeds of the memories whose index row it changed, with
/// no follow-ups (as for applied ops). The sync loop calls this before each
/// push; `reindex` scans on its own.
pub async fn scan_external(
    engine: &RetrievalEngine,
) -> anyhow::Result<(ScanReport, Option<tokio::task::JoinHandle<()>>)> {
    let report = engine.store().scan_external().await?;
    let embeds = engine.spawn_embed_applied(report.changed.clone());
    Ok((report, embeds))
}

/// [`scan_external`] comparing every file with the fold
/// (`MemoryStore::scan_external_full`): the device sync's first scan of a
/// store in a process, which catches edits made while sync was off.
pub async fn scan_external_full(
    engine: &RetrievalEngine,
) -> anyhow::Result<(ScanReport, Option<tokio::task::JoinHandle<()>>)> {
    let report = engine.store().scan_external_full().await?;
    let embeds = engine.spawn_embed_applied(report.changed.clone());
    Ok((report, embeds))
}
