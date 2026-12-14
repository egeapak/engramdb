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
//! Nothing ships ops yet (that is Phase 3's sync loop); this is the entry
//! point it will call.

use crate::retrieval::RetrievalEngine;
use crate::storage::store::apply::ApplyOutcome;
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
    Ok((outcome, embeds))
}
