//! Garbage collection operation.
//!
//! GC runs in two phases so the destructive part can be re-validated:
//!
//! 1. **Planning** ([`plan_gc`]) — lock-free snapshot: score every memory and
//!    collect those below the threshold as candidates.
//! 2. **Execution** ([`execute_gc_plan`]) — for each candidate, re-read and
//!    re-score the memory *under the per-project write lock* (via
//!    [`MemoryStore::delete_if`]) immediately before deleting. A candidate
//!    that was concurrently updated (criticality raised, challenge resolved —
//!    detected via `updated_at`), no longer scores below the threshold, or
//!    was concurrently deleted is **skipped**, never deleted on the stale
//!    score and never an error.
//!
//! [`gc_memories`] is the one-shot wrapper both CLI and MCP call.

use crate::scoring::{composite_score, ScoringContext};
use crate::storage::MemoryStore;
use crate::types::{EngramConfig, MemoryType};
use anyhow::Result;
use chrono::{DateTime, Utc};

/// Why a memory was planned for deletion (drives the execution-time
/// re-validation predicate).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GcReason {
    /// Composite score below the GC threshold (the pre-epistemic rule).
    LowScore,
    /// Validity window closed longer ago than
    /// `[epistemic] invalidated_retention_days` (§2.4 retention).
    InvalidatedRetention,
    /// A handoff continued or closed longer ago than `[handoff]
    /// keep_closed_days`, with no open successor (plan D5). Handoffs are
    /// judged by this rule only.
    HandoffRetention,
}

/// A GC deletion candidate identified during the planning phase.
#[derive(Debug, Clone)]
pub struct GcCandidate {
    pub id: String,
    /// `updated_at` observed at scoring time. Execution skips the deletion
    /// if the memory has been modified since (the score is stale).
    pub updated_at: DateTime<Utc>,
    pub reason: GcReason,
}

/// The lock-free planning snapshot: what GC *would* delete.
#[derive(Debug)]
pub struct GcPlan {
    pub candidates: Vec<GcCandidate>,
    /// IDs found in index but missing from data store. Suggests reindex is needed.
    pub stale_entries: Vec<String>,
    /// IDs whose memory file exists but does not parse (`doctor` names them).
    /// Not stale entries: reindex would keep their rows, and gc never deletes
    /// them.
    pub unparseable: Vec<String>,
    /// The effective threshold the candidates were scored against.
    pub threshold: f64,
}

/// Disk-maintenance figures from the post-deletion optimize pass.
///
/// GC doubles as a maintenance entry point: after its deletions it runs the
/// index's `optimize`. On LMDB that frees dead processes' reader slots and
/// marks a file with much free space for compaction on the next writable
/// open; there are no old versions to prune, so `bytes_removed` is 0.
#[derive(Debug, Clone, Copy, Default)]
pub struct GcMaintenance {
    /// Bytes freed by pruning old index versions (memories + chunks tables).
    pub bytes_removed: u64,
    /// Old index versions pruned.
    pub old_versions_removed: u64,
    /// Fragments merged away by compaction.
    pub fragments_removed: usize,
}

/// Result of a GC operation.
pub struct GcResult {
    /// IDs actually deleted (or, on a dry run, the planned candidates).
    pub removed: Vec<String>,
    pub count: usize,
    /// Candidates that were NOT deleted at execution time: concurrently
    /// deleted, modified since scoring, or re-scored at/above the threshold
    /// under the lock. Always empty on a dry run.
    pub skipped: Vec<String>,
    /// IDs found in index but missing from data store. Suggests reindex is needed.
    pub stale_entries: Vec<String>,
    /// IDs whose memory file exists but does not parse; see [`GcPlan::unparseable`].
    pub unparseable: Vec<String>,
    /// Index optimize stats from the maintenance pass that runs after the
    /// deletion phase. `None` on a dry run (a preview must not mutate the
    /// store, and optimize commits new versions) and when the optimize pass
    /// failed (non-fatal — the deletions above still succeeded).
    pub maintenance: Option<GcMaintenance>,
}

/// Phase 1: score all memories (lock-free) and collect deletion candidates.
pub async fn plan_gc(
    store: &MemoryStore,
    config: &EngramConfig,
    threshold: Option<f64>,
) -> Result<GcPlan> {
    let threshold = threshold.unwrap_or(config.thresholds.gc);
    let ids = store.list_ids().await?;
    let now = Utc::now();

    // Single batched load (one dir scan) instead of a per-ID `get` (one dir
    // scan each). IDs the batch could not load are stale index entries.
    let loaded = store.get_batch(&ids).await?;
    let loaded_ids: std::collections::HashSet<&str> =
        loaded.iter().map(|(id, _)| id.as_str()).collect();
    let not_loaded: Vec<String> = ids
        .iter()
        .filter(|id| !loaded_ids.contains(id.as_str()))
        .cloned()
        .collect();
    // A row that did not load is stale only when its file is gone; a file
    // that is there but does not parse is a different problem (doctor names
    // it), and calling it a stale index entry sent the user to a reindex that
    // keeps the row.
    let on_disk = if not_loaded.is_empty() {
        std::collections::HashSet::new()
    } else {
        store.batch_exists(&not_loaded).await?
    };
    let (unparseable, stale_entries): (Vec<String>, Vec<String>) = not_loaded
        .into_iter()
        .partition(|id| on_disk.contains(id.as_str()));
    // Nor is a row whose file another checkout of this project has: a reindex
    // here keeps it, so naming it would send the user round in circles.
    let stale_entries: Vec<String> = if stale_entries.is_empty() {
        stale_entries
    } else {
        let held = store.held_elsewhere().await?;
        stale_entries
            .into_iter()
            .filter(|id| !held.covers(id))
            .collect()
    };

    // §2.4 retention: memories whose validity window closed longer ago than
    // `[epistemic] invalidated_retention_days` are purged regardless of
    // score. `0` = keep forever.
    let retention_days = config.epistemic.invalidated_retention_days;
    // An out-of-range retention means "nothing is that old" (no cutoff).
    let retention_cutoff = (retention_days > 0)
        .then(|| super::parsing::days_before(now, retention_days))
        .flatten();

    let handoff_cutoff = handoff_cutoff(config, now);
    let handoff_view = super::handoff::view_of(
        loaded
            .iter()
            .map(|(_, m)| m)
            .filter(|m| m.type_ == MemoryType::Handoff),
    );
    // A file that is on disk but does not parse is still live: a handoff
    // whose successor is in that state is kept (`gc_due`: cannot judge).
    let mut handoff_view = handoff_view;
    handoff_view.live.extend(unparseable.iter().cloned());

    let mut candidates = Vec::new();
    for (_, memory) in &loaded {
        // Handoffs have one rule: a score or a closed validity window says
        // nothing about whether the next session still needs one.
        if memory.type_ == MemoryType::Handoff {
            if handoff_cutoff.is_some_and(|c| super::handoff::gc_due(memory, &handoff_view, c)) {
                candidates.push(GcCandidate {
                    id: memory.id.clone(),
                    updated_at: memory.updated_at,
                    reason: GcReason::HandoffRetention,
                });
            }
            continue;
        }
        // A newer binary's type: its rules are not ours to apply.
        if !memory.type_.is_known() {
            continue;
        }
        if let Some(cutoff) = retention_cutoff {
            if memory.invalidated_at.is_some_and(|t| t < cutoff) {
                candidates.push(GcCandidate {
                    id: memory.id.clone(),
                    updated_at: memory.updated_at,
                    reason: GcReason::InvalidatedRetention,
                });
                continue; // one candidacy per memory; retention wins
            }
        }

        // Invalidated-but-within-retention memories are exempt from LowScore
        // deletion: retention is a floor on history preservation (the whole
        // point of invalidate-not-delete), and an invalidated memory's score
        // is meaningless for "is this still worth keeping as history". With
        // retention 0 (= keep forever) they are never GC'd at all.
        if memory.is_invalidated_at(now) {
            continue;
        }

        let context = ScoringContext::scope_only(None, &[]);
        let breakdown = composite_score(memory, &context, config, now);

        if breakdown.final_score < threshold {
            candidates.push(GcCandidate {
                id: memory.id.clone(),
                updated_at: memory.updated_at,
                reason: GcReason::LowScore,
            });
        }
    }

    Ok(GcPlan {
        candidates,
        stale_entries,
        unparseable,
        threshold,
    })
}

/// Phase 2: delete the planned candidates, re-validating each one under the
/// per-project write lock immediately before deletion.
///
/// A candidate is deleted only if, on a fresh read inside the lock, it is
/// still unmodified since scoring (`updated_at` unchanged) **and** still
/// scores below the plan's threshold. Anything else — including a memory
/// that vanished concurrently — is reported in `skipped`.
pub async fn execute_gc_plan(
    store: &MemoryStore,
    config: &EngramConfig,
    plan: GcPlan,
) -> Result<GcResult> {
    let mut removed = Vec::new();
    let mut skipped = Vec::new();
    let now = Utc::now();

    // Recompute the retention cutoff for execution-time re-validation.
    let retention_days = config.epistemic.invalidated_retention_days;
    // An out-of-range retention means "nothing is that old" (no cutoff).
    let retention_cutoff = (retention_days > 0)
        .then(|| super::parsing::days_before(now, retention_days))
        .flatten();

    // One lock, one batched re-read, one index delete, one chunk delete and
    // one manifest refresh for the whole sweep. `delete_if` per candidate was
    // a lock + id-resolution scan + directory scan + two commits + a full
    // manifest-stats scan EACH — the heaviest per-item primitive in the store.
    //
    // The safety contract is unchanged: every candidate is re-read inside the
    // same lock that deletes it and judged by the identical predicate, so a
    // memory modified since planning is still skipped, never deleted on a
    // stale score.
    let candidate_ids: Vec<String> = plan.candidates.iter().map(|c| c.id.clone()).collect();
    let by_id: std::collections::HashMap<&str, &GcCandidate> =
        plan.candidates.iter().map(|c| (c.id.as_str(), c)).collect();
    let context = ScoringContext::scope_only(None, &[]);
    let handoff_cutoff = handoff_cutoff(config, now);
    let (deleted, not_deleted) = store
        .delete_batch_if_with_successors(&candidate_ids, |memory, view| {
            let Some(candidate) = by_id.get(memory.id.as_str()) else {
                return false;
            };
            // A handoff is judged again by its own rule against its
            // successors as they are now, not by `updated_at`: a recorded
            // load changes `updated_at` and must not cancel the delete, while
            // a successor saved since planning must.
            if candidate.reason == GcReason::HandoffRetention {
                return memory.type_ == MemoryType::Handoff
                    && handoff_cutoff.is_some_and(|c| super::handoff::gc_due(memory, view, c));
            }
            if memory.type_.keeps_own_lifecycle() {
                return false;
            }
            if memory.updated_at != candidate.updated_at {
                return false; // modified since planning — stale decision
            }
            match candidate.reason {
                GcReason::LowScore => {
                    // Mirror planning: a memory invalidated since planning
                    // is protected by retention, not score.
                    !memory.is_invalidated_at(now)
                        && composite_score(memory, &context, config, now).final_score
                            < plan.threshold
                }
                // Still invalidated and still past retention (a §2.4
                // reopening would have bumped updated_at, but re-check
                // anyway — deletion is irreversible).
                GcReason::InvalidatedRetention => retention_cutoff
                    .is_some_and(|cutoff| memory.invalidated_at.is_some_and(|t| t < cutoff)),
                GcReason::HandoffRetention => false,
            }
        })
        .await?;
    removed.extend(deleted);
    skipped.extend(not_deleted);

    if !removed.is_empty() && super::usage::usage_enabled(store).await {
        use super::usage::{MemoryEvent, StoreRef, Surface, UsageKind};
        let events: Vec<MemoryEvent> = removed
            .iter()
            .map(|id| {
                MemoryEvent::new(
                    id,
                    &store.project_id,
                    UsageKind::Deleted,
                    Surface::Maintenance,
                )
            })
            .collect();
        super::usage::write_events(&StoreRef::of(store), &events);
    }

    let count = removed.len();
    Ok(GcResult {
        removed,
        count,
        skipped,
        stale_entries: plan.stale_entries,
        unparseable: plan.unparseable,
        maintenance: None,
    })
}

/// The instant before which a continued or closed handoff is due, `None`
/// when `[handoff] keep_closed_days` is 0 (keep forever).
fn handoff_cutoff(config: &EngramConfig, now: DateTime<Utc>) -> Option<DateTime<Utc>> {
    let days = config.handoff.keep_closed_days;
    (days > 0)
        .then(|| super::parsing::days_before(now, u64::from(days)))
        .flatten()
}

/// Post-deletion maintenance: optimize the index and prune this project's
/// telemetry event log.
///
/// Every step is non-fatal — GC's deletions have already succeeded, and
/// maintenance is space reclamation, not correctness. Failures are logged at
/// warn level and reported as `None`.
async fn run_maintenance(store: &MemoryStore, config: &EngramConfig) -> Option<GcMaintenance> {
    // Telemetry event log for this project: prune old rows (when a retention
    // window is configured; the default is 90 days), then optimize (a no-op
    // on LMDB). Both are cheap no-ops when the `stats_events` table doesn't
    // exist.
    if let Some(days) = config.stats.retention_days {
        if let Err(e) =
            crate::telemetry::persistence::prune_older_than(&store.project_id, days).await
        {
            tracing::warn!("gc: telemetry prune failed (non-fatal): {e}");
        }
    }
    if let Err(e) = crate::telemetry::persistence::optimize_table(&store.project_id).await {
        tracing::warn!("gc: telemetry optimize failed (non-fatal): {e}");
    }
    // Hook stats: drain the in-process hooks' JSONL, prune, compact.
    super::maintenance::maintain_hook_events(store).await;
    // Usage events: drain this store's (and its shared stores') JSONL, fold
    // and prune past retention, compact.
    super::usage::maintain_memory_events(store).await;

    // Memories + chunks tables: compaction plus version pruning is where
    // monotonic disk growth from create/update/delete is actually reclaimed.
    match store.optimize().await {
        Ok(stats) => {
            if stats.bytes_removed > 0 || stats.fragments_removed > 0 {
                tracing::info!(
                    "gc: index optimize reclaimed {} bytes ({} old versions, {} fragments compacted)",
                    stats.bytes_removed,
                    stats.old_versions_removed,
                    stats.fragments_removed
                );
            }
            Some(GcMaintenance {
                bytes_removed: stats.bytes_removed,
                old_versions_removed: stats.old_versions_removed,
                fragments_removed: stats.fragments_removed,
            })
        }
        Err(e) => {
            tracing::warn!("gc: index optimize failed (non-fatal): {e}");
            None
        }
    }
}

/// Run garbage collection on memories below threshold.
///
/// Identifies memories with effective relevance below the threshold
/// and optionally deletes them (with per-candidate re-validation under
/// the write lock — see [`execute_gc_plan`]). Reports stale index entries
/// (IDs in the index with no backing data) so callers can trigger a reindex.
///
/// On a real run (not `dry_run`) GC also performs store maintenance after
/// the deletion phase: the index's `optimize` (see [`GcMaintenance`]), and
/// retention pruning for the
/// project's telemetry event log. Maintenance is best-effort and never fails
/// the GC; see [`GcResult::maintenance`]. A dry run mutates nothing — no
/// deletions and no maintenance.
pub async fn gc_memories(
    store: &MemoryStore,
    config: &EngramConfig,
    dry_run: bool,
    threshold: Option<f64>,
) -> Result<GcResult> {
    let plan = plan_gc(store, config, threshold).await?;

    if dry_run {
        let removed: Vec<String> = plan.candidates.iter().map(|c| c.id.clone()).collect();
        let count = removed.len();
        return Ok(GcResult {
            removed,
            count,
            skipped: Vec::new(),
            stale_entries: plan.stale_entries,
            unparseable: plan.unparseable,
            maintenance: None,
        });
    }

    let mut result = execute_gc_plan(store, config, plan).await?;
    result.maintenance = run_maintenance(store, config).await;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{InMemoryRegistry, MemoryStore};
    use crate::types::{Memory, MemoryType, Provenance};
    use tempfile::TempDir;

    async fn init_store(dir: &std::path::Path) -> MemoryStore {
        MemoryStore::init(dir, &InMemoryRegistry::new())
            .await
            .unwrap()
    }

    fn low_criticality_memory(summary: &str) -> Memory {
        let mut m = Memory::new(
            MemoryType::Debug,
            summary,
            "scratch content",
            Provenance::human(),
        );
        // Force below any reasonable threshold so it always becomes a GC candidate.
        m.criticality = 0.01;
        m.confidence = 0.05;
        m
    }

    fn high_criticality_memory(summary: &str) -> Memory {
        let mut m = Memory::new(
            MemoryType::Decision,
            summary,
            "keeper content",
            Provenance::human(),
        );
        m.criticality = 1.0;
        m.confidence = 1.0;
        m
    }

    #[tokio::test]
    async fn gc_empty_store_returns_zero() {
        let tmp = TempDir::new().unwrap();
        let store = init_store(tmp.path()).await;
        let cfg = EngramConfig::default();

        let result = gc_memories(&store, &cfg, false, None).await.unwrap();
        assert_eq!(result.count, 0);
        assert!(result.removed.is_empty());
        assert!(result.skipped.is_empty());
        assert!(result.stale_entries.is_empty());
    }

    #[tokio::test]
    async fn gc_dry_run_does_not_delete() {
        let tmp = TempDir::new().unwrap();
        let store = init_store(tmp.path()).await;
        let cfg = EngramConfig::default();

        let mem = low_criticality_memory("garbage");
        let id = mem.id.clone();
        store.create(&mem).await.unwrap();

        // Threshold above the memory's score → identified as a candidate.
        let result = gc_memories(&store, &cfg, true, Some(0.99)).await.unwrap();
        assert_eq!(result.count, 1);
        assert_eq!(result.removed, vec![id.clone()]);
        assert!(result.skipped.is_empty());

        // CRITICAL: dry_run=true must NOT actually delete. Verify the memory
        // is still readable. (Without this guard, "preview" would silently
        // destroy data.)
        let still_there = store.get(&id).await.unwrap();
        assert_eq!(still_there.id, id);

        // A dry run is a pure preview: no maintenance pass either (optimize
        // commits new index versions, i.e. it mutates the store).
        assert!(
            result.maintenance.is_none(),
            "dry run must not run the optimize/maintenance pass"
        );
    }

    #[tokio::test]
    async fn gc_confirm_deletes_below_threshold() {
        let tmp = TempDir::new().unwrap();
        let store = init_store(tmp.path()).await;
        let cfg = EngramConfig::default();

        let mem = low_criticality_memory("delete me");
        let id = mem.id.clone();
        store.create(&mem).await.unwrap();

        let result = gc_memories(&store, &cfg, false, Some(0.99)).await.unwrap();
        assert_eq!(result.count, 1);
        assert!(result.removed.contains(&id));
        assert!(result.skipped.is_empty());

        // dry_run=false really removed it.
        assert!(store.get(&id).await.is_err());

        // A real run finishes with the maintenance pass (compaction +
        // version pruning); it must succeed even on a tiny fresh store.
        assert!(
            result.maintenance.is_some(),
            "real gc run must complete the optimize/maintenance pass"
        );
    }

    /// The maintenance pass must be safe on an effectively-empty store (no
    /// candidates, no telemetry table) and after a burst of writes — the
    /// optimize call path itself is what's exercised here; actual space
    /// reclamation happens on a later open, so only the
    /// non-fatal Ok contract is asserted.
    #[tokio::test]
    async fn gc_maintenance_runs_on_empty_and_busy_stores() {
        let tmp = TempDir::new().unwrap();
        let store = init_store(tmp.path()).await;
        let cfg = EngramConfig::default();

        // Empty store: deletion phase is a no-op; maintenance still runs.
        let result = gc_memories(&store, &cfg, false, None).await.unwrap();
        assert_eq!(result.count, 0);
        assert!(
            result.maintenance.is_some(),
            "maintenance must succeed on an empty store"
        );

        // A burst of writes (creates, updates, deletes), then gc again.
        for i in 0..5 {
            let mem = low_criticality_memory(&format!("burst {i}"));
            let id = mem.id.clone();
            store.create(&mem).await.unwrap();
            store
                .update_with(&id, |m| {
                    m.content.push_str(" updated");
                    Ok(())
                })
                .await
                .unwrap();
        }
        let result = gc_memories(&store, &cfg, false, Some(0.99)).await.unwrap();
        assert_eq!(result.count, 5, "all burst memories collected");
        // Space comes back on a later open, so assert only the non-fatal
        // Ok contract (stats were returned at all).
        result
            .maintenance
            .expect("maintenance must succeed after a write burst");
    }

    /// gc's maintenance pass also enforces `[stats].retention_days` on the
    /// project's telemetry event log — events beyond the (default 90-day)
    /// window are deleted, recent ones survive.
    #[tokio::test]
    async fn gc_maintenance_prunes_old_telemetry_events() {
        use crate::telemetry::{persistence, EventRow, EventType};

        let tmp = TempDir::new().unwrap();
        let store = init_store(tmp.path()).await;
        let cfg = EngramConfig::default();
        assert_eq!(
            cfg.stats.retention_days,
            Some(90),
            "test assumes the finite default retention"
        );

        let now = chrono::Utc::now();
        let mk = |ts: DateTime<Utc>, sid: &str| EventRow {
            ts,
            event_type: EventType::ToolCall,
            tool: Some("query".to_string()),
            stage: None,
            duration_ms: Some(1.0),
            success: Some(true),
            hit: None,
            retrieval_quality: None,
            session_id: Some(sid.to_string()),
            memory_ids: None,
        };
        persistence::append_events(
            &store.project_id,
            &[
                mk(now - chrono::Duration::days(120), "ancient"),
                mk(now, "fresh"),
            ],
            None,
        )
        .await;

        let result = gc_memories(&store, &cfg, false, None).await.unwrap();
        assert!(result.maintenance.is_some());

        let rows = persistence::load_recent(&store.project_id, 100)
            .await
            .unwrap();
        assert_eq!(
            rows.len(),
            1,
            "gc must prune telemetry events beyond retention"
        );
        assert_eq!(rows[0].session_id.as_deref(), Some("fresh"));
    }

    #[tokio::test]
    async fn gc_threshold_keeps_high_score_memories() {
        let tmp = TempDir::new().unwrap();
        let store = init_store(tmp.path()).await;
        let cfg = EngramConfig::default();

        let keeper = high_criticality_memory("keeper");
        let keeper_id = keeper.id.clone();
        store.create(&keeper).await.unwrap();

        // Threshold below the keeper's score → nothing should be a candidate.
        let result = gc_memories(&store, &cfg, false, Some(0.0)).await.unwrap();
        assert_eq!(result.count, 0);
        assert!(result.removed.is_empty());

        // Memory still present.
        assert!(store.get(&keeper_id).await.is_ok());
    }

    #[tokio::test]
    async fn gc_uses_config_threshold_when_explicit_is_none() {
        let tmp = TempDir::new().unwrap();
        let store = init_store(tmp.path()).await;
        let mut cfg = EngramConfig::default();
        // Force config threshold above the memory's score so it must be flagged.
        cfg.thresholds.gc = 0.99;

        let mem = low_criticality_memory("config-driven gc");
        store.create(&mem).await.unwrap();

        let result = gc_memories(&store, &cfg, true, None).await.unwrap();
        assert_eq!(result.count, 1, "config threshold should have caught it");
    }

    /// Stale-entry detection: an ID in the index whose backing data file is
    /// missing must be reported in `stale_entries` (callers run `reindex`)
    /// and must NOT be treated as a deletion candidate. We simulate the
    /// corruption by deleting the .md file behind the index entry.
    #[tokio::test]
    async fn gc_stale_entry_reported_and_not_counted() {
        let tmp = TempDir::new().unwrap();
        let store = init_store(tmp.path()).await;
        let cfg = EngramConfig::default();

        let mem = low_criticality_memory("about to go stale");
        let id = mem.id.clone();
        store.create(&mem).await.unwrap();

        // Nuke the .md file but leave the index entry — the planning batch
        // load will now miss it, and gc routes it to stale_entries.
        let memories_dir = tmp.path().join(".engramdb").join("memories");
        for entry in std::fs::read_dir(&memories_dir).unwrap() {
            let path = entry.unwrap().path();
            if path
                .file_name()
                .and_then(|s| s.to_str())
                .map(|n| n.contains(&id))
                .unwrap_or(false)
            {
                std::fs::remove_file(&path).unwrap();
            }
        }

        let result = gc_memories(&store, &cfg, true, Some(0.99)).await.unwrap();
        assert!(
            result.stale_entries.contains(&id),
            "stale id must be reported"
        );
        assert!(
            !result.removed.contains(&id),
            "stale entries must not be counted as gc candidates"
        );
    }

    /// A file that is present but does not parse is not a stale index entry
    /// (reindex keeps its row): it is reported on its own, and never deleted.
    #[tokio::test]
    async fn gc_separates_unparseable_files_from_stale_entries() {
        let tmp = TempDir::new().unwrap();
        let store = init_store(tmp.path()).await;
        let cfg = EngramConfig::default();

        let mut broken = low_criticality_memory("will not parse");
        broken.supersedes = vec!["old-1".into()];
        store.create(&broken).await.unwrap();
        let path = tmp
            .path()
            .join(".engramdb/memories")
            .join(format!("{}.md", broken.id));
        let clean = std::fs::read_to_string(&path).unwrap();
        let conflicted = clean.replace(
            "supersedes:\n- old-1\n",
            "<<<<<<< HEAD\nsupersedes:\n- old-1\n=======\nsupersedes: []\n>>>>>>> topic\n",
        );
        assert_ne!(clean, conflicted);
        std::fs::write(&path, conflicted).unwrap();

        let gone = low_criticality_memory("file deleted");
        store.create(&gone).await.unwrap();
        std::fs::remove_file(
            tmp.path()
                .join(".engramdb/memories")
                .join(format!("{}.md", gone.id)),
        )
        .unwrap();

        for dry_run in [true, false] {
            let result = gc_memories(&store, &cfg, dry_run, Some(0.99))
                .await
                .unwrap();
            assert_eq!(result.unparseable, vec![broken.id.clone()]);
            assert_eq!(result.stale_entries, vec![gone.id.clone()]);
            assert!(!result.removed.contains(&broken.id));
        }
        assert!(path.exists(), "gc never deletes an unparseable file");
    }

    /// TOCTOU guard: a candidate whose criticality is raised between the
    /// scoring (planning) phase and the deletion (execution) phase must
    /// survive — the stale score from the snapshot must not destroy the
    /// now-important memory.
    #[tokio::test]
    async fn gc_candidate_updated_between_plan_and_execute_survives() {
        let tmp = TempDir::new().unwrap();
        let store = init_store(tmp.path()).await;
        let cfg = EngramConfig::default();

        let mem = low_criticality_memory("about to become important");
        let id = mem.id.clone();
        store.create(&mem).await.unwrap();

        let plan = plan_gc(&store, &cfg, Some(0.99)).await.unwrap();
        assert!(
            plan.candidates.iter().any(|c| c.id == id),
            "memory must be a candidate at scoring time"
        );

        // Concurrent update: criticality raised after scoring.
        store
            .update_with(&id, |m| {
                m.criticality = 1.0;
                m.confidence = 1.0;
                Ok(())
            })
            .await
            .unwrap();

        let result = execute_gc_plan(&store, &cfg, plan).await.unwrap();
        assert!(
            result.skipped.contains(&id),
            "updated candidate must be skipped, not deleted on the stale score"
        );
        assert!(!result.removed.contains(&id));
        assert_eq!(result.count, 0);

        // The memory survived.
        assert!(store.get(&id).await.is_ok());
    }

    /// Concurrent-delete tolerance: a candidate deleted by someone else
    /// between planning and execution is skipped — the sweep neither fails
    /// nor aborts, and the remaining candidates are still processed.
    #[tokio::test]
    async fn gc_concurrently_deleted_candidate_is_skipped_not_fatal() {
        let tmp = TempDir::new().unwrap();
        let store = init_store(tmp.path()).await;
        let cfg = EngramConfig::default();

        let gone = low_criticality_memory("deleted concurrently");
        let gone_id = gone.id.clone();
        store.create(&gone).await.unwrap();

        let stays_eligible = low_criticality_memory("still garbage");
        let eligible_id = stays_eligible.id.clone();
        store.create(&stays_eligible).await.unwrap();

        let plan = plan_gc(&store, &cfg, Some(0.99)).await.unwrap();
        assert_eq!(plan.candidates.len(), 2);

        // Concurrent delete after scoring.
        store.delete(&gone_id).await.unwrap();

        let result = execute_gc_plan(&store, &cfg, plan).await.unwrap();
        assert!(
            result.skipped.contains(&gone_id),
            "concurrently deleted candidate must be skipped"
        );
        assert!(
            result.removed.contains(&eligible_id),
            "remaining candidates must still be processed after a skip"
        );
        assert_eq!(result.count, 1);
    }
}

#[cfg(test)]
mod invalidated_retention_tests {
    use super::*;
    use crate::storage::InMemoryRegistry;
    use crate::types::{Memory, MemoryType, Provenance};
    use chrono::Duration;
    use tempfile::TempDir;

    async fn setup() -> (TempDir, MemoryStore) {
        let tmp = TempDir::new().unwrap();
        let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        (tmp, store)
    }

    fn memory(id: &str, criticality: f64) -> Memory {
        let mut m = Memory::new(MemoryType::Hazard, id, "content", Provenance::human());
        m.id = id.to_string();
        m.criticality = criticality;
        m
    }

    #[tokio::test]
    async fn gc_purges_invalidated_past_retention_only() {
        let (_t, store) = setup().await;
        let config = EngramConfig::default(); // retention 180d

        // High-criticality (never a low-score candidate), invalidated 200
        // days ago → retention candidate.
        let mut old = memory("gc-old-invalid", 0.9);
        old.invalidated_at = Some(Utc::now() - Duration::days(200));
        store.create(&old).await.unwrap();

        // Invalidated recently → kept.
        let mut fresh = memory("gc-fresh-invalid", 0.9);
        fresh.invalidated_at = Some(Utc::now() - Duration::days(5));
        store.create(&fresh).await.unwrap();

        // Live memory → kept.
        store.create(&memory("gc-live", 0.9)).await.unwrap();

        let result = gc_memories(&store, &config, false, None).await.unwrap();
        assert_eq!(result.removed, vec!["gc-old-invalid".to_string()]);
        assert!(store.get("gc-fresh-invalid").await.is_ok());
        assert!(store.get("gc-live").await.is_ok());
        assert!(store.get("gc-old-invalid").await.is_err());
    }

    /// Retention is a floor on history preservation: a *low-scoring*
    /// invalidated memory inside its retention window must not be reaped via
    /// the LowScore rule (which ignores `invalidated_at` entirely).
    #[tokio::test]
    async fn gc_low_score_exempts_invalidated_within_retention() {
        let (_t, store) = setup().await;
        let config = EngramConfig::default(); // retention 180d

        // Debug type (fast 30d decay, no floor) + low criticality + old:
        // scores under the gc threshold. Hazard would never qualify — its
        // decay floor keeps it above.
        let low_score = |id: &str| {
            let mut m = Memory::new(MemoryType::Debug, id, "content", Provenance::human());
            m.id = id.to_string();
            m.criticality = 0.05;
            m.created_at = Utc::now() - Duration::days(400);
            m.updated_at = m.created_at;
            m
        };
        let mut doomed = low_score("gc-low-invalid");
        // Invalidated yesterday: inside the 180d retention window.
        doomed.invalidated_at = Some(Utc::now() - Duration::days(1));
        store.create(&doomed).await.unwrap();

        // Same profile but live: the LowScore rule still applies to it.
        store.create(&low_score("gc-low-live")).await.unwrap();

        let result = gc_memories(&store, &config, false, None).await.unwrap();
        assert!(
            store.get("gc-low-invalid").await.is_ok(),
            "invalidated-within-retention memory must survive LowScore gc"
        );
        assert!(
            result.removed.contains(&"gc-low-live".to_string()),
            "the live low-score control should still be reaped: {:?}",
            result.removed
        );
    }

    /// A retention too large for `chrono` used to panic in
    /// `Duration::days` (a release build aborts); it now means "nothing is
    /// that old".
    #[tokio::test]
    async fn gc_survives_an_enormous_retention_days() {
        let (_t, store) = setup().await;
        let mut old = memory("gc-enormous", 0.9);
        old.invalidated_at = Some(Utc::now() - Duration::days(10_000));
        store.create(&old).await.unwrap();

        let mut config = EngramConfig::default();
        config.epistemic.invalidated_retention_days = u64::MAX;
        for dry_run in [true, false] {
            let result = gc_memories(&store, &config, dry_run, None).await.unwrap();
            assert!(result.removed.is_empty(), "{:?}", result.removed);
        }
        assert!(store.get("gc-enormous").await.is_ok());
    }

    #[tokio::test]
    async fn gc_retention_zero_keeps_forever_and_dry_run_previews() {
        let (_t, store) = setup().await;

        let mut old = memory("gc-keeper", 0.9);
        old.invalidated_at = Some(Utc::now() - Duration::days(10_000));
        store.create(&old).await.unwrap();

        // retention 0 ⇒ keep forever.
        let mut config = EngramConfig::default();
        config.epistemic.invalidated_retention_days = 0;
        let result = gc_memories(&store, &config, false, None).await.unwrap();
        assert!(result.removed.is_empty());
        assert!(store.get("gc-keeper").await.is_ok());

        // Default retention + dry run ⇒ planned but not deleted.
        let config = EngramConfig::default();
        let result = gc_memories(&store, &config, true, None).await.unwrap();
        assert_eq!(result.removed, vec!["gc-keeper".to_string()]);
        assert!(
            store.get("gc-keeper").await.is_ok(),
            "dry run must not delete"
        );
    }

    #[tokio::test]
    async fn gc_reopened_window_survives_execution_revalidation() {
        let (_t, store) = setup().await;
        let config = EngramConfig::default();

        let mut old = memory("gc-reopened", 0.9);
        old.invalidated_at = Some(Utc::now() - Duration::days(200));
        store.create(&old).await.unwrap();

        // Plan sees it as a retention candidate…
        let plan = plan_gc(&store, &config, None).await.unwrap();
        assert!(plan
            .candidates
            .iter()
            .any(|c| c.id == "gc-reopened" && c.reason == GcReason::InvalidatedRetention));

        // …but a §2.4 reopening lands before execution.
        store
            .update_with("gc-reopened", |m| {
                m.invalidated_at = None;
                m.superseded_by = None;
                Ok(())
            })
            .await
            .unwrap();

        let result = execute_gc_plan(&store, &config, plan).await.unwrap();
        assert!(result.removed.is_empty());
        assert_eq!(result.skipped, vec!["gc-reopened".to_string()]);
        assert!(store.get("gc-reopened").await.is_ok());
    }
}

#[cfg(test)]
mod handoff_retention_tests {
    use super::*;
    use crate::storage::InMemoryRegistry;
    use crate::types::{HandoffMeta, Memory, MemoryType, Provenance};
    use chrono::Duration;
    use tempfile::TempDir;

    async fn setup() -> (TempDir, MemoryStore) {
        let tmp = TempDir::new().unwrap();
        let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        (tmp, store)
    }

    /// A handoff saved `age` ago; low criticality and an old validity window
    /// would make any other memory a gc candidate.
    fn handoff(id: &str, age: Duration, predecessors: &[&str]) -> Memory {
        let mut m = Memory::new(MemoryType::Handoff, id, "content", Provenance::human());
        m.id = id.to_string();
        m.criticality = 0.0;
        m.confidence = 0.0;
        m.created_at = Utc::now() - age;
        m.updated_at = m.created_at;
        m.invalidated_at = Some(Utc::now() - Duration::days(400));
        m.handoff = Some(HandoffMeta::new(id, HandoffMeta::ORIGIN_AGENT));
        m.predecessors = predecessors.iter().map(|s| s.to_string()).collect();
        m
    }

    async fn save(store: &MemoryStore, m: &Memory) {
        let id = m.id.clone();
        store
            .create_with_updates(m, &m.predecessors.clone(), |p| {
                p.successors.push(id.clone());
                Ok(())
            })
            .await
            .unwrap();
    }

    fn reasons(plan: &GcPlan) -> Vec<(String, GcReason)> {
        let mut v: Vec<_> = plan
            .candidates
            .iter()
            .map(|c| (c.id.clone(), c.reason))
            .collect();
        v.sort_by(|a, b| a.0.cmp(&b.0));
        v
    }

    #[tokio::test]
    async fn only_the_handoff_rule_deletes_a_handoff() {
        let (_t, store) = setup().await;
        let config = EngramConfig::default();
        let old = Duration::days(200);
        // a ← b ← c: a and b continued long ago, c open.
        save(&store, &handoff("a", old, &[])).await;
        save(&store, &handoff("b", old, &["a"])).await;
        save(&store, &handoff("c", old, &["b"])).await;
        // d closed long ago; e open and old: kept (it is still the next step).
        let mut d = handoff("d", old, &[]);
        d.closed_at = Some(Utc::now() - old);
        save(&store, &d).await;
        save(&store, &handoff("e", old, &[])).await;

        let plan = plan_gc(&store, &config, Some(0.99)).await.unwrap();
        // b's successor c is open, so b is kept; a's successor b is not open.
        assert_eq!(
            reasons(&plan),
            vec![
                ("a".to_string(), GcReason::HandoffRetention),
                ("d".to_string(), GcReason::HandoffRetention),
            ]
        );

        // A load recorded since planning (a change to `updated_at`) does not
        // cancel the delete…
        store
            .update_with("a", |m| {
                m.loaded_by_sessions.push("sess-1".into());
                Ok(())
            })
            .await
            .unwrap();
        // …but reopening d (a successor-like change to its own rule) does.
        store
            .update_with("d", |m| {
                m.closed_at = None;
                Ok(())
            })
            .await
            .unwrap();
        let result = execute_gc_plan(&store, &config, plan).await.unwrap();
        assert_eq!(result.removed, vec!["a".to_string()]);
        assert_eq!(result.skipped, vec!["d".to_string()]);
        // a's delete took nothing else with it; b reads as continued by c.
        assert!(store.get("b").await.is_ok());
        assert!(store.get("c").await.is_ok());
    }

    #[tokio::test]
    async fn a_successor_saved_since_planning_keeps_the_handoff() {
        let (_t, store) = setup().await;
        let config = EngramConfig::default();
        let old = Duration::days(200);
        save(&store, &handoff("a", old, &[])).await;
        let mut b = handoff("b", old, &["a"]);
        b.closed_at = Some(Utc::now() - old);
        save(&store, &b).await;

        let plan = plan_gc(&store, &config, None).await.unwrap();
        assert!(plan.candidates.iter().any(|c| c.id == "a"));

        // A new open successor of a arrives before execution.
        save(&store, &handoff("c", Duration::zero(), &["a"])).await;
        let result = execute_gc_plan(&store, &config, plan).await.unwrap();
        assert!(!result.removed.contains(&"a".to_string()));
        assert!(store.get("a").await.is_ok());
    }

    #[tokio::test]
    async fn keep_closed_days_zero_keeps_every_handoff() {
        let (_t, store) = setup().await;
        let mut config = EngramConfig::default();
        config.handoff.keep_closed_days = 0;
        let mut d = handoff("d", Duration::days(400), &[]);
        d.closed_at = Some(Utc::now() - Duration::days(400));
        save(&store, &d).await;
        let plan = plan_gc(&store, &config, Some(0.99)).await.unwrap();
        assert!(plan.candidates.is_empty());
    }
}
