//! LanceDB-backed event log for runtime telemetry.
//!
//! Each project has a `stats_events` table stored alongside the project's
//! existing LanceDB tables (memories, chunks). Rows are appended on every
//! tool call, stage timing, and query outcome — the in-memory
//! [`StatsCollector`] writes to LanceDB asynchronously through an mpsc
//! channel so the hot path stays I/O-free.
//!
//! The table's code (schema, batches, queries) is in
//! `crate::backend::lance::telemetry::stats_events`; this module holds the
//! flush task, hydration and the functions callers use.
//!
//! ## Why LanceDB and not a JSON snapshot
//!
//! - LanceDB is already a project dependency and its per-project directory
//!   layout (`<global_data_dir>/projects/{id}/lancedb/`) is the natural
//!   home for any per-project columnar data.
//! - Append-batched Arrow writes match the workload (small rows,
//!   high-frequency). No JSON re-serialization on every flush.
//! - Queryable: future debug commands can `SELECT … FROM stats_events
//!   WHERE …` directly.
//!
//! ## On-disk schema
//!
//! Single table `stats_events` per project, columns:
//!
//! | column            | type                          | notes                                    |
//! |-------------------|-------------------------------|------------------------------------------|
//! | `ts`              | Timestamp(Microsecond, UTC)   | indexed (BTree)                          |
//! | `event_type`      | Utf8                          | `tool_call` / `stage` / `query_outcome`  |
//! | `tool`            | Utf8                          | tool name (`tool_call` only)             |
//! | `stage`           | Utf8                          | stage name (`stage` only)                |
//! | `duration_ms`     | Float64                       | nullable; absent for `query_outcome`     |
//! | `success`         | Boolean                       | nullable; `tool_call` only               |
//! | `hit`             | Boolean                       | nullable; `query_outcome` only           |
//! | `retrieval_quality` | Utf8                        | nullable; `query_outcome` only           |
//! | `session_id`      | Utf8                          | per-process UUID or `Mcp-Session-Id`     |
//!
//! ## Hydration
//!
//! On server startup we walk every project's LanceDB dir under
//! `<global_data_dir>/projects/*/lancedb`, open the `stats_events` table
//! if it exists, and read up to `STARTUP_REPLAY_CAP` (default 50,000)
//! most-recent rows. Each row is replayed into the in-memory
//! [`StatsCollector`], rebuilding both lifetime counters and the
//! percentile ring buffers.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use tokio::sync::mpsc;

#[cfg(not(feature = "store-lmdb"))]
use crate::backend::lance::telemetry::stats_events;
#[cfg(feature = "store-lmdb")]
use crate::backend::lmdb::telemetry_api::stats_events;
use crate::paths::{global_data_dir, global_lancedb_dir, lancedb_dir, GLOBAL_PROJECT_ID};
use crate::telemetry::collector::{EventRow, StatsCollector};

/// Cap on rows replayed at startup, per project. Keeps hydration fast for
/// projects with very long event histories. Older rows are still in the
/// table — pruning honors `retention_days`.
pub(crate) const STARTUP_REPLAY_CAP: usize = 50_000;

/// Cap on events drained per flush cycle. Bounds memory under burst load;
/// the channel is unbounded so excess events stay queued for the next tick.
const FLUSH_BATCH_MAX: usize = 1_024;

/// Resolve the LanceDB connection root for a project ID.
///
/// A group store's tables live in its own `groups/<id>/lancedb/`, like its
/// memories: usage events for a group memory land in the group's log (the
/// owner's), and resolving a group id to `projects/<id>/` would point at a
/// directory that never exists, so every write would be refused.
pub(crate) fn lancedb_root(project_id: &str) -> Result<PathBuf> {
    if project_id == GLOBAL_PROJECT_ID {
        global_lancedb_dir().context("resolving global lancedb dir")
    } else if crate::paths::is_group_id(project_id) {
        crate::paths::group_lancedb_dir(project_id).context("resolving group lancedb dir")
    } else {
        lancedb_dir(project_id).context("resolving project lancedb dir")
    }
}

/// Synthetic project IDs that should never hit disk. Mirrors the
/// `SYSTEM_PROJECT_ID` constant in `mcp::server`.
const IN_MEMORY_ONLY_IDS: &[&str] = &["__system__"];

pub(crate) fn is_in_memory_only(project_id: &str) -> bool {
    IN_MEMORY_ONLY_IDS.contains(&project_id)
}

/// Append a batch of events to the project's `stats_events` table. Errors
/// are logged at warn level and never propagated — telemetry writes must
/// never break a tool call. The optional collector ref is bumped on
/// failure so operators can see persistence failures in the snapshot.
pub async fn append_events(
    project_id: &str,
    events: &[EventRow],
    collector: Option<&Arc<StatsCollector>>,
) {
    if events.is_empty() || is_in_memory_only(project_id) {
        return;
    }
    if let Err(e) = stats_events::append(project_id, events).await {
        tracing::warn!(
            "stats: failed to append {} events for project {}: {}",
            events.len(),
            project_id,
            e
        );
        if let Some(c) = collector {
            c.record_persistence_failure();
        }
    }
}

/// Read up to `cap` most-recent rows for the given project, oldest first,
/// for replay. `Ok(empty)` when the project has no data yet, including a
/// project whose store was never initialized.
pub async fn load_recent(project_id: &str, cap: usize) -> Result<Vec<EventRow>> {
    if is_in_memory_only(project_id) {
        return Ok(Vec::new());
    }
    stats_events::load_recent(project_id, cap).await
}

/// Delete events older than `retention_days`. Callers skip this entirely
/// when `[stats].retention_days` is `None` (explicit unlimited retention —
/// the config default is `Some(90)`); validation rejects 0, so the cutoff
/// is always strictly in the past. Invoked periodically by the flush task
/// and opportunistically by `gc`.
pub async fn prune_older_than(project_id: &str, retention_days: u64) -> Result<()> {
    if is_in_memory_only(project_id) {
        return Ok(());
    }
    stats_events::prune_older_than(project_id, retention_days).await
}

/// Compact the project's event table. Idempotent and safe to call
/// concurrently with appends. Callers (the flush task, `gc`) treat failures
/// as non-fatal: compaction is an optimization, not a correctness
/// requirement.
pub async fn optimize_table(project_id: &str) -> Result<()> {
    if is_in_memory_only(project_id) {
        return Ok(());
    }
    stats_events::optimize_table(project_id).await
}

/// Walk every project under `<global_data_dir>/projects/*/` plus the global
/// store, replaying recent events into the collector.
pub async fn hydrate_collector(collector: &Arc<StatsCollector>) -> Result<()> {
    let projects_root = global_data_dir()
        .context("resolving global data dir")?
        .join("projects");

    let mut project_ids: Vec<String> = Vec::new();
    if tokio::fs::try_exists(&projects_root).await.unwrap_or(false) {
        let mut rd = tokio::fs::read_dir(&projects_root)
            .await
            .with_context(|| format!("reading {}", projects_root.display()))?;
        while let Some(entry) = rd.next_entry().await.transpose() {
            let entry = match entry {
                Ok(e) => e,
                Err(e) => {
                    tracing::warn!("stats hydrate: dir entry error: {e}");
                    continue;
                }
            };
            // Skip stray non-directory entries and dirs that don't look
            // like initialized project stores (no index folder: `lancedb/`,
            // or `db/` beside it on the LMDB backend).
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            if !crate::backend::index_dir(&path.join("lancedb")).is_dir() {
                continue;
            }
            project_ids.push(entry.file_name().to_string_lossy().to_string());
        }
    }
    project_ids.push(GLOBAL_PROJECT_ID.to_string());

    for pid in project_ids {
        match load_recent(&pid, STARTUP_REPLAY_CAP).await {
            Ok(events) if !events.is_empty() => {
                collector.replay_events(&pid, &events);
            }
            Ok(_) => {}
            Err(e) => {
                tracing::warn!("stats hydrate: load_recent for {pid} failed: {e}");
            }
        }
    }
    Ok(())
}

/// Spawn a background task that drains the collector's event channel and
/// flushes batches into the per-project `stats_events` tables. The task
/// exits cleanly when the collector is dropped (the receiver returns
/// `None`).
///
/// Concurrency model:
/// - The recv loop never `await`s a LanceDB write directly. When a
///   per-project buffer hits `FLUSH_BATCH_MAX`, the loop spawns a sub-task
///   to do the append and goes back to draining the channel. This keeps
///   the unbounded mpsc from accumulating events while a single slow
///   write is in flight.
/// - The interval-tick branch also spawns sub-tasks for each per-project
///   batch, in parallel.
/// - On channel close (collector dropped), the loop awaits all in-flight
///   sub-tasks before exiting so events written just before shutdown
///   land on disk.
pub fn spawn_flush_task(
    rx: mpsc::UnboundedReceiver<(String /*project_id*/, EventRow)>,
    flush_interval_secs: u64,
    retention_days: Option<u64>,
    collector: std::sync::Weak<StatsCollector>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut rx = rx;
        let mut tick = tokio::time::interval(Duration::from_secs(flush_interval_secs.max(1)));
        // Skip the first immediate tick so we don't flush an empty buffer
        // right after startup.
        tick.tick().await;

        let mut buf: std::collections::HashMap<String, Vec<EventRow>> =
            std::collections::HashMap::new();
        let mut prune_counter: u64 = 0;
        let mut in_flight: Vec<tokio::task::JoinHandle<()>> = Vec::new();

        loop {
            tokio::select! {
                msg = rx.recv() => {
                    match msg {
                        Some((pid, ev)) => {
                            let entry = buf.entry(pid.clone()).or_default();
                            entry.push(ev);
                            if entry.len() >= FLUSH_BATCH_MAX {
                                // Flush exactly the project that just tripped
                                // the cap — not whichever happens to come
                                // first in the iteration order.
                                let events = std::mem::take(entry);
                                buf.remove(&pid);
                                in_flight.push(spawn_append(&pid, events, collector.clone()));
                            }
                        }
                        None => {
                            // Channel closed — final drain.
                            for (pid, events) in buf.drain() {
                                in_flight.push(spawn_append(&pid, events, collector.clone()));
                            }
                            // Wait for every in-flight write so events from
                            // this session actually land on disk.
                            for h in in_flight.drain(..) {
                                let _ = h.await;
                            }
                            return;
                        }
                    }
                }
                _ = tick.tick() => {
                    let drained: Vec<(String, Vec<EventRow>)> = buf.drain().collect();
                    let prune_pids: Vec<String> = drained.iter().map(|(p, _)| p.clone()).collect();
                    for (pid, events) in drained {
                        in_flight.push(spawn_append(&pid, events, collector.clone()));
                    }
                    // Run pruning + optimize every ~10 ticks so we don't
                    // hammer LanceDB with maintenance work.
                    prune_counter += 1;
                    if prune_counter.is_multiple_of(10) {
                        if let Some(days) = retention_days {
                            for pid in &prune_pids {
                                if let Err(e) = prune_older_than(pid, days).await {
                                    tracing::warn!("stats prune for {pid}: {e}");
                                }
                            }
                        }
                        // Compact tiny Lance fragments to keep `open_table`
                        // fast over the long haul.
                        for pid in &prune_pids {
                            if let Err(e) = optimize_table(pid).await {
                                tracing::debug!("stats optimize for {pid}: {e}");
                            }
                        }
                    }
                    // Reap any finished in-flight tasks so the vec doesn't
                    // grow unboundedly.
                    in_flight.retain(|h| !h.is_finished());
                }
            }
        }
    })
}

fn spawn_append(
    pid: &str,
    events: Vec<EventRow>,
    collector: std::sync::Weak<StatsCollector>,
) -> tokio::task::JoinHandle<()> {
    let pid = pid.to_string();
    tokio::spawn(async move {
        let c = collector.upgrade();
        append_events(&pid, &events, c.as_ref()).await;
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::collector::{EventRow, EventType, StatsCollector};
    use chrono::{DateTime, Utc};
    use engram_types::config::StatsConfig;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn unique_pid(prefix: &str) -> String {
        static N: AtomicU64 = AtomicU64::new(0);
        format!("test-{}-{:016x}", prefix, N.fetch_add(1, Ordering::Relaxed))
    }

    /// Tests use synthetic project IDs without going through `MemoryStore::init`,
    /// so we have to pre-create the project directory ourselves — the backend's
    /// `connect_for` refuses to create LanceDB scaffolding under a parent that doesn't exist.
    async fn ensure_project_dir(pid: &str) {
        let parent = lancedb_root(pid).unwrap().parent().unwrap().to_path_buf();
        tokio::fs::create_dir_all(&parent).await.unwrap();
    }

    fn tool_event(ts: DateTime<Utc>, tool: &str, ms: f64, success: bool, sid: &str) -> EventRow {
        EventRow {
            ts,
            event_type: EventType::ToolCall,
            tool: Some(tool.to_string()),
            stage: None,
            duration_ms: Some(ms),
            success: Some(success),
            hit: None,
            retrieval_quality: None,
            session_id: Some(sid.to_string()),
            memory_ids: None,
        }
    }

    #[tokio::test]
    async fn append_then_load_roundtrip() {
        let pid = unique_pid("rt");
        ensure_project_dir(&pid).await;
        let now = Utc::now();
        let events = vec![
            tool_event(now, "query", 12.5, true, "sess-A"),
            tool_event(
                now + chrono::Duration::seconds(1),
                "create",
                22.0,
                true,
                "sess-A",
            ),
        ];
        append_events(&pid, &events, None).await;

        let read = load_recent(&pid, 100).await.unwrap();
        assert_eq!(read.len(), 2);
        assert_eq!(read[0].tool.as_deref(), Some("query"));
        assert_eq!(read[1].tool.as_deref(), Some("create"));
        assert_eq!(read[1].session_id.as_deref(), Some("sess-A"));
    }

    #[tokio::test]
    async fn load_recent_empty_when_no_table() {
        let pid = unique_pid("empty");
        ensure_project_dir(&pid).await;
        let read = load_recent(&pid, 10).await.unwrap();
        assert!(read.is_empty());
    }

    #[tokio::test]
    async fn hydrate_replays_into_collector() {
        let pid = unique_pid("hyd");
        ensure_project_dir(&pid).await;
        let now = Utc::now();
        let events = vec![
            tool_event(now, "query", 10.0, true, "sess-X"),
            tool_event(
                now + chrono::Duration::milliseconds(50),
                "query",
                20.0,
                true,
                "sess-X",
            ),
        ];
        append_events(&pid, &events, None).await;

        let collector = StatsCollector::new(StatsConfig::default());
        let recent = load_recent(&pid, 100).await.unwrap();
        collector.replay_events(&pid, &recent);

        let snap = collector.snapshot(&pid, false);
        assert_eq!(snap.view.usage.total_calls, 2);
        let q = snap.view.timings_ms.tool.get("query").unwrap();
        assert_eq!(q.count, 2);
    }

    #[tokio::test]
    async fn prune_drops_old_rows_when_retention_set() {
        let pid = unique_pid("prune");
        ensure_project_dir(&pid).await;
        let now = Utc::now();
        let events = vec![
            tool_event(now - chrono::Duration::days(40), "query", 1.0, true, "old"),
            tool_event(now, "query", 2.0, true, "new"),
        ];
        append_events(&pid, &events, None).await;

        prune_older_than(&pid, 30).await.unwrap();

        let read = load_recent(&pid, 100).await.unwrap();
        assert_eq!(read.len(), 1, "stale row pruned");
        assert_eq!(read[0].session_id.as_deref(), Some("new"));
    }

    /// Unbounded-growth guard: the *default* config retention must be finite
    /// and pruning with it must actually delete rows older than the window
    /// while keeping everything inside it.
    #[tokio::test]
    async fn prune_with_default_retention_drops_ancient_rows() {
        let pid = unique_pid("prune-default");
        ensure_project_dir(&pid).await;
        let now = Utc::now();
        let events = vec![
            tool_event(
                now - chrono::Duration::days(120),
                "query",
                1.0,
                true,
                "ancient",
            ),
            tool_event(now - chrono::Duration::days(10), "query", 2.0, true, "kept"),
            tool_event(now, "query", 3.0, true, "fresh"),
        ];
        append_events(&pid, &events, None).await;

        let days = StatsConfig::default()
            .retention_days
            .expect("default retention must be finite (Some(90))");
        prune_older_than(&pid, days).await.unwrap();

        let read = load_recent(&pid, 100).await.unwrap();
        assert_eq!(read.len(), 2, "only the 120-day-old row is pruned");
        assert_eq!(read[0].session_id.as_deref(), Some("kept"));
        assert_eq!(read[1].session_id.as_deref(), Some("fresh"));
    }

    /// #16: `load_recent` returns the `cap` MOST-RECENT rows (not the oldest
    /// `cap`), in ascending chronological order — exercising the pushed-down
    /// `ORDER BY ts DESC LIMIT cap`.
    #[tokio::test]
    async fn load_recent_returns_newest_cap_in_chronological_order() {
        let pid = unique_pid("recent-cap");
        ensure_project_dir(&pid).await;
        let now = Utc::now();
        // Five events at strictly increasing timestamps, labelled by rank.
        let events: Vec<_> = (0..5)
            .map(|i| {
                tool_event(
                    now + chrono::Duration::seconds(i),
                    "query",
                    1.0,
                    true,
                    &format!("s{i}"),
                )
            })
            .collect();
        append_events(&pid, &events, None).await;

        // cap = 3 must return the THREE newest (s2, s3, s4), oldest-first.
        let read = load_recent(&pid, 3).await.unwrap();
        let sessions: Vec<&str> = read
            .iter()
            .map(|e| e.session_id.as_deref().unwrap())
            .collect();
        assert_eq!(
            sessions,
            vec!["s2", "s3", "s4"],
            "must return the newest cap rows, chronologically"
        );
    }

    /// R4 regression: project IDs without an initialized parent directory
    /// must not trigger creation of phantom telemetry scaffolding.
    #[tokio::test]
    async fn append_skipped_for_uninitialized_project() {
        let pid = unique_pid("ghost"); // intentionally NOT calling ensure_project_dir
        let now = Utc::now();
        let events = vec![tool_event(now, "query", 1.0, true, "g")];
        append_events(&pid, &events, None).await;

        // No table created, no events written.
        let read = load_recent(&pid, 10).await.unwrap();
        assert!(read.is_empty(), "phantom dir suppressed");
    }

    /// End-to-end: events emitted via the collector flow through the
    /// channel, the flush task drains and persists them, and a fresh
    /// collector hydrating from disk sees the same counters. Exercises
    /// the full StatsCollector → mpsc → spawn_flush_task → LanceDB →
    /// hydrate_collector pipeline.
    #[tokio::test]
    async fn flush_task_persists_events_end_to_end() {
        let pid = unique_pid("e2e");
        ensure_project_dir(&pid).await;

        // Build a collector and drive a flush task with a tight tick
        // interval so the test doesn't have to wait long.
        let config = StatsConfig {
            flush_interval_secs: 1,
            ..StatsConfig::default()
        };
        let collector = StatsCollector::new(config.clone());
        let rx = collector.take_receiver().unwrap();
        let handle = spawn_flush_task(
            rx,
            config.flush_interval_secs,
            config.retention_days,
            Arc::downgrade(&collector),
        );

        // Record a few events under the project.
        collector.record_tool_call(&pid, "query", 12.0, true, Some("S"));
        collector.record_tool_call(&pid, "create", 22.0, true, Some("S"));
        collector.record_query_outcome(&pid, true, "full", Some("S"));

        // Drop the collector so the flush task drains and exits cleanly.
        drop(collector);
        let _ = handle.await;

        // Hydrate a fresh collector from disk and assert the event log
        // contains everything we just emitted.
        let fresh = StatsCollector::new(StatsConfig::default());
        let recent = load_recent(&pid, 1024).await.unwrap();
        assert!(
            recent.len() >= 3,
            "expected at least 3 events on disk, got {}",
            recent.len()
        );
        fresh.replay_events(&pid, &recent);

        let snap = fresh.snapshot(&pid, false);
        assert_eq!(snap.view.usage.total_calls, 2);
        assert_eq!(snap.view.queries.total, 1);
        assert_eq!(snap.view.queries.hits, 1);
        assert_eq!(snap.view.usage.unique_sessions, 1);
    }
}
