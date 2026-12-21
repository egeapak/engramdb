//! Automatic, best-effort housekeeping for the main worktree.
//!
//! Both front-ends route memory operations to a project's *main* worktree (see
//! [`crate::storage::worktree`]). When an operation is invoked **directly on the
//! main worktree** — not from a linked worktree — this module runs two cheap,
//! self-healing maintenance passes:
//!
//! 1. **Orphan cleanup** — [`crate::ops::projects::prune_stale_projects`] drops
//!    registry entries whose project is gone, deletes orphan global data dirs,
//!    and repairs broken parent links.
//! 2. **Quick health check** — [`crate::ops::doctor::doctor`] compares the main
//!    project's index against the memory files on disk and warns if they
//!    have drifted (the user is told to run `engramdb reindex`).
//!
//! The pass is **throttled** via a timestamp marker under the global data dir so
//! it runs at most once per the resolved interval regardless of how many
//! commands or sessions fire, and it is **best-effort**: every failure is logged
//! and swallowed so routine operations are never blocked.
//!
//! Both behaviours are configured via the `[maintenance]` section of
//! `config.toml` ([`crate::types::MaintenanceConfig`]), with override ladders:
//!
//! - **enabled**: `--no-maintenance` CLI flag (`cli_skip`) >
//!   `ENGRAMDB_DISABLE_AUTO_MAINTENANCE` env (truthy: `1`/`true`/`yes`/`on`) >
//!   `config.enabled`.
//! - **interval**: `ENGRAMDB_AUTO_MAINTENANCE_INTERVAL_SECS` env >
//!   `config.interval_secs`.

use crate::ops::doctor::{doctor, DoctorResult};
use crate::ops::projects::{prune_stale_projects, PruneResult};
use crate::storage::{paths, MemoryStore, RegistryBackend};
use crate::types::MaintenanceConfig;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// Throttle marker file, stored under the global data dir.
const MARKER_FILE: &str = ".last_maintenance";

/// Filename prefix for the per-project compaction-pressure throttle marker.
/// Per project, because fragmentation is a property of one store's tables
/// while [`MARKER_FILE`] gates a machine-wide pass.
const COMPACTION_MARKER_PREFIX: &str = ".last_compaction-";

/// Outcome of an [`auto_maintain`] call.
#[derive(Debug, Default)]
pub struct MaintenanceReport {
    /// Whether the maintenance pass actually ran (false when disabled or
    /// throttled).
    pub ran: bool,
    /// Result of the orphan/stale project cleanup, if it ran and succeeded.
    pub prune: Option<PruneResult>,
    /// Result of the main store's health check, if it ran and succeeded.
    pub doctor: Option<DoctorResult>,
    /// Result of the index's `optimize`, if it ran and succeeded.
    pub optimize: Option<crate::storage::IndexOptimizeStats>,
    /// §11.3 promotion pass result, if it ran and succeeded.
    pub promotion: Option<crate::ops::task::PromotionReport>,
    /// §11.4 consolidation pass result, if an engine was supplied and the
    /// pass ran (it skips gracefully with no providers).
    pub consolidation: Option<crate::ops::compress::ConsolidationReport>,
    /// Conversation-index pass result, if an engine was supplied and
    /// `[harvest] index` is on.
    pub conversation_index: Option<crate::ops::harvest_index::IndexReport>,
    /// Rows the pass restored by reindexing a store whose index had lost every
    /// row while its memory files were still there.
    pub rebuilt_rows: Option<usize>,
    /// Memories the pass embedded again in a store that skipped 0.11, whose
    /// vectors only its `lancedb/` folder held (plan D6).
    pub reembedded: Option<usize>,
}

/// How many memory files a store holds when its index has no rows at all, or
/// `None` when the index has rows, there are no files, or the check failed.
///
/// Read-only: the SessionStart hook uses it to tell the agent to run
/// `engramdb reindex` (a hook has no budget for the rebuild itself).
pub async fn empty_index_file_count(store: &MemoryStore) -> Option<usize> {
    match store.count().await {
        Ok(0) => {}
        Ok(_) => return None,
        Err(e) => {
            tracing::warn!("engramdb: could not count index rows: {e}");
            return None;
        }
    }
    let files = store.list_file_ids().await.ok()?.len();
    (files > 0).then_some(files)
}

/// Rebuild the index of a store that has memory files but no index rows.
///
/// The shape the orphan sweep leaves behind for a project that is initialized
/// but missing from the registry: the sweep removes `<data>/projects/<id>/`
/// (keeping it only while it holds data nothing else can recreate, see
/// `paths::holds_irreplaceable_data`), and the next open creates an empty
/// table. Every query then finds nothing, though the `.md` files are all
/// there. `reindex` is the documented repair and only reads those files, so
/// it is safe to run unasked; it rebuilds metadata only, and the "Memory
/// vectors" doctor check then names the memories still without vectors.
///
/// Returns the rows restored, or `None` when there was nothing to do or the
/// check or the rebuild failed (logged).
pub async fn rebuild_empty_index(store: &MemoryStore) -> Option<usize> {
    let files = empty_index_file_count(store).await?;
    match store.reindex().await {
        Ok(n) => {
            tracing::warn!(
                "engramdb: the index of {} had no rows for {files} memory file(s); rebuilt {n} row(s) from the files",
                store.project_dir.display()
            );
            Some(n)
        }
        Err(e) => {
            tracing::warn!(
                "engramdb: the index of {} has no rows for {files} memory file(s) and the rebuild failed ({e}) — run `engramdb reindex`",
                store.project_dir.display()
            );
            None
        }
    }
}

/// How many live memories [`reembed_after_skipped_import`] would embed
/// again, without an engine: the store's vectors were only in its
/// `lancedb/` folder (it skipped 0.11, which copied them; 0.12 no longer
/// reads that folder), the one automatic re-embed has not finished, and
/// some live memory has none. `None` when nothing is due. The cheap checks
/// (marker, rows) come before the one that reads the folder, so a caller
/// can ask on every start and build an engine only when this says so.
pub async fn legacy_reembed_due(store: &MemoryStore) -> Option<usize> {
    if store.legacy_reembed_tried().await {
        return None;
    }
    let rows = store.list_for_filtering().await.ok()?;
    let missing = rows
        .iter()
        .filter(|r| r.invalidated_at.is_none() && !r.has_embedding)
        .count();
    if missing == 0 {
        return None;
    }
    let vectors_unread = match store.legacy_lance_unsized().await {
        crate::storage::legacy_lance::LegacyLance::NotImported { tables, .. }
        | crate::storage::legacy_lance::LegacyLance::Partly { tables, .. } => {
            tables.iter().any(|t| t == "chunks")
        }
        _ => false,
    };
    vectors_unread.then_some(missing)
}

/// The lock file beside a store's index that one legacy re-embed holds.
const REEMBED_LOCK_FILE: &str = "legacy_reembed.lock";

/// Takes the store's re-embed lock without waiting: `None` when another
/// process holds it, or when it cannot be opened (warned; the run is then
/// skipped, never run unguarded).
fn try_reembed_lock(store: &MemoryStore) -> Option<std::fs::File> {
    let dir = crate::storage::paths::store_data_dir(&store.project_id).ok()?;
    let path = dir.join(REEMBED_LOCK_FILE);
    // The store's data dir is the owner's, 0700 (`paths::ensure_private_dir`).
    let file = match std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)
    {
        Ok(file) => file,
        Err(e) => {
            tracing::warn!(
                "engramdb: could not open {} ({e}); the re-embed of {} waits for the next start",
                path.display(),
                store.project_dir.display()
            );
            return None;
        }
    };
    file.try_lock().ok()?;
    Some(file)
}

/// Embeds again the live memories that have no vectors, in a store whose
/// vectors only its `lancedb/` folder held ([`legacy_reembed_due`]). Needs
/// an engine with an embedding model, so it runs where one is at hand: MCP
/// stdio startup (for the session's project, the global store and the
/// subscribed groups, whenever it is due, not on the maintenance throttle)
/// and the network server's maintenance timer; elsewhere `doctor` names
/// the command. `None` when there was nothing to do.
///
/// It runs to its end **once** per store: the marker in the index meta is
/// written after the reindex returns (done or failed), so a run cut short
/// (the session ended, the process was killed) runs again next time, and
/// the memories it already embedded are skipped (their embed digests
/// match: the reindex writes vectors in batches of
/// [`super::reindex::EMBED_BATCH`] memories, so a cut costs at most one
/// batch). One run per store at a time: a non-blocking lock file beside the
/// index (`legacy_reembed.lock`) makes another process's start skip it. After that, some memories may still have no vectors (a file
/// that does not parse, a model that fails), and trying again on every
/// start would read every file each time: `doctor`'s "Memory vectors"
/// check names the command instead.
pub async fn reembed_after_skipped_import(
    store: &MemoryStore,
    engine: Option<&crate::retrieval::engine::RetrievalEngine>,
) -> Option<usize> {
    let engine = engine.filter(|e| e.embeddings_available())?;
    legacy_reembed_due(store).await?;
    // One run per store at a time, machine-wide: every MCP session checks
    // the global store and its groups at start, and N sessions opened
    // after an upgrade would each embed the same store. Another process's
    // run holds the lock; this one does nothing and the next start checks
    // again. Held until the end of this function.
    let _lock = try_reembed_lock(store)?;
    // Checked again under the lock: the run that held it may have finished.
    let missing = legacy_reembed_due(store).await?;
    let options = super::reindex::ReindexOptions {
        embeddings_only: true,
        ..Default::default()
    };
    let plural = |n: usize| if n == 1 { "y" } else { "ies" };
    let outcome = super::reindex::reindex(store, Some(engine), options).await;
    if let Err(e) = store.mark_legacy_reembed_tried().await {
        tracing::warn!(
            "engramdb: could not record the re-embed of {}: {e}",
            store.project_dir.display()
        );
    }
    match outcome {
        Ok(result) => {
            if result.embedded > 0 {
                tracing::warn!(
                    "engramdb: embedded {} memor{} of {} again: their vectors were only in the \
                     LanceDB folder, which this engramdb no longer reads",
                    result.embedded,
                    plural(result.embedded),
                    store.project_dir.display()
                );
            }
            let left = result.errors.len() + result.unparseable.len();
            if left > 0 {
                tracing::warn!(
                    "engramdb: {left} memor{} of {} still ha{} no vectors ({} failed to embed, \
                     {} do not parse) — fix them, then embed them with {}",
                    plural(left),
                    store.project_dir.display(),
                    if left == 1 { "s" } else { "ve" },
                    result.errors.len(),
                    result.unparseable.len(),
                    store.reembed_hint()
                );
            }
            Some(result.embedded)
        }
        Err(e) => {
            tracing::warn!(
                "engramdb: {missing} memor{} of {} have no vectors and embedding them again \
                 failed ({e}) — embed them with {}",
                plural(missing),
                store.project_dir.display(),
                store.reembed_hint()
            );
            None
        }
    }
}

/// Effective auto-maintenance status, for diagnostics (`engramdb doctor`).
///
/// Reflects the same override ladders [`auto_maintain`] applies — env over
/// config — so the report matches what an actual command-path pass would do
/// (with `cli_skip = false`, since `--no-maintenance` scopes to one invocation,
/// not the configured state). Best-effort: an unreadable marker reads as "never
/// run".
#[derive(Debug, Clone)]
pub struct MaintenanceStatus {
    /// Whether auto-maintenance is currently enabled (after the override ladder).
    pub enabled: bool,
    /// The resolved throttle window between passes.
    pub interval: Duration,
    /// When the last pass ran (from the marker), if it has ever run on this
    /// machine.
    pub last_run: Option<SystemTime>,
}

/// Resolve the effective [`MaintenanceStatus`] for the given config.
pub async fn maintenance_status(config: &MaintenanceConfig) -> MaintenanceStatus {
    let last_run = match marker_path() {
        Some(path) => tokio::fs::metadata(&path)
            .await
            .ok()
            .and_then(|m| m.modified().ok()),
        None => None,
    };
    MaintenanceStatus {
        enabled: resolve_enabled(config, false),
        interval: resolve_interval(config),
        last_run,
    }
}

/// Whether maintenance is disabled via the `ENGRAMDB_DISABLE_AUTO_MAINTENANCE`
/// environment variable (truthy: `1`/`true`/`yes`/`on`).
fn env_disabled() -> bool {
    std::env::var("ENGRAMDB_DISABLE_AUTO_MAINTENANCE")
        .ok()
        .map(|v| matches!(v.to_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false)
}

/// The throttle window override from the environment, if set and parseable.
fn env_interval_override() -> Option<Duration> {
    std::env::var("ENGRAMDB_AUTO_MAINTENANCE_INTERVAL_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(Duration::from_secs)
}

/// Resolve whether the maintenance pass should run, applying the override
/// ladder: CLI flag > env var > config.
fn resolve_enabled(config: &MaintenanceConfig, cli_skip: bool) -> bool {
    if cli_skip || env_disabled() {
        return false;
    }
    config.enabled
}

/// Resolve the throttle window: env override wins over the config value.
fn resolve_interval(config: &MaintenanceConfig) -> Duration {
    env_interval_override().unwrap_or_else(|| Duration::from_secs(config.interval_secs))
}

/// Path to the throttle marker, or `None` when the global data dir can't be
/// resolved (in which case maintenance is skipped rather than risking churn).
fn marker_path() -> Option<PathBuf> {
    paths::global_data_dir().ok().map(|d| d.join(MARKER_FILE))
}

/// Throttle marker for the compaction-pressure pass, separate from the full
/// maintenance marker so the two cadences do not reset each other.
fn compaction_marker_path(project_id: &str) -> Option<PathBuf> {
    paths::global_data_dir()
        .ok()
        .map(|d| d.join(format!("{COMPACTION_MARKER_PREFIX}{project_id}")))
}

/// Whether enough time has elapsed since the last pass to run again.
async fn maintenance_due(interval: Duration) -> bool {
    let Some(path) = marker_path() else {
        return false;
    };
    match tokio::fs::metadata(&path).await {
        Ok(meta) => match meta.modified() {
            // A clock that ran backwards (`elapsed()` Err) shouldn't wedge
            // maintenance off forever — treat it as due.
            Ok(modified) => modified.elapsed().map(|e| e >= interval).unwrap_or(true),
            Err(_) => true,
        },
        // No marker yet (first run on this machine) → due.
        Err(_) => true,
    }
}

/// Whether the compaction-pressure pass may fire for this project again yet.
async fn compaction_throttle_expired(project_id: &str, min_interval: Duration) -> bool {
    let Some(path) = compaction_marker_path(project_id) else {
        return false;
    };
    match tokio::fs::metadata(&path).await {
        Ok(meta) => match meta.modified() {
            Ok(modified) => modified
                .elapsed()
                .map(|e| e >= min_interval)
                .unwrap_or(true),
            Err(_) => true,
        },
        Err(_) => true,
    }
}

/// Compact this store if it has accumulated enough uncompacted fragments,
/// without waiting for the full maintenance window.
///
/// The full pass in [`auto_maintain`] is throttled to `interval_secs`
/// (6 hours by default) because it does expensive work — a registry sweep and
/// a store health scan. Fragmentation cannot wait that long: query latency
/// tracks fragment count, not row count, and a session that writes ~100
/// memories degrades every scan in the store several-fold for the rest of the
/// window (`docs/contributors/query-latency-profile.md`).
///
/// So this is a *separate, much cheaper* trigger: read fragment metadata (no
/// row data), and if it is over `compaction_fragment_threshold`, run
/// `optimize()` and nothing else. Its own short throttle
/// (`compaction_min_interval_secs`) keeps a write-heavy session from spinning
/// compaction on every command.
///
/// Best-effort throughout, exactly like [`auto_maintain`]: every failure is
/// logged and swallowed, because compaction is a latency optimization and
/// never correctness.
pub async fn auto_compact(
    dir: &Path,
    config: &MaintenanceConfig,
    cli_skip: bool,
) -> Option<crate::storage::IndexOptimizeStats> {
    if !resolve_enabled(config, cli_skip) || config.compaction_fragment_threshold == 0 {
        return None;
    }
    // Throttle first, on a plain file stat, so the overwhelmingly common case
    // costs one stat and nothing else — no store open, no index call.
    let project_id = crate::storage::project_id::compute_project_id(dir);
    if !compaction_throttle_expired(
        &project_id,
        Duration::from_secs(config.compaction_min_interval_secs),
    )
    .await
    {
        return None;
    }
    let store = match MemoryStore::open(dir).await {
        Ok(s) => s,
        // No store at this path (or an unreadable one) is not this pass's
        // problem — every caller is a best-effort hot-path invocation.
        Err(e) => {
            tracing::debug!("engramdb auto-compaction: could not open store: {e}");
            return None;
        }
    };

    let frag = match store.fragmentation().await {
        Ok(f) => f,
        // Unknown pressure is not an error: it only means we do not schedule
        // compaction this time round.
        Err(e) => {
            tracing::debug!("engramdb auto-compaction: could not read fragmentation: {e}");
            return None;
        }
    };

    // Stamp as soon as the check completes, not only when it compacts, and
    // before the work rather than after. Stamping only on the compacting path
    // would leave a below-threshold store paying a store open and an index
    // stats call on *every* invocation — the throttle has to cover the probe,
    // which is the expensive half of the common case. Stamping up-front also
    // stops a slow or failing compaction from becoming a hot retry loop across
    // concurrent invocations.
    if let Some(path) = compaction_marker_path(&project_id) {
        if let Some(parent) = path.parent() {
            let _ = tokio::fs::create_dir_all(parent).await;
        }
        let _ = tokio::fs::write(&path, chrono::Utc::now().to_rfc3339()).await;
    }

    if frag.small_fragments < config.compaction_fragment_threshold {
        return None;
    }

    match store.optimize().await {
        Ok(stats) => {
            tracing::info!(
                "engramdb auto-compaction: {} uncompacted fragment(s) over threshold {}, compacted {} fragment(s)",
                frag.small_fragments,
                config.compaction_fragment_threshold,
                stats.fragments_removed,
            );
            Some(stats)
        }
        Err(e) => {
            tracing::warn!("engramdb auto-compaction: optimize failed: {e}");
            None
        }
    }
}

/// Stamp the marker with the current time. Best-effort.
async fn record_maintenance() {
    let Some(path) = marker_path() else {
        return;
    };
    if let Some(parent) = path.parent() {
        let _ = tokio::fs::create_dir_all(parent).await;
    }
    let _ = tokio::fs::write(&path, chrono::Utc::now().to_rfc3339()).await;
}

/// Whether a call to [`auto_maintain`] right now would actually run (enabled
/// and past the throttle window). Callers that must do expensive setup to
/// *supply* the pass — the MCP server builds a `RetrievalEngine` so §11.4
/// consolidation can run — use this to skip that setup on throttled calls.
/// Advisory only: `auto_maintain` re-checks, so a lost race is just one
/// wasted setup, never a duplicate pass.
pub async fn maintenance_would_run(config: &MaintenanceConfig, cli_skip: bool) -> bool {
    resolve_enabled(config, cli_skip) && maintenance_due(resolve_interval(config)).await
}

/// Run automatic maintenance for `dir` (the resolved main project root).
///
/// `config` is the project's `[maintenance]` section and `cli_skip` is the
/// `--no-maintenance` flag (always `false` for the MCP server, which has no
/// such flag). Callers must only invoke this when operating on the **main**
/// worktree — a linked worktree should just link/consolidate (handled
/// elsewhere) and skip this housekeeping. Throttled and best-effort: never
/// returns an error and never panics, so it is safe to call on the hot path of
/// any command.
pub async fn auto_maintain(
    dir: &Path,
    registry: &dyn RegistryBackend,
    config: &MaintenanceConfig,
    cli_skip: bool,
) -> MaintenanceReport {
    auto_maintain_with_engine(dir, registry, config, cli_skip, None).await
}

/// [`auto_maintain`] with an optional engine for the provider-dependent
/// lifecycle jobs (§11.4 consolidation). Without one, consolidation is
/// skipped (graceful-skip contract); promotion runs regardless (it needs
/// only the telemetry log and the store).
pub async fn auto_maintain_with_engine(
    dir: &Path,
    registry: &dyn RegistryBackend,
    config: &MaintenanceConfig,
    cli_skip: bool,
    engine: Option<&crate::retrieval::engine::RetrievalEngine>,
) -> MaintenanceReport {
    if !resolve_enabled(config, cli_skip) {
        return MaintenanceReport::default();
    }
    if !maintenance_due(resolve_interval(config)).await {
        return MaintenanceReport::default();
    }
    // Stamp the marker up-front so a failure can't spin into a hot retry loop
    // and concurrent invocations don't all pile on the same pass.
    record_maintenance().await;

    let mut report = MaintenanceReport {
        ran: true,
        ..Default::default()
    };

    // 1) Clean up orphan/stale projects and repair broken hierarchy links.
    //
    // This runs on the command path of every ordinary invocation, before the
    // store is even opened, so it is the widest reach the sweep has: an
    // unregistered project is one `engramdb query` away from being swept. What
    // makes that safe is `reclaim_data_dir`, which retains any directory still
    // holding personal memories, transcript copies or a conversations table —
    // not anything this caller passes.
    match prune_stale_projects(registry, |_| {}).await {
        Ok(result) => {
            if result.stale_removed > 0
                || result.orphans_removed > 0
                || !result.hierarchy_cleared.is_empty()
            {
                tracing::info!(
                    "engramdb auto-maintenance: removed {} stale project(s), {} orphan data dir(s), cleared {} broken parent link(s)",
                    result.stale_removed,
                    result.orphans_removed,
                    result.hierarchy_cleared.len()
                );
            }
            report.prune = Some(result);
        }
        Err(e) => tracing::warn!("engramdb auto-maintenance: project cleanup failed: {e}"),
    }

    // 2..5) The store's own housekeeping (skip if not yet init'd).
    if paths::project_dir(dir).exists() {
        match MemoryStore::open(dir).await {
            Ok(store) => maintain_store(&store, registry, engine, &mut report).await,
            Err(e) => tracing::warn!(
                "engramdb auto-maintenance: could not open store at {}: {e}",
                dir.display()
            ),
        }
    }

    report
}

/// The per-store half of the maintenance pass (steps 2 to 5 of
/// [`auto_maintain_with_engine`]): repair an emptied index, health check,
/// drain hook and usage events, compact, promotion, and with an engine
/// consolidation and conversation indexing. No throttle of its own: the
/// caller decides when a store is due (the CLI's machine-wide marker, or the
/// network server's per-store schedule). Best-effort: every failure is
/// logged and swallowed. Conversation indexing runs for project stores only;
/// the global and group stores hold no transcripts.
pub async fn maintain_store(
    store: &MemoryStore,
    registry: &dyn RegistryBackend,
    engine: Option<&crate::retrieval::engine::RetrievalEngine>,
    report: &mut MaintenanceReport,
) {
    let dir = store.project_dir.as_path();
    // Before the health check, so it reports the repaired store.
    report.rebuilt_rows = rebuild_empty_index(store).await;
    report.reembedded = reembed_after_skipped_import(store, engine).await;
    match doctor(store).await {
        Ok(result) => {
            if !result.healthy {
                // Every finding that can flip `healthy` is named here.
                // Listing only two of them printed "0 stale, 0 orphaned" for
                // a store that failed on a third: a warning that told the
                // user nothing.
                tracing::warn!(
                    "engramdb auto-maintenance: store at {} is unhealthy ({} stale index entr(ies), {} orphaned file(s), {} changed since indexing, {} unreadable) — run `engramdb reindex` to repair",
                    dir.display(),
                    result.stale_entries.len(),
                    result.orphaned_files.len(),
                    result.drifted_entries.as_ref().map_or(0, |d| d.len()),
                    result.undetermined.len()
                );
            }
            report.doctor = Some(result);
        }
        Err(e) => tracing::warn!("engramdb auto-maintenance: store health check failed: {e}"),
    }

    // Hook stats: move the JSONL written by in-process hooks into
    // `hook_events`: the backup for users without a daemon, which otherwise
    // drains it.
    maintain_hook_events(store).await;
    // Usage events, the same backup role for the same users.
    super::usage::maintain_memory_events(store).await;

    // 3) Optimize the index: free dead readers' slots and mark a file with
    // much free space for compaction, for a workload that never runs
    // `gc`/`reindex` (the only other optimize() callers). This pass is
    // already throttled and best-effort, which is the contract optimize()
    // wants.
    match store.optimize().await {
        Ok(stats) => {
            if stats.old_versions_removed > 0 || stats.fragments_removed > 0 {
                tracing::info!(
                    "engramdb auto-maintenance: compacted {} fragment(s), pruned {} old version(s)",
                    stats.fragments_removed,
                    stats.old_versions_removed
                );
            }
            report.optimize = Some(stats);
        }
        Err(e) => tracing::warn!("engramdb auto-maintenance: index optimize failed: {e}"),
    }

    // 4) Lifecycle jobs (§11.5: all lifecycle work rides the throttled
    // maintenance pass). Promotion needs only telemetry + store;
    // consolidation additionally needs providers and runs only when the
    // caller supplied an engine.
    let full_config = crate::storage::config::load_config_or_default(
        &paths::project_dir(dir).join("config.toml"),
    )
    .await;
    let on_server =
        crate::storage::config::security_profile() == crate::types::SecurityProfile::Server;
    // With sync on, the automatic lifecycle writes (promotion, consolidation)
    // are the server's alone (server plan §2.3): every device deciding the
    // same cluster on its own would replicate one new fact per device, and
    // promotion would follow each device's partial usage. A device still
    // reports the suggestions. With no `[remote] url` there is no server,
    // so the device applies them. Declared: the server reads these switches
    // from its hosted copy's own `.engramdb/config.toml`, which a device's
    // project config does not reach.
    let lifecycle_writes = on_server
        || store.sync().is_none()
        || crate::storage::config::load_global_config_or_default()
            .await
            .remote
            .url
            .is_none();
    let promote_config;
    let promote_config = if lifecycle_writes {
        &full_config
    } else {
        let mut c = full_config.clone();
        c.epistemic.auto_promote = false;
        promote_config = c;
        &promote_config
    };
    match crate::ops::task::promote_reconfirmed_memories(store, promote_config).await {
        Ok(promo) => {
            for (id, summary, sessions) in &promo.suggestions {
                tracing::info!(
                    "engramdb auto-maintenance: memory {id} ('{summary}') was retrieved in {sessions} later sessions — promote to project-wide? (set [epistemic] auto_promote = true to automate)"
                );
            }
            if !promo.promoted.is_empty() {
                tracing::info!(
                    "engramdb auto-maintenance: auto-promoted {} memor(ies) to project-wide",
                    promo.promoted.len()
                );
            }
            report.promotion = Some(promo);
        }
        Err(e) => tracing::warn!("engramdb auto-maintenance: promotion pass failed: {e}"),
    }

    // Automatic handoff drafts for sessions that ended without one (plan
    // D10): built here, never in SessionEnd, whose budget is 1.5 s. Only
    // with an engine (a draft without vectors would be reported by doctor),
    // and never on the network server: it runs no hooks, and an `ended`
    // file on its host belongs to a device there.
    if let (Some(engine), false) = (engine, on_server) {
        match crate::ops::handoff::build_drafts(
            store,
            Some(engine),
            &full_config,
            registry,
            chrono::Utc::now(),
        )
        .await
        {
            Ok(r) => {
                if !r.built.is_empty() {
                    tracing::info!(
                        "engramdb auto-maintenance: drafted handoff(s) {} for sessions that ended without one",
                        r.built.join(", ")
                    );
                }
            }
            Err(e) => tracing::warn!("engramdb auto-maintenance: handoff drafts failed: {e:#}"),
        }
    }

    if let Some(engine) = engine {
        let apply = full_config.epistemic.auto_consolidate && lifecycle_writes;
        match crate::ops::compress::consolidation_pass(store, engine, &full_config, apply).await {
            Ok(cons) => {
                for cluster in &cons.clusters {
                    tracing::info!(
                        "engramdb auto-maintenance: {} similar observations could consolidate into a fact: {:?}",
                        cluster.source_ids.len(),
                        cluster.summaries
                    );
                }
                report.consolidation = Some(cons);
            }
            Err(e) => tracing::warn!("engramdb auto-maintenance: consolidation failed: {e}"),
        }

        // 5) Make past conversations searchable. Driven from here rather
        // than from `harvest mark` because the timeout arm is the
        // load-bearing one: a session nobody reviewed has no command to hang
        // off, and if search only found what had been read it would only
        // find what you no longer need. Sessions a human *did* settle are due
        // immediately, so "at harvest" and "on timeout" are the same pass
        // with two triggers.
        if !store.is_global() && !paths::is_group_id(&store.project_id) {
            report.conversation_index =
                index_conversations(dir, registry, &full_config, engine).await;
        }
    }
}

/// The conversation-index pass, split out to keep [`auto_maintain_with_engine`]
/// readable.
///
/// Returns `None` when the pass did not run at all — disabled, or the scope
/// could not be resolved — which is distinct from a pass that ran and indexed
/// nothing.
async fn index_conversations(
    dir: &Path,
    registry: &dyn RegistryBackend,
    config: &crate::types::EngramConfig,
    engine: &crate::retrieval::engine::RetrievalEngine,
) -> Option<crate::ops::harvest_index::IndexReport> {
    if !config.harvest.index {
        return None;
    }
    // Without a provider there is nothing to embed, and the graceful-skip
    // contract says a missing model degrades rather than errors.
    if !engine.embeddings_available() {
        return None;
    }
    let scope = match crate::ops::harvest::session_scope(dir, registry).await {
        Ok(scope) => scope,
        Err(e) => {
            tracing::warn!("engramdb auto-maintenance: could not resolve a harvest scope: {e}");
            return None;
        }
    };
    // The root project id, never `dir`'s own: the ledger, the transcript
    // copies and this index have to name one root or each half re-offers what
    // the other settled.
    let index = match crate::ops::harvest_index::open_index(&scope, config.embeddings.dimensions)
        .await
    {
        Ok(index) => index,
        Err(e) => {
            tracing::warn!("engramdb auto-maintenance: could not open the conversation index: {e}");
            return None;
        }
    };
    match crate::ops::harvest_index::index_pending(
        &scope,
        &index,
        engine,
        config.harvest.index_after(),
        config.harvest.index_batch,
    )
    .await
    {
        Ok(report) => {
            if !report.indexed.is_empty() {
                tracing::info!(
                    "engramdb auto-maintenance: indexed {} conversation(s) for search",
                    report.indexed.len()
                );
            }
            for skipped in &report.skipped {
                // Named, not counted: a conversation missing from search is
                // indistinguishable from one that never mentioned the topic.
                tracing::warn!(
                    "engramdb auto-maintenance: session {} was not indexed ({})",
                    skipped.session_id,
                    skipped.reason
                );
            }
            Some(report)
        }
        Err(e) => {
            tracing::warn!("engramdb auto-maintenance: conversation indexing failed: {e}");
            None
        }
    }
}

/// Hook stats housekeeping for one project: drain the JSONL that in-process
/// hooks write into the `hook_events` table, then prune it by
/// `[stats].retention_days` and compact it. The daemon drains as it serves
/// hooks; `gc` and the throttled CLI maintenance pass call this as the
/// backup for users who run without one. Best-effort: failures are logged.
pub async fn maintain_hook_events(store: &crate::storage::MemoryStore) {
    let config_path = store.project_dir.join(".engramdb").join("config.toml");
    let config = crate::storage::config::load_config_or_default(&config_path).await;
    let pid = &store.project_id;
    if config.stats.enabled {
        if let Err(e) = crate::telemetry::hooks::drain_to_table(&store.project_dir, pid).await {
            tracing::warn!("hook stats: drain failed (non-fatal): {e}");
        }
    }
    if let Some(days) = config.stats.retention_days {
        if let Err(e) = crate::telemetry::hook_events::prune_hook_events(pid, days).await {
            tracing::warn!("hook stats: prune failed (non-fatal): {e}");
        }
    }
    if let Err(e) = crate::telemetry::hook_events::optimize_hook_events(pid).await {
        tracing::debug!("hook stats: optimize failed (non-fatal): {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{InMemoryRegistry, MemoryStore};
    use crate::types::{Memory, MemoryType, Provenance};
    use tempfile::TempDir;

    /// A config with `interval_secs` so a pass is always due — lets most tests
    /// drive the throttle entirely through config, never touching the
    /// process-global env vars (only the two env-precedence tests below do).
    fn cfg(interval_secs: u64) -> MaintenanceConfig {
        MaintenanceConfig {
            enabled: true,
            interval_secs,
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn auto_maintain_runs_prune_and_doctor_on_healthy_store() {
        let dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(dir.path(), &registry).await.unwrap();
        let mem = Memory::new(MemoryType::Decision, "T", "C", Provenance::human());
        store.create(&mem).await.unwrap();

        let report = auto_maintain(dir.path(), &registry, &cfg(0), false).await;
        assert!(report.ran, "a due pass must run");
        assert!(report.prune.is_some(), "cleanup must have run");
        let doctor = report.doctor.expect("doctor must have run");
        assert!(doctor.healthy, "freshly-created store must be healthy");
    }

    /// The shape the orphan sweep leaves for an initialized project that
    /// dropped out of the registry: memory files intact, data directory gone,
    /// so the next open creates an empty index and every query finds nothing.
    #[tokio::test]
    async fn an_emptied_index_is_rebuilt() {
        let dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(dir.path(), &registry).await.unwrap();
        for n in 0..3 {
            let mem = Memory::new(
                MemoryType::Decision,
                format!("T{n}"),
                format!("C{n}"),
                Provenance::human(),
            );
            store.create(&mem).await.unwrap();
        }
        let index = crate::storage::paths::index_dir_for(
            &crate::storage::paths::lancedb_dir(&store.project_id).unwrap(),
        );
        drop(store);
        std::fs::remove_dir_all(&index).unwrap();
        // A new index beside a store that was indexed before owes a
        // rebuild, which the open itself does.
        let store = MemoryStore::open(dir.path()).await.unwrap();
        assert_eq!(store.count().await.unwrap(), 3, "rebuilt at open");
        // No LanceDB folder: nothing was lost, so nothing was warned.
        assert!(!store.legacy_warned().await);

        // A store with rows is left alone.
        assert_eq!(rebuild_empty_index(&store).await, None);
    }

    /// A store 0.11 never opened: its rows come back from the files at the
    /// open, and the maintenance pass embeds the memories again, since their
    /// vectors were only in the `lancedb/` folder this binary no longer reads.
    #[tokio::test]
    async fn a_store_that_skipped_0_11_is_rebuilt_and_embedded_again() {
        let dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(dir.path(), &registry).await.unwrap();
        for n in 0..3 {
            let mem = Memory::new(
                MemoryType::Decision,
                format!("T{n}"),
                format!("C{n}"),
                Provenance::human(),
            );
            store.create(&mem).await.unwrap();
        }
        let lance = crate::storage::paths::lancedb_dir(&store.project_id).unwrap();
        let index = crate::storage::paths::index_dir_for(&lance);
        drop(store);
        std::fs::remove_dir_all(&index).unwrap();
        let versions = lance.join("chunks.lance").join("_versions");
        std::fs::create_dir_all(&versions).unwrap();
        std::fs::write(versions.join("1.manifest"), b"x").unwrap();

        let store = MemoryStore::open(dir.path()).await.unwrap();
        assert_eq!(store.count().await.unwrap(), 3, "rebuilt at open");
        match store.legacy_lance().await {
            crate::storage::legacy_lance::LegacyLance::NotImported { tables, .. } => {
                assert_eq!(tables, vec!["chunks".to_string()]);
            }
            other => panic!("expected NotImported, got {other:?}"),
        }
        // The rebuild warned what was lost, and recorded that it did.
        assert!(store.legacy_warned().await);
        let rows = store.list_for_filtering().await.unwrap();
        assert!(rows.iter().all(|r| !r.has_embedding), "no vectors yet");

        // No engine: nothing to embed with, and nothing recorded.
        assert_eq!(legacy_reembed_due(&store).await, Some(3));
        assert_eq!(reembed_after_skipped_import(&store, None).await, None);
        assert_eq!(legacy_reembed_due(&store).await, Some(3));
        // A stub of the configured width (the shared one is 8 wide).
        struct Stub384;
        #[async_trait::async_trait]
        impl crate::embeddings::EmbeddingProvider for Stub384 {
            async fn embed(&self, _text: &str) -> anyhow::Result<Vec<f32>> {
                Ok(vec![0.05; 384])
            }
            async fn embed_batch(&self, texts: &[&str]) -> anyhow::Result<Vec<Vec<f32>>> {
                Ok(texts.iter().map(|_| vec![0.05; 384]).collect())
            }
            fn dimensions(&self) -> usize {
                384
            }
            fn model_id(&self) -> String {
                "stub-384".into()
            }
            fn max_tokens(&self) -> usize {
                512
            }
        }
        let engine = crate::retrieval::engine::RetrievalEngine::new(
            MemoryStore::open(dir.path()).await.unwrap(),
            crate::types::EngramConfig::default(),
        )
        .with_embedding_provider(std::sync::Arc::new(Stub384));
        assert_eq!(
            reembed_after_skipped_import(&store, Some(&engine)).await,
            Some(3)
        );
        let rows = store.list_for_filtering().await.unwrap();
        assert!(rows.iter().all(|r| r.has_embedding), "embedded again");
        // It runs once: the marker stops a second pass, whatever is left.
        assert_eq!(legacy_reembed_due(&store).await, None);
        assert_eq!(
            reembed_after_skipped_import(&store, Some(&engine)).await,
            None
        );
        // The folder is never touched.
        assert!(versions.join("1.manifest").exists());
    }

    /// The widest reach the prune sweep has, and the reason its retention rule
    /// has to hold without any help from the caller.
    ///
    /// This pass runs on the command path of every ordinary CLI/MCP invocation
    /// on the main worktree, *before* the store is opened, so a project missing
    /// from the registry — a lost or corrupted `registry.json`, a moved
    /// checkout — is one `engramdb query` away from being swept. It once was:
    /// the sweep deleted the data directory, taking the only copy of its
    /// personal memories. `reclaim_data_dir` now retains any directory still
    /// holding irreplaceable data, and this pins that the automatic pass gets
    /// that protection too — nothing here passes the sweep a project to spare.
    #[tokio::test]
    async fn auto_maintain_keeps_the_personal_memories_of_an_unregistered_project() {
        let dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(dir.path(), &registry).await.unwrap();
        let mut mem = Memory::new(MemoryType::Decision, "T", "C", Provenance::human());
        mem.visibility = crate::types::Visibility::Personal;
        store.create(&mem).await.unwrap();
        let memory_id = mem.id.to_string();

        // Lose the registry entry, leaving the data dir unreferenced.
        let mut reg = registry.load().await.unwrap();
        reg.projects.clear();
        registry.save(&reg).await.unwrap();

        let report = auto_maintain(dir.path(), &registry, &cfg(0), false).await;

        let prune = report.prune.expect("cleanup must have run");
        assert_eq!(
            prune.orphans_removed, 0,
            "maintenance swept the very project it was maintaining"
        );
        assert!(
            MemoryStore::open(dir.path())
                .await
                .unwrap()
                .get(&memory_id)
                .await
                .is_ok(),
            "personal memory destroyed by a routine maintenance pass"
        );
    }

    #[tokio::test]
    async fn auto_maintain_skips_doctor_for_uninitialized_store() {
        // No `.engramdb/` at `dir` → the store can't be opened, so the health
        // check is skipped, but cleanup still runs and nothing errors.
        let dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();

        let report = auto_maintain(dir.path(), &registry, &cfg(0), false).await;
        assert!(report.ran, "maintenance runs even without a store");
        assert!(report.prune.is_some(), "cleanup always runs");
        assert!(
            report.doctor.is_none(),
            "doctor must be skipped for an uninitialized store"
        );
    }

    #[tokio::test]
    async fn auto_maintain_reports_unhealthy_store_without_erroring() {
        let dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(dir.path(), &registry).await.unwrap();
        let mem = Memory::new(MemoryType::Decision, "T", "C", Provenance::human());
        let id = store.create(&mem).await.unwrap();

        // Delete the file behind the store's back → a stale index entry, so the
        // quick doctor must flag the store unhealthy (but auto_maintain must
        // still complete without erroring).
        let file = dir
            .path()
            .join(".engramdb")
            .join("memories")
            .join(format!("{id}.md"));
        tokio::fs::remove_file(&file).await.unwrap();

        let report = auto_maintain(dir.path(), &registry, &cfg(0), false).await;
        assert!(report.ran);
        let doctor = report.doctor.expect("doctor must have run");
        assert!(
            !doctor.healthy,
            "stale index entry must be reported unhealthy"
        );
    }

    #[tokio::test]
    async fn auto_maintain_disabled_by_cli_flag() {
        let dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        MemoryStore::init(dir.path(), &registry).await.unwrap();

        // cli_skip=true (the --no-maintenance flag) forces it off even though
        // config is enabled and the pass would otherwise be due.
        let report = auto_maintain(dir.path(), &registry, &cfg(0), true).await;
        assert!(!report.ran, "--no-maintenance must skip the pass");
    }

    #[tokio::test]
    async fn auto_maintain_disabled_by_config() {
        let dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        MemoryStore::init(dir.path(), &registry).await.unwrap();

        let disabled = MaintenanceConfig {
            enabled: false,
            interval_secs: 0,
            ..Default::default()
        };
        let report = auto_maintain(dir.path(), &registry, &disabled, false).await;
        assert!(!report.ran, "config.enabled=false must skip the pass");
    }

    #[tokio::test]
    async fn auto_maintain_throttled_until_interval_elapses() {
        let dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        MemoryStore::init(dir.path(), &registry).await.unwrap();

        // First pass: interval 0 → due → runs and writes the marker.
        let first = auto_maintain(dir.path(), &registry, &cfg(0), false).await;
        assert!(first.ran);

        // Second pass: a huge interval → throttled (marker is fresh).
        let second = auto_maintain(dir.path(), &registry, &cfg(100_000), false).await;
        assert!(!second.ran, "a fresh marker must throttle the next pass");
    }

    /// Minimal deterministic provider: the conversation pass must be shown
    /// to run or not run on the config, and loading a real model here would
    /// put this test in the `ml-models` group for no added coverage.
    struct StubEmbedder;

    #[async_trait::async_trait]
    impl crate::embeddings::EmbeddingProvider for StubEmbedder {
        async fn embed(&self, _text: &str) -> anyhow::Result<Vec<f32>> {
            Ok(vec![0.1; 8])
        }
        async fn embed_batch(&self, texts: &[&str]) -> anyhow::Result<Vec<Vec<f32>>> {
            Ok(texts.iter().map(|_| vec![0.1; 8]).collect())
        }
        fn dimensions(&self) -> usize {
            8
        }
        fn model_id(&self) -> String {
            "stub".into()
        }
        fn max_tokens(&self) -> usize {
            512
        }
    }

    async fn engine_with_stub(
        dir: &std::path::Path,
        registry: &InMemoryRegistry,
    ) -> crate::retrieval::engine::RetrievalEngine {
        let store = MemoryStore::open(dir).await.unwrap();
        let _ = registry;
        crate::retrieval::engine::RetrievalEngine::new(store, crate::types::EngramConfig::default())
            .with_embedding_provider(std::sync::Arc::new(StubEmbedder))
    }

    #[tokio::test]
    async fn conversation_indexing_runs_by_default_and_is_config_gated() {
        // The pass is what makes a session nobody reviewed searchable, so
        // "did it run" has to be observable — `None` (never ran) and an empty
        // report (ran, nothing due) are different states.
        let dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        MemoryStore::init(dir.path(), &registry).await.unwrap();
        let engine = engine_with_stub(dir.path(), &registry).await;

        let report =
            auto_maintain_with_engine(dir.path(), &registry, &cfg(0), false, Some(&engine)).await;
        assert!(report.ran);
        assert!(
            report.conversation_index.is_some(),
            "conversation indexing must run by default"
        );

        tokio::fs::write(
            dir.path().join(".engramdb").join("config.toml"),
            "[harvest]\nindex = false\n",
        )
        .await
        .unwrap();
        let report =
            auto_maintain_with_engine(dir.path(), &registry, &cfg(0), false, Some(&engine)).await;
        assert!(report.ran);
        assert!(
            report.conversation_index.is_none(),
            "`[harvest] index = false` must skip the pass entirely"
        );
    }

    #[tokio::test]
    async fn conversation_indexing_skips_without_an_embedding_provider() {
        // Graceful-skip contract: a missing model degrades the pass, it does
        // not error and it does not stop the rest of maintenance.
        let dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        MemoryStore::init(dir.path(), &registry).await.unwrap();
        let store = MemoryStore::open(dir.path()).await.unwrap();
        let engine = crate::retrieval::engine::RetrievalEngine::new(
            store,
            crate::types::EngramConfig::default(),
        );

        let report =
            auto_maintain_with_engine(dir.path(), &registry, &cfg(0), false, Some(&engine)).await;
        assert!(report.ran, "the rest of maintenance still runs");
        assert!(report.conversation_index.is_none());
    }

    // --- Env-precedence tests ---
    //
    // These mutate process-global env vars. They are isolated by nextest's
    // process-per-test model (each test is its own process; the `#[ctor]` arm
    // also redirects the data dir per-process), so no save/restore is needed —
    // that is exactly why this project mandates nextest over `cargo test`.

    #[tokio::test]
    async fn auto_maintain_disabled_by_env_over_enabled_config() {
        let dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        MemoryStore::init(dir.path(), &registry).await.unwrap();

        std::env::set_var("ENGRAMDB_DISABLE_AUTO_MAINTENANCE", "1");
        // config is enabled, but the env var must win and disable it.
        let report = auto_maintain(dir.path(), &registry, &cfg(0), false).await;
        assert!(!report.ran, "env disable must override an enabled config");
    }

    #[tokio::test]
    async fn auto_maintain_env_interval_overrides_config() {
        let dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        MemoryStore::init(dir.path(), &registry).await.unwrap();

        // config interval is huge (would never be due), but the env override of
        // 0 makes the pass due → it runs.
        std::env::set_var("ENGRAMDB_AUTO_MAINTENANCE_INTERVAL_SECS", "0");
        let report = auto_maintain(dir.path(), &registry, &cfg(100_000), false).await;
        assert!(report.ran, "env interval override must win over config");
    }

    /// Below the threshold the pass must not fire — otherwise every command on
    /// a quiet store pays a compaction.
    #[tokio::test]
    async fn auto_compact_is_a_no_op_below_the_threshold() {
        let dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        MemoryStore::init(dir.path(), &registry).await.unwrap();

        let config = MaintenanceConfig {
            enabled: true,
            interval_secs: 0,
            compaction_fragment_threshold: 10_000,
            compaction_min_interval_secs: 0,
        };
        assert!(auto_compact(dir.path(), &config, false).await.is_none());
    }

    /// `compaction_fragment_threshold = 0` opts out entirely, leaving
    /// compaction purely time-based as it was before this trigger existed.
    #[tokio::test]
    async fn auto_compact_threshold_zero_disables_the_trigger() {
        let dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(dir.path(), &registry).await.unwrap();
        for i in 0..12 {
            store
                .create(&Memory::new(
                    MemoryType::Convention,
                    format!("content {i}"),
                    format!("summary {i}"),
                    Provenance::agent("test"),
                ))
                .await
                .unwrap();
        }
        let config = MaintenanceConfig {
            enabled: true,
            interval_secs: 0,
            compaction_fragment_threshold: 0,
            compaction_min_interval_secs: 0,
        };
        assert!(auto_compact(dir.path(), &config, false).await.is_none());
    }

    /// `--no-maintenance` / the env kill-switch must suppress compaction too.
    #[tokio::test]
    async fn auto_compact_respects_cli_skip() {
        let dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        MemoryStore::init(dir.path(), &registry).await.unwrap();
        let config = MaintenanceConfig {
            enabled: true,
            interval_secs: 0,
            compaction_fragment_threshold: 1,
            compaction_min_interval_secs: 0,
        };
        assert!(auto_compact(dir.path(), &config, true).await.is_none());
    }

    /// The throttle must cover the *probe*, not just the compaction. Stamping
    /// only when compaction fires would leave a quiet store opening itself and
    /// asking the index for statistics on every single command.
    #[tokio::test]
    async fn auto_compact_throttles_the_probe_not_just_the_work() {
        let dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(dir.path(), &registry).await.unwrap();
        for i in 0..12 {
            store
                .create(&Memory::new(
                    MemoryType::Convention,
                    format!("content {i}"),
                    format!("summary {i}"),
                    Provenance::agent("test"),
                ))
                .await
                .unwrap();
        }

        // A threshold nothing can reach, so the first call checks and declines
        // to compact — but must still stamp the marker.
        let config = MaintenanceConfig {
            enabled: true,
            interval_secs: 0,
            compaction_fragment_threshold: 10_000,
            compaction_min_interval_secs: 3600,
        };
        assert!(auto_compact(dir.path(), &config, false).await.is_none());

        // With the marker stamped, a threshold of 1 must still be refused:
        // the throttle short-circuits before the probe runs.
        let eager = MaintenanceConfig {
            compaction_fragment_threshold: 1,
            ..config
        };
        assert!(
            auto_compact(dir.path(), &eager, false).await.is_none(),
            "the throttle must gate the probe, so an immediate second call does nothing"
        );
    }
}
