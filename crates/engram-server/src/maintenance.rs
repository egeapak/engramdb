//! The network server's maintenance schedule.
//!
//! A laptop runs its housekeeping on CLI and hook traffic: each command
//! checks a machine-wide marker and, when the window has passed, maintains
//! the project it runs in. A server has no such traffic and one process for
//! every store, so a timer does it instead, per store:
//!
//! - **Full pass**, when the store's own `[maintenance] interval_secs` has
//!   passed since its last one (and `[maintenance] enabled`): repair an
//!   emptied index, health check, drain hook and usage events, compact,
//!   promotion, consolidation and conversation indexing
//!   ([`engramdb::ops::maintain_store`]). The first pass of each store runs
//!   one tick after start.
//! - **Compaction check** between full passes, at most every
//!   `[maintenance] compaction_min_interval_secs`: when the store has
//!   `compaction_fragment_threshold` small fragments or more, compact it (the
//!   check a local `query` makes).
//! - **Registry cleanup** (stale entries, orphan data dirs), on the global
//!   store's interval.
//!
//! Stores are maintained one at a time, so the schedule never competes with
//! requests for more than one store's work. A shutdown stops it between
//! stores.
//!
//! - **Sync** (in the full pass): the external-change scan, so a file
//!   changed outside the server (an editor, a CLI) becomes ops devices
//!   receive; then the store's own new ops are fed to devices and its op log
//!   and feed are compacted ([`crate::sync::SyncHub::compact`]). A store
//!   whose maintenance is off (`[maintenance] enabled = false`, or
//!   `ENGRAMDB_DISABLE_AUTO_MAINTENANCE`) still gets this step, alone, on
//!   the same interval: feed retention and numbering are not optional.
//!
//! - **Transcript retention** (in the full pass of a project store), only
//!   with `[server] keep_all_transcripts = false`: the project's own
//!   `[harvest]` retention sweep, exactly as SessionEnd runs it on a device
//!   ([`engramdb::ops::sweep_transcript_copies`]). By default the server keeps
//!   every copy, because it is the one replica that has them all.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use engram_mcp::server::{NetworkState, StoreKey};
use engramdb::ops::ProviderCache;
use engramdb::storage::OpenMode;
use engramdb::types::EngramConfig;

/// How often the schedule looks for due work. Each store's own
/// `[maintenance]` settings decide when it is due; this only bounds how
/// late a due pass starts.
pub const TICK: Duration = Duration::from_secs(60);

/// When each store last had each kind of pass.
#[derive(Default)]
pub struct Schedule {
    full: HashMap<StoreKey, Instant>,
    compaction: HashMap<StoreKey, Instant>,
    registry: Option<Instant>,
    /// Run each project's transcript retention sweep in its full pass
    /// (`[server] keep_all_transcripts = false`). Off by default.
    pub prune_transcripts: bool,
}

/// What one tick did, for tests and logs.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct TickReport {
    /// Stores that had a full pass.
    pub full: Vec<String>,
    /// Stores that were compacted between full passes.
    pub compacted: Vec<String>,
    /// Whether the registry cleanup ran.
    pub registry: bool,
    /// Stores whose maintenance is off that had the sync step alone.
    pub sync_only: Vec<String>,
}

/// Start the schedule. It stops when `shutdown` changes.
pub fn spawn(
    state: Arc<NetworkState>,
    cache: ProviderCache,
    hub: Option<Arc<crate::sync::SyncHub>>,
    prune_transcripts: bool,
    mut shutdown: tokio::sync::watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut schedule = Schedule {
            prune_transcripts,
            ..Schedule::default()
        };
        loop {
            tokio::select! {
                _ = tokio::time::sleep(TICK) => {}
                _ = shutdown.changed() => return,
            }
            let report = tick(&state, &cache, hub.as_deref(), &mut schedule, &shutdown).await;
            if !report.full.is_empty() || !report.compacted.is_empty() {
                tracing::debug!(
                    full = report.full.len(),
                    compacted = report.compacted.len(),
                    "engramdb server: maintenance tick"
                );
            }
        }
    })
}

async fn store_config(key: &StoreKey) -> Option<EngramConfig> {
    let store = key.open(OpenMode::ReadOnly).await.ok()?;
    let path = engramdb::storage::paths::project_dir(&store.project_dir).join("config.toml");
    Some(engramdb::storage::config::load_config_or_default(&path).await)
}

/// Run the work that is due now. Stops between stores once `shutdown` is
/// set.
pub async fn tick(
    state: &NetworkState,
    cache: &ProviderCache,
    hub: Option<&crate::sync::SyncHub>,
    schedule: &mut Schedule,
    shutdown: &tokio::sync::watch::Receiver<bool>,
) -> TickReport {
    let mut report = TickReport::default();
    let stores = match state.all_stores().await {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!("engramdb server maintenance: cannot list stores: {e}");
            return report;
        }
    };
    for key in stores {
        if *shutdown.borrow() {
            return report;
        }
        let Some(config) = store_config(&key).await else {
            continue;
        };
        let status = engramdb::ops::maintenance_status(&config.maintenance).await;
        if !status.enabled {
            // The sync step is not user-facing housekeeping: without it the
            // feed and the op log grow without bound and a write made on
            // this machine outside the server never reaches devices. It runs
            // on the same interval whatever `[maintenance] enabled` or
            // `ENGRAMDB_DISABLE_AUTO_MAINTENANCE` say (SS-6).
            let due = hub.is_some()
                && schedule
                    .full
                    .get(&key)
                    .is_none_or(|t| t.elapsed() >= status.interval);
            if due {
                schedule.full.insert(key.clone(), Instant::now());
                if sync_pass(cache, hub, &key).await {
                    report.sync_only.push(key.spec());
                }
            }
            continue;
        }

        if matches!(key, StoreKey::Global) {
            let due = schedule
                .registry
                .is_none_or(|t| t.elapsed() >= status.interval);
            if due {
                schedule.registry = Some(Instant::now());
                report.registry = true;
                if let Err(e) =
                    engramdb::ops::projects::prune_stale_projects(state.registry().as_ref(), |_| {})
                        .await
                {
                    tracing::warn!("engramdb server maintenance: project cleanup failed: {e}");
                }
            }
        }

        let full_due = schedule
            .full
            .get(&key)
            .is_none_or(|t| t.elapsed() >= status.interval);
        if full_due {
            schedule.full.insert(key.clone(), Instant::now());
            schedule.compaction.insert(key.clone(), Instant::now());
            full_pass(state, cache, hub, &key, config, schedule.prune_transcripts).await;
            report.full.push(key.spec());
            continue;
        }

        let m = &config.maintenance;
        let compaction_due = m.compaction_fragment_threshold > 0
            && schedule
                .compaction
                .get(&key)
                .is_none_or(|t| t.elapsed() >= Duration::from_secs(m.compaction_min_interval_secs));
        if compaction_due {
            schedule.compaction.insert(key.clone(), Instant::now());
            if compact_if_fragmented(&key, m.compaction_fragment_threshold).await {
                report.compacted.push(key.spec());
            }
        }
    }
    report
}

/// The full pass for one store, with an engine on this process's models
/// for the jobs that embed (consolidation, conversation indexing).
async fn full_pass(
    state: &NetworkState,
    cache: &ProviderCache,
    hub: Option<&crate::sync::SyncHub>,
    key: &StoreKey,
    config: EngramConfig,
    prune_transcripts: bool,
) {
    let store = match key.open(OpenMode::ReadWrite).await {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!(
                "engramdb server maintenance: store {} did not open: {e}",
                key.spec()
            );
            return;
        }
    };
    if prune_transcripts {
        if let StoreKey::Project { dir, .. } = key {
            sweep_transcripts(
                state.registry().clone(),
                dir.clone(),
                config.clone(),
                key.spec(),
            )
            .await;
        }
    }
    let providers = cache.get(&config, None).await;
    let engine = engramdb::ops::assemble_engine(store.clone(), config, providers);
    let mut report = engramdb::ops::MaintenanceReport {
        ran: true,
        ..Default::default()
    };
    engramdb::ops::maintain_store(
        &store,
        state.registry().as_ref(),
        Some(&engine),
        &mut report,
    )
    .await;
    sync_step(hub, key, &store, &engine).await;
}

/// The sync step alone, for a store whose maintenance is off: open it, scan
/// for external changes, number and compact. Whether the store has sync.
async fn sync_pass(
    cache: &ProviderCache,
    hub: Option<&crate::sync::SyncHub>,
    key: &StoreKey,
) -> bool {
    let store = match key.open(OpenMode::ReadWrite).await {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!(
                "engramdb server maintenance: store {} did not open: {e}",
                key.spec()
            );
            return false;
        }
    };
    if store.sync().is_none() {
        return false;
    }
    let engine = engramdb::sync::stores::engine_for(store.clone(), cache).await;
    sync_step(hub, key, &store, &engine).await;
    true
}

/// The external-change scan, then the hub's numbering and compaction of
/// the store's log and feed.
async fn sync_step(
    hub: Option<&crate::sync::SyncHub>,
    key: &StoreKey,
    store: &engramdb::storage::MemoryStore,
    engine: &engramdb::retrieval::RetrievalEngine,
) {
    if store.sync().is_none() {
        return;
    }
    if let Err(e) = engramdb::ops::sync_apply::scan_external(engine).await {
        tracing::warn!(
            "engramdb server maintenance: the external-change scan of {} failed: {e}",
            key.spec()
        );
    }
    if let (Some(hub), Ok(sync_key)) = (
        hub,
        engramdb::storage::store::sync::store_key(&store.project_id),
    ) {
        hub.compact(&sync_key).await;
    }
}

/// The project's transcript retention sweep. The harvest helpers' futures
/// are not `Send` (a higher-ranked lifetime inside them fails rustc's check,
/// as on the SessionEnd path), so the sweep runs on a blocking thread that
/// drives it on this runtime.
async fn sweep_transcripts(
    registry: Arc<dyn engramdb::storage::RegistryBackend>,
    dir: std::path::PathBuf,
    config: EngramConfig,
    spec: String,
) {
    let handle = tokio::runtime::Handle::current();
    let joined = tokio::task::spawn_blocking(move || {
        handle.block_on(async {
            match engramdb::ops::harvest::session_scope(&dir, registry.as_ref()).await {
                Ok(scope) => {
                    engramdb::ops::sweep_transcript_copies(
                        &scope,
                        &config,
                        "engramdb server maintenance",
                    )
                    .await;
                }
                Err(e) => tracing::warn!(
                    "engramdb server maintenance: no transcript retention for {spec}: {e}"
                ),
            }
        })
    })
    .await;
    if let Err(e) = joined {
        tracing::warn!("engramdb server maintenance: the transcript sweep failed: {e}");
    }
}

/// Compact `key` when it has `threshold` small fragments or more. Returns
/// whether it compacted.
async fn compact_if_fragmented(key: &StoreKey, threshold: usize) -> bool {
    let Ok(store) = key.open(OpenMode::ReadWrite).await else {
        return false;
    };
    match store.fragmentation().await {
        Ok(f) if f.small_fragments >= threshold => match store.optimize().await {
            Ok(_) => true,
            Err(e) => {
                tracing::warn!(
                    "engramdb server maintenance: compaction of {} failed: {e}",
                    key.spec()
                );
                false
            }
        },
        Ok(_) => false,
        Err(e) => {
            tracing::debug!(
                "engramdb server maintenance: fragmentation of {} unreadable: {e}",
                key.spec()
            );
            false
        }
    }
}
