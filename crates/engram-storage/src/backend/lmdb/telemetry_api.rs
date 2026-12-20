//! The telemetry calls under the names and arguments of
//! `backend::lance::telemetry`, so `crate::telemetry` reaches whichever
//! backend is active through the same paths. A store's telemetry
//! environment is `db/telemetry/` beside its `lancedb/` folder
//! (`telemetry::persistence::lancedb_root`).
//!
//! Like Lance's connection cache, a writable handle is kept per folder for
//! the process's life, unless the folder is deleted or created again (it is
//! then opened again). A read with no cached handle opens read-only and
//! creates nothing; a prune or refresh of a store with no telemetry
//! environment does nothing, as on Lance.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::Result;

use super::spec::TELEMETRY;
use super::telemetry::LmdbTelemetry;

static HANDLES: Mutex<Option<HashMap<PathBuf, LmdbTelemetry>>> = Mutex::new(None);

/// The kept handle for `dir`, unless its folder was deleted or created
/// again since (`projects delete --purge`, a prune, a re-init): such a
/// handle writes into a file no path names, so it is dropped and the folder
/// opened again.
fn cached(dir: &Path) -> Option<LmdbTelemetry> {
    let mut guard = HANDLES.lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.as_mut()?;
    let t = map.get(dir)?;
    if t.is_replaced() {
        map.remove(dir);
        return None;
    }
    Some(t.clone())
}

/// Drops every kept handle ([`crate::release_index_handles`]).
pub(crate) fn release_all() {
    let mut guard = HANDLES.lock().unwrap_or_else(|e| e.into_inner());
    *guard = None;
}

/// Drops every kept handle whose folder was deleted or created again, so
/// the registry can open the new folder (heed allows one open per path).
pub(super) fn evict_replaced() {
    let mut guard = HANDLES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = guard.as_mut() {
        map.retain(|_, t| !t.is_replaced());
    }
}

/// The `db/` folder of the store whose telemetry `project_id` names.
fn db_dir_for(project_id: &str) -> Result<PathBuf> {
    Ok(super::db_dir_beside(
        &crate::telemetry::persistence::lancedb_root(project_id)?,
    ))
}

/// A writable handle for a store, created if absent. Refuses a store whose
/// folder does not exist (`MemoryStore::init` makes it), as Lance's
/// `connect_for` does: a typo'd or unregistered id must not get phantom
/// telemetry folders.
async fn writable_for(project_id: &str) -> Result<LmdbTelemetry> {
    let dir = db_dir_for(project_id)?;
    if cached(&dir).is_none() {
        let parent = dir
            .parent()
            .ok_or_else(|| anyhow::anyhow!("{} has no parent", dir.display()))?;
        if !tokio::fs::try_exists(parent).await.unwrap_or(false) {
            anyhow::bail!(
                "stats: project {project_id} has no initialized store at {}; refusing to \
                 create phantom telemetry folders",
                parent.display()
            );
        }
    }
    writable(&dir).await
}

/// A writable handle, created if absent.
async fn writable(dir: &Path) -> Result<LmdbTelemetry> {
    if let Some(t) = cached(dir) {
        return Ok(t);
    }
    let t = LmdbTelemetry::open_at(dir).await?;
    let mut guard = HANDLES.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .get_or_insert_with(HashMap::new)
        .insert(dir.to_path_buf(), t.clone());
    Ok(t)
}

/// A writable handle when the environment exists; `None` otherwise.
async fn writable_if_exists(dir: &Path) -> Result<Option<LmdbTelemetry>> {
    if let Some(t) = cached(dir) {
        return Ok(Some(t));
    }
    if !dir.join(TELEMETRY.dir).is_dir() {
        return Ok(None);
    }
    writable(dir).await.map(Some)
}

/// A handle to read with, creating nothing; `None` when there is no
/// environment.
async fn readable(dir: &Path) -> Result<Option<LmdbTelemetry>> {
    if let Some(t) = cached(dir) {
        return Ok(Some(t));
    }
    LmdbTelemetry::open_existing_at(dir).await
}

pub(crate) mod memory_events {
    use std::collections::{BTreeMap, HashMap, HashSet};

    use anyhow::Result;
    use chrono::{DateTime, Utc};

    use super::{db_dir_for, readable, writable_for, writable_if_exists};
    use crate::telemetry::memory_events::{DailySeries, EventRow, RollupEntry, TableUsage};

    pub(crate) async fn ingest_rows(store_id: &str, rows: &[EventRow], dedupe: bool) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        writable_for(store_id)
            .await?
            .ingest_rows(store_id, rows, dedupe)
            .await
    }

    pub(crate) async fn refresh(store_id: &str, ids: Option<&[String]>) -> Result<()> {
        match writable_if_exists(&db_dir_for(store_id)?).await? {
            Some(t) => t.refresh(store_id, ids).await,
            None => Ok(()),
        }
    }

    pub(crate) async fn prune_at(store_id: &str, cutoff: DateTime<Utc>) -> Result<()> {
        match writable_if_exists(&db_dir_for(store_id)?).await? {
            Some(t) => t.prune_at(store_id, cutoff).await,
            None => Ok(()),
        }
    }

    /// Lance compacts its tables; an LMDB environment needs nothing here.
    pub(crate) async fn optimize(_store_id: &str) -> Result<()> {
        Ok(())
    }

    pub(crate) async fn load_table_usage(
        store_id: &str,
        memory: Option<&str>,
    ) -> Result<TableUsage> {
        match readable(&db_dir_for(store_id)?).await? {
            Some(t) => t.load_table_usage(memory).await,
            None => Ok(TableUsage::default()),
        }
    }

    pub(crate) async fn load_rollup_entries(
        store_id: &str,
    ) -> Result<BTreeMap<String, RollupEntry>> {
        match readable(&db_dir_for(store_id)?).await? {
            Some(t) => t.load_rollup_entries().await,
            None => Ok(BTreeMap::new()),
        }
    }

    pub(crate) async fn load_series(
        store_id: &str,
        memory: Option<&str>,
        series: &mut DailySeries,
    ) -> Result<()> {
        match readable(&db_dir_for(store_id)?).await? {
            Some(t) => t.load_series(memory, series).await,
            None => Ok(()),
        }
    }

    pub(crate) async fn returned_sessions(
        store_id: &str,
        since: Option<DateTime<Utc>>,
    ) -> Result<HashMap<String, HashSet<String>>> {
        match readable(&db_dir_for(store_id)?).await? {
            Some(t) => t.returned_sessions(since).await,
            None => Ok(HashMap::new()),
        }
    }
}

pub(crate) mod hook_events {
    use anyhow::Result;

    use super::{db_dir_for, readable, writable_for, writable_if_exists};
    use crate::telemetry::hook_events::{Groups, HookEvent};

    pub(crate) async fn append(project_id: &str, events: &[HookEvent], dedupe: bool) -> Result<()> {
        if events.is_empty() {
            return Ok(());
        }
        writable_for(project_id)
            .await?
            .append_hook_events(events, dedupe)
            .await
    }

    pub(crate) async fn load_groups(
        project_id: &str,
        retention_days: Option<u64>,
        sample_cap: usize,
    ) -> Result<Groups> {
        match readable(&db_dir_for(project_id)?).await? {
            Some(t) => t.load_hook_groups(retention_days, sample_cap).await,
            None => Ok(Groups::new()),
        }
    }

    pub(crate) async fn prune(project_id: &str, retention_days: u64) -> Result<()> {
        match writable_if_exists(&db_dir_for(project_id)?).await? {
            Some(t) => t.prune_hook_events(retention_days).await,
            None => Ok(()),
        }
    }

    /// Nothing to compact in an LMDB environment.
    pub(crate) async fn optimize(_project_id: &str) -> Result<()> {
        Ok(())
    }
}

pub(crate) mod stats_events {
    use anyhow::Result;

    use super::{db_dir_for, readable, writable_for, writable_if_exists};
    use crate::telemetry::collector::EventRow;

    pub(crate) async fn append(project_id: &str, events: &[EventRow]) -> Result<()> {
        if events.is_empty() {
            return Ok(());
        }
        writable_for(project_id)
            .await?
            .append_stats_events(events)
            .await
    }

    /// The newest `cap` rows; none (never an error) when they cannot be
    /// read, as on Lance.
    pub(crate) async fn load_recent(project_id: &str, cap: usize) -> Result<Vec<EventRow>> {
        let Ok(dir) = db_dir_for(project_id) else {
            return Ok(Vec::new());
        };
        match readable(&dir).await {
            Ok(Some(t)) => t.load_recent_stats(cap).await,
            _ => Ok(Vec::new()),
        }
    }

    pub(crate) async fn prune_older_than(project_id: &str, retention_days: u64) -> Result<()> {
        match writable_if_exists(&db_dir_for(project_id)?).await? {
            Some(t) => t.prune_stats_events(retention_days).await,
            None => Ok(()),
        }
    }

    /// Nothing to compact in an LMDB environment.
    pub(crate) async fn optimize_table(_project_id: &str) -> Result<()> {
        Ok(())
    }
}

pub(crate) mod daemon_metrics {
    use std::path::Path;

    use anyhow::Result;

    use super::{readable, writable};
    use crate::telemetry::daemon_metrics::{MetricsSnapshot, PersistedMetrics};

    /// `dir` is the global store's `lancedb/` folder, as on Lance.
    pub(crate) async fn persist_at(
        dir: &Path,
        pid: u32,
        uptime_secs: u64,
        snap: MetricsSnapshot,
    ) -> Result<()> {
        writable(&super::super::db_dir_beside(dir))
            .await?
            .persist_metrics(pid, uptime_secs, snap)
            .await
    }

    /// The newest snapshot; with none here, the one an older binary left in
    /// the LanceDB folder `dir` (a daemon of this build seeds its totals
    /// from it, even before the global store's import has run).
    pub(crate) async fn load_latest_at(dir: &Path) -> Result<Option<PersistedMetrics>> {
        let here = match readable(&super::super::db_dir_beside(dir)).await? {
            Some(t) => t.load_latest_metrics().await?,
            None => None,
        };
        if here.is_some() || !dir.join("daemon_metrics.lance").is_dir() {
            return Ok(here);
        }
        crate::backend::lance::telemetry::daemon_metrics::load_latest_at(dir).await
    }
}
