//! Daemon request metrics, persisted to the global store's LanceDB
//! directory.
//!
//! Counters are cumulative across daemon restarts: at startup the daemon
//! seeds its in-memory counters from the most recent persisted snapshot,
//! and it appends a fresh snapshot row periodically and on graceful
//! shutdown. The data lives in a
//! `daemon_metrics` table inside the *global* store's LanceDB directory, so
//! `engramdb stats --daemon` can report figures even when no daemon is
//! running.

#[cfg(not(feature = "store-lmdb"))]
use crate::backend::lance::telemetry::daemon_metrics::{load_latest_at, persist_at};
#[cfg(feature = "store-lmdb")]
use crate::backend::lmdb::telemetry_api::daemon_metrics::{load_latest_at, persist_at};
use crate::paths::global_lancedb_dir;

/// A point-in-time view of the cumulative counters.
#[derive(Debug, Clone, Copy, Default)]
pub struct MetricsSnapshot {
    pub embed: u64,
    pub classify: u64,
    pub rerank: u64,
    pub meta: u64,
    pub status: u64,
    pub title: u64,
}

impl MetricsSnapshot {
    pub fn total(&self) -> u64 {
        self.embed + self.classify + self.rerank + self.meta + self.status + self.title
    }
}

/// Append one cumulative snapshot row. Best-effort — failures are logged, not
/// fatal (the daemon must keep serving even if the metrics store is unwritable).
pub async fn persist(pid: u32, uptime_secs: u64, snap: MetricsSnapshot) {
    let dir = match global_lancedb_dir() {
        Ok(d) => d,
        Err(e) => {
            tracing::warn!("daemon metrics persist failed: {e}");
            return;
        }
    };
    if let Err(e) = persist_at(&dir, pid, uptime_secs, snap).await {
        tracing::warn!("daemon metrics persist failed: {e}");
    }
}

/// The most recent persisted snapshot, if any rows exist.
#[derive(Debug, Clone, Copy)]
pub struct PersistedMetrics {
    pub snapshot: MetricsSnapshot,
    pub uptime_secs: u64,
    pub ts_micros: i64,
}

/// Read the newest persisted snapshot. Returns `None` (never errors out to the
/// caller) when the table is absent or unreadable — used both to seed a fresh
/// daemon and to answer `stats --daemon` when no daemon is running.
pub async fn load_latest() -> Option<PersistedMetrics> {
    let dir = global_lancedb_dir().ok()?;
    match load_latest_at(&dir).await {
        Ok(v) => v,
        Err(e) => {
            tracing::debug!("daemon metrics load failed: {e}");
            None
        }
    }
}
