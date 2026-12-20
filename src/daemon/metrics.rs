//! Daemon request counters.
//!
//! The live counters are atomics in the daemon process. Their persistence
//! (a `daemon_metrics` table in the global store, so totals survive
//! restarts and `engramdb stats --daemon` works with no daemon running) is
//! in [`engram_storage::telemetry::daemon_metrics`].

use std::sync::atomic::{AtomicU64, Ordering};

pub use crate::storage::telemetry::daemon_metrics::{
    load_latest, persist, MetricsSnapshot, PersistedMetrics,
};

/// Live per-op request counters. Seeded from the last persisted snapshot at
/// daemon startup so totals are cumulative across daemon restarts.
#[derive(Debug, Default)]
pub struct Counters {
    embed: AtomicU64,
    classify: AtomicU64,
    rerank: AtomicU64,
    meta: AtomicU64,
    status: AtomicU64,
    title: AtomicU64,
}

impl Counters {
    /// Build counters pre-loaded with a persisted baseline so totals continue
    /// across restarts.
    pub fn seeded(base: MetricsSnapshot) -> Self {
        Self {
            embed: AtomicU64::new(base.embed),
            classify: AtomicU64::new(base.classify),
            rerank: AtomicU64::new(base.rerank),
            meta: AtomicU64::new(base.meta),
            status: AtomicU64::new(base.status),
            title: AtomicU64::new(base.title),
        }
    }

    pub fn incr_embed(&self) {
        self.embed.fetch_add(1, Ordering::Relaxed);
    }
    pub fn incr_classify(&self) {
        self.classify.fetch_add(1, Ordering::Relaxed);
    }
    pub fn incr_rerank(&self) {
        self.rerank.fetch_add(1, Ordering::Relaxed);
    }
    pub fn incr_meta(&self) {
        self.meta.fetch_add(1, Ordering::Relaxed);
    }
    pub fn incr_status(&self) {
        self.status.fetch_add(1, Ordering::Relaxed);
    }
    pub fn incr_title(&self) {
        self.title.fetch_add(1, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> MetricsSnapshot {
        MetricsSnapshot {
            embed: self.embed.load(Ordering::Relaxed),
            classify: self.classify.load(Ordering::Relaxed),
            rerank: self.rerank.load(Ordering::Relaxed),
            meta: self.meta.load(Ordering::Relaxed),
            status: self.status.load(Ordering::Relaxed),
            title: self.title.load(Ordering::Relaxed),
        }
    }
}
