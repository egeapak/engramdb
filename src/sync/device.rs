//! One device's sync cycle with the server (plan §6.9–§6.11).
//!
//! For each store the device replicates ([`super::stores::local_keys`]):
//!
//! 1. **Scan.** External changes (an editor, `git checkout`) become ops
//!    (`ops::sync_apply::scan_external`), so every local edit is in the log
//!    before anything is sent or replaced.
//! 2. **Push.** This device's unacknowledged ops (`OpLog::unacked_local`),
//!    in HLC order, in batches of at most [`MAX_PUSH_OPS`] ops and about 4 MiB. After each
//!    acknowledged batch the acknowledged mark moves to its newest op.
//! 3. **Pull.** When the server's head or epoch differs from the cursor,
//!    the ops after the cursor, page by page, applied
//!    (`ops::sync_apply::apply_remote`: files, index, background embeds)
//!    before the cursor moves. A crash between leaves the cursor behind;
//!    the next pull applies the same ops again, which changes nothing.
//! 4. **Re-bootstrap** when the server answers 410 `snapshot_required` (the
//!    cursor is below its floor or past its head) or its epoch is not the
//!    cursor's: the log becomes the server's snapshot plus this device's
//!    unacknowledged ops (`MemoryStore::rebootstrap_remote`), the files
//!    follow, the unacknowledged ops are pushed again, and the pull goes on
//!    from the snapshot's sequence. No unacknowledged local op is lost.
//!
//! A store that fails is reported and the next store goes on.

use std::sync::Arc;

use crate::ops::ProviderCache;
use crate::retrieval::RetrievalEngine;
use crate::storage::oplog::OpLog;
use crate::storage::store::sync::AbsentMemory;
use crate::storage::{MemoryStore, OpenMode, RegistryBackend};
use engram_types::sync::{Op, OpId, StoreKey};
use engram_types::sync_wire::{Hello, HelloReply, MAX_PUSH_OPS};
use engram_types::GlobalConfig;
use serde::Serialize;
use std::collections::HashSet;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use super::client::{CallError, RemoteClient};

/// Ops per pull request.
const PULL_PAGE: usize = 1000;

/// Bytes of serialized ops per push, well under the server's default body
/// limit (`server.max_sync_body_bytes`, 64 MiB). A batch the server still
/// refuses as too large is halved.
const PUSH_BATCH_BYTES: usize = 4 * 1024 * 1024;

/// Split ops into push batches of at most [`MAX_PUSH_OPS`] ops and about
/// [`PUSH_BATCH_BYTES`] bytes (an op larger than that goes alone).
fn batches(ops: Vec<Op>) -> Vec<Vec<Op>> {
    let mut out: Vec<Vec<Op>> = Vec::new();
    let mut size = 0;
    for op in ops {
        let n = serde_json::to_vec(&op).map(|v| v.len()).unwrap_or(0);
        let start_new = match out.last() {
            None => true,
            Some(b) => b.len() >= MAX_PUSH_OPS || size + n > PUSH_BATCH_BYTES,
        };
        if start_new {
            out.push(Vec::new());
            size = 0;
        }
        size += n;
        out.last_mut().expect("just pushed").push(op);
    }
    out
}

/// What one cycle did to one store.
#[derive(Debug, Clone, Serialize)]
pub struct StoreReport {
    pub store: StoreKey,
    /// External changes the scan turned into ops.
    pub scanned: usize,
    /// Ops pushed (acknowledged by the server).
    pub pushed: usize,
    /// Ops pulled from the server.
    pub pulled: usize,
    /// Memories whose files the pull or a re-bootstrap wrote or removed.
    pub changed: usize,
    /// Whether the store was re-bootstrapped from the server's snapshot.
    pub rebootstrapped: bool,
    /// Why the store did not sync, when it did not.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl StoreReport {
    fn new(store: StoreKey) -> Self {
        Self {
            store,
            scanned: 0,
            pushed: 0,
            pulled: 0,
            changed: 0,
            rebootstrapped: false,
            error: None,
        }
    }
}

/// What one cycle did.
#[derive(Debug, Default, Clone, Serialize)]
pub struct CycleReport {
    pub server: String,
    pub server_version: String,
    pub stores: Vec<StoreReport>,
}

impl CycleReport {
    /// Whether any store failed.
    pub fn failed(&self) -> bool {
        self.stores.iter().any(|s| s.error.is_some())
    }
}

/// What a one-store push or pull did (plan D11).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum QuickSync {
    /// Sync is off for this store or this machine.
    Off,
    /// Done; `ops` moved.
    Synced { ops: usize },
    /// Not done now: the next sync (the daemon's loop, or `engramdb sync`)
    /// does it.
    Queued { reason: String },
    /// The server could not be reached, or refused.
    Offline { reason: String },
}

impl QuickSync {
    fn busy() -> Self {
        Self::Queued {
            reason: "another sync of this store is running".into(),
        }
    }

    /// One line for a person: `synced`, `queued (…)` or `not synced (…)`;
    /// `None` when sync is off.
    pub fn describe(&self) -> Option<String> {
        match self {
            Self::Off => None,
            Self::Synced { .. } => Some("synced".into()),
            Self::Queued { reason } => Some(format!("queued ({reason})")),
            Self::Offline { reason } => Some(format!("not synced ({reason})")),
        }
    }
}

/// How long a handoff save waits for its push (plan D11).
pub const PUSH_LIMIT: Duration = Duration::from_secs(2);
/// How long a handoff load waits for its pull (plan D11).
pub const PULL_LIMIT: Duration = Duration::from_secs(1);

/// The device sync for a one-store push or pull, when this machine syncs.
async fn quick_device() -> Option<DeviceSync> {
    let global = crate::storage::config::load_global_config_or_default().await;
    if !super::agent::sync_active(&global) {
        return None;
    }
    let client = match RemoteClient::from_config(&global.remote) {
        Ok(c) => c,
        Err(e) => {
            tracing::warn!("sync: {e:#}");
            return None;
        }
    };
    let registry: Arc<dyn RegistryBackend> = match crate::storage::FileRegistry::global() {
        Ok(r) => Arc::new(r),
        Err(e) => {
            tracing::warn!("sync: the registry did not open: {e}");
            return None;
        }
    };
    // Neither a push nor a pull with the caller's engine loads a model.
    Some(DeviceSync::new(
        client,
        global,
        registry,
        ProviderCache::new(),
    ))
}

fn timed_out(limit: Duration) -> QuickSync {
    QuickSync::Queued {
        reason: format!(
            "the server did not answer within {} s; the next sync sends it",
            limit.as_secs()
        ),
    }
}

/// Push `store` now, within `limit` ([`DeviceSync::push_store`]). `Off`
/// when this machine or this store does not sync.
pub async fn push_store_now(store: &MemoryStore, limit: Duration) -> QuickSync {
    if store.sync().is_none() {
        return QuickSync::Off;
    }
    let Some(device) = quick_device().await else {
        return QuickSync::Off;
    };
    tokio::time::timeout(limit, device.push_store(store))
        .await
        .unwrap_or_else(|_| timed_out(limit))
}

/// Pull `store` now ([`DeviceSync::pull_store`]): `limit` bounds the
/// waits on the server, `engine` is built only when there is something to
/// apply. `Off` when this machine or this store does not sync.
pub async fn pull_store_now<F, Fut>(store: &MemoryStore, engine: F, limit: Duration) -> QuickSync
where
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = anyhow::Result<RetrievalEngine>>,
{
    if store.sync().is_none() {
        return QuickSync::Off;
    }
    let Some(device) = quick_device().await else {
        return QuickSync::Off;
    };
    device.pull_store(store, engine, limit).await
}

/// A device's sync with one server.
pub struct DeviceSync {
    client: RemoteClient,
    global: GlobalConfig,
    registry: Arc<dyn RegistryBackend>,
    cache: ProviderCache,
}

/// Stores this process already scanned in full (process-wide: the daemon's
/// loop builds a `DeviceSync` per cycle).
static FULL_SCANNED: Mutex<Option<HashSet<StoreKey>>> = Mutex::new(None);

/// When this process last compacted each store's log (process-wide, like
/// [`FULL_SCANNED`]).
static LAST_COMPACTED: Mutex<Option<std::collections::HashMap<StoreKey, Instant>>> =
    Mutex::new(None);

/// How often a device compacts a store's log. Compaction folds only
/// segments older than `[sync] keep_ops_days`, so an hour is plenty; a pass
/// with nothing old reads only the segment list.
const COMPACT_EVERY: Duration = Duration::from_secs(3600);

/// Compact the store's log once per [`COMPACT_EVERY`] in this process, after
/// a cycle of the store succeeded (the caller holds the store's sync lock).
/// The device's log keeps its unsent ops through compaction
/// (`keep_unacked_local`). A failure is logged: the log only grows.
async fn compact_when_due(key: &StoreKey, log: &OpLog) {
    {
        let mut last = LAST_COMPACTED.lock().unwrap_or_else(|e| e.into_inner());
        let last = last.get_or_insert_with(Default::default);
        if last.get(key).is_some_and(|t| t.elapsed() < COMPACT_EVERY) {
            return;
        }
        last.insert(key.clone(), Instant::now());
    }
    let l = log.clone();
    match tokio::task::spawn_blocking(move || l.compact()).await {
        Ok(Ok(r)) if r.folded_ops > 0 || r.dropped_telemetry_segments > 0 => tracing::info!(
            "sync: compacted {key}: {} ops folded, {} unsent carried, {} telemetry segments dropped",
            r.folded_ops,
            r.carried_unacked,
            r.dropped_telemetry_segments
        ),
        Ok(Ok(_)) => {}
        Ok(Err(e)) => tracing::warn!("sync: compacting {key} failed: {e}"),
        Err(e) => tracing::warn!("sync: compacting {key} failed: {e}"),
    }
}

/// Make the next scan of every store a full one (sync was turned back on
/// in a long-lived process).
pub fn reset_full_scans() {
    *FULL_SCANNED.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

impl DeviceSync {
    /// Sync with `client`'s server under `global`'s `[sync]` settings,
    /// applying with `cache`'s models.
    pub fn new(
        client: RemoteClient,
        global: GlobalConfig,
        registry: Arc<dyn RegistryBackend>,
        cache: ProviderCache,
    ) -> Self {
        Self {
            client,
            global,
            registry,
            cache,
        }
    }

    /// One cycle over every store this device replicates, or only `only`.
    pub async fn cycle(&self, only: Option<&[StoreKey]>) -> anyhow::Result<CycleReport> {
        let mut keys = super::stores::local_keys(self.registry.as_ref()).await?;
        if let Some(only) = only {
            keys.retain(|k| only.contains(k));
        }
        let hello = self.hello(keys.clone()).await?;
        let mut report = CycleReport {
            server: self.client.url().to_string(),
            server_version: hello.server_version.clone(),
            stores: Vec::new(),
        };
        let global_key = keys.contains(&StoreKey::global());
        for key in keys {
            let head = hello.heads.get(&key).copied();
            let epoch = hello.epochs.get(&key).cloned();
            let mut r = StoreReport::new(key.clone());
            if let Err(e) = self.sync_store(&key, head, epoch, &mut r).await {
                r.error = Some(format!("{e:#}"));
            }
            report.stores.push(r);
        }
        self.after_cycle(&report, global_key).await;
        Ok(report)
    }

    /// Say hello for `keys`, and refuse a server that lacks a required
    /// feature.
    async fn hello(&self, keys: Vec<StoreKey>) -> anyhow::Result<HelloReply> {
        let device = crate::storage::oplog::load_or_create_device_id(
            &crate::storage::oplog::device_id_path()?,
        )?;
        let hello = self
            .client
            .hello(&Hello {
                device: Some(device),
                label: self.global.sync.device_label.clone(),
                version: Some(env!("CARGO_PKG_VERSION").to_string()),
                stores: keys,
                features: crate::types::sync_wire::own_features(),
                extra: Default::default(),
            })
            .await?;
        // A server without a required feature would turn this device's
        // memories of a type it does not know into deletes for everyone.
        let missing = crate::types::sync_wire::missing_features(&hello.features);
        if !missing.is_empty() {
            anyhow::bail!(
                "the server at {} runs engramdb {}, which lacks {}; upgrade the server \
                 before syncing",
                self.client.url(),
                hello.server_version,
                missing.join(", ")
            );
        }
        Ok(hello)
    }

    /// The registry step after a cycle's stores.
    async fn after_cycle(&self, report: &CycleReport, global_key: bool) {
        // Registry facts (§7.6) ride the global store's log. Local facts the
        // fold has no record for are recorded only after the global store
        // was pulled in this cycle, so a device that joins late cannot undo
        // a newer record with a stale fact (the next push carries them), and
        // then the registry follows the fold.
        let global_ok = report
            .stores
            .iter()
            .any(|r| r.store == StoreKey::global() && r.error.is_none());
        if global_key && global_ok {
            if let Err(e) =
                crate::storage::registry_sync::export_missing(self.registry.as_ref()).await
            {
                tracing::warn!("sync: registry facts not recorded ({e})");
            }
            if let Err(e) = crate::storage::registry_sync::import(self.registry.as_ref()).await {
                tracing::warn!("sync: registry facts not applied ({e})");
            }
        }
    }

    /// Push one store's unacknowledged ops: no scan, no pull (plan D11, for
    /// a handoff save). A store whose sync lock is held (the daemon's loop
    /// or a `sync` is on it) is left to that sync: `Queued`.
    pub async fn push_store(&self, store: &MemoryStore) -> QuickSync {
        match self.push_store_inner(store).await {
            Ok(q) => q,
            Err(e) => QuickSync::Offline {
                reason: format!("{e:#}"),
            },
        }
    }

    async fn push_store_inner(&self, store: &MemoryStore) -> anyhow::Result<QuickSync> {
        let Some(sync) = store.sync().cloned() else {
            return Ok(QuickSync::Off);
        };
        let key = crate::storage::store::sync::store_key(&store.project_id)?;
        let log = sync.log().clone();
        let l = log.clone();
        let Some(_sync_lock) = tokio::task::spawn_blocking(move || l.try_sync_lock()).await??
        else {
            return Ok(QuickSync::busy());
        };
        // Before the store's first full sync, the memories found on disk are
        // recorded at their `updated_at` only while nothing was pushed yet
        // (`acked_local` unset). A quick push acknowledges ops and ends that,
        // so the first full scan would then give every older local copy a
        // fresh clock and revert newer edits from other devices (SS-5). The
        // handoff's ops wait for that full sync, as a quick pull does.
        let cursors = log.cursors()?;
        if cursors.pulled_seq.is_none() && cursors.last_pull_ms.is_none() {
            return Ok(QuickSync::Queued {
                reason: "this store has not had its first sync; run `engramdb sync`".into(),
            });
        }
        self.hello(vec![key.clone()]).await?;
        let pushed = self.push_unacked(&key, &log).await?;
        Ok(QuickSync::Synced { ops: pushed })
    }

    /// Pull one store's new ops and apply them (plan D11, for a handoff
    /// load): the cheap external-change scan first, as a cycle does, so a
    /// local edit is in the log before anything is applied; no push.
    ///
    /// `limit` bounds only the waits on the server: once a page has arrived
    /// it is applied and the cursor moved without a deadline, because an
    /// apply cut short leaves ops folded whose files were never written,
    /// and applying them again changes nothing. `engine` is built only
    /// when there is something to pull. A store never pulled before, or one
    /// the server reset, is left to a full `sync`.
    pub async fn pull_store<F, Fut>(
        &self,
        store: &MemoryStore,
        engine: F,
        limit: Duration,
    ) -> QuickSync
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = anyhow::Result<RetrievalEngine>>,
    {
        match self.pull_store_inner(store, engine, limit).await {
            Ok(q) => q,
            Err(e) => QuickSync::Offline {
                reason: format!("{e:#}"),
            },
        }
    }

    async fn pull_store_inner<F, Fut>(
        &self,
        store: &MemoryStore,
        engine: F,
        limit: Duration,
    ) -> anyhow::Result<QuickSync>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = anyhow::Result<RetrievalEngine>>,
    {
        let deadline = tokio::time::Instant::now() + limit;
        let slow = || QuickSync::Offline {
            reason: format!(
                "the server did not answer within {} s; this is the local copy",
                limit.as_secs()
            ),
        };
        let Some(sync) = store.sync().cloned() else {
            return Ok(QuickSync::Off);
        };
        let key = crate::storage::store::sync::store_key(&store.project_id)?;
        let log = sync.log().clone();
        let l = log.clone();
        let Some(_sync_lock) = tokio::task::spawn_blocking(move || l.try_sync_lock()).await??
        else {
            return Ok(QuickSync::busy());
        };
        let cursors = log.cursors()?;
        // A full cycle first scans every file into the log; before one has
        // finished, applying over local files could lose an unlogged edit.
        // (A cycle with nothing to pull records only `last_pull_ms`.)
        if cursors.pulled_seq.is_none() && cursors.last_pull_ms.is_none() {
            return Ok(QuickSync::Queued {
                reason: "this store has not had its first sync; run `engramdb sync`".into(),
            });
        }
        let mut after = cursors.pulled_seq.unwrap_or(0);
        let Ok(hello) = tokio::time::timeout_at(deadline, self.hello(vec![key.clone()])).await
        else {
            return Ok(slow());
        };
        let hello = hello?;
        let reset = || QuickSync::Queued {
            reason: "the server's copy of this store was reset; run `engramdb sync`".into(),
        };
        if let (Some(mine), Some(theirs)) = (&cursors.pulled_epoch, hello.epochs.get(&key)) {
            if mine != theirs {
                return Ok(reset());
            }
        }
        if hello.heads.get(&key).copied().unwrap_or(0) == after {
            log.update_cursors(|c| c.last_pull_ms = Some(now_ms()))?;
            return Ok(QuickSync::Synced { ops: 0 });
        }
        let engine = engine().await?;
        // Local edits become ops before anything is applied over them.
        crate::ops::sync_apply::scan_external(&engine).await?;
        let mut pulled = 0;
        loop {
            let page =
                match tokio::time::timeout_at(deadline, self.client.pull(&key, after, PULL_PAGE))
                    .await
                {
                    Err(_) if pulled == 0 => return Ok(slow()),
                    // Some pages are in: what is here is applied, the rest
                    // comes with the next sync.
                    Err(_) => break,
                    Ok(Ok(page)) => page,
                    Ok(Err(CallError::SnapshotRequired { .. })) => return Ok(reset()),
                    Ok(Err(e)) => return Err(e.into()),
                };
            let known = log.cursors()?.pulled_epoch;
            if let (Some(known), Some(got)) = (&known, &page.epoch) {
                if known != got && after > 0 {
                    return Ok(reset());
                }
            }
            if page.more && page.ops.is_empty() {
                anyhow::bail!("the server said more ops follow {after} but sent none");
            }
            let ops: Vec<_> = page.ops.into_iter().map(|s| s.op).collect();
            pulled += ops.len();
            self.apply_page(&engine, &ops).await?;
            let next = page.next.max(after);
            let page_epoch = page.epoch.clone();
            log.update_cursors(|c| {
                c.pulled_seq = Some(next);
                if page_epoch.is_some() {
                    c.pulled_epoch = page_epoch;
                }
                c.last_pull_ms = Some(now_ms());
            })?;
            after = next;
            if !page.more {
                break;
            }
        }
        Ok(QuickSync::Synced { ops: pulled })
    }

    async fn sync_store(
        &self,
        key: &StoreKey,
        head: Option<u64>,
        epoch: Option<String>,
        r: &mut StoreReport,
    ) -> anyhow::Result<()> {
        let Some(target) = super::stores::target_for(key, self.registry.as_ref()).await? else {
            anyhow::bail!("this device does not have the store");
        };
        let store = MemoryStore::open_target(&target, OpenMode::ReadWrite).await?;
        let Some(sync) = store.sync().cloned() else {
            // `[sync]` turns this store off here: nothing to send or take.
            return Ok(());
        };
        let log = sync.log().clone();
        // One cycle of a store at a time on this machine (a foreground
        // `sync` and the daemon's loop): two would race the cursor, and one
        // could apply old-epoch pages after the other re-bootstrapped.
        let l = log.clone();
        let Some(_sync_lock) = tokio::task::spawn_blocking(move || l.try_sync_lock()).await??
        else {
            anyhow::bail!("another sync of this store is running");
        };
        let engine = super::stores::engine_for(store.clone(), &self.cache).await;

        // The first scan of a store in this process compares every file
        // with the fold: an edit made while sync was off refreshed its index
        // row but wrote no op, and the cheap scan would miss it.
        // A store is marked only after its full scan succeeded, so a failed
        // one is tried again next cycle.
        let full = !FULL_SCANNED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|set| set.contains(key));
        let (scan, _embeds) = if full {
            let done = crate::ops::sync_apply::scan_external_full(&engine).await?;
            FULL_SCANNED
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_or_insert_with(HashSet::new)
                .insert(key.clone());
            done
        } else {
            crate::ops::sync_apply::scan_external(&engine).await?
        };
        r.scanned = scan.changed.len();
        let (pid, dir) = (store.project_id.clone(), store.project_dir.clone());
        let announced = tokio::task::spawn_blocking(move || {
            crate::storage::transcript_sync::announce_quiet(&pid, &dir, chrono::Utc::now())
        });
        if let Err(e) = announced.await? {
            tracing::warn!("{key}: held-back transcript copies were not announced: {e}");
        }
        r.pushed += self.push_unacked(key, &log).await?;

        let cursors = log.cursors()?;
        let same_epoch = match (&cursors.pulled_epoch, &epoch) {
            (Some(mine), Some(theirs)) => mine == theirs,
            // Never pulled: any epoch is fine.
            (None, _) => true,
            // The server names no feed for the store. That may be passing
            // (its feed did not open): pull anyway, and a store the server
            // really lost answers 410.
            (Some(_), None) => true,
        };
        let mut after = cursors.pulled_seq.unwrap_or(0);
        if !same_epoch {
            after = self.rebootstrap(key, &store, &engine, &log, r).await?;
        } else if r.pushed == 0 && (head == Some(after) || (head.is_none() && after == 0)) {
            // `head` was read before the push; after a push the server's head
            // moved by our own ops, so pull them back to keep the cursor current.
            log.update_cursors(|c| c.last_pull_ms = Some(now_ms()))?;
            compact_when_due(key, &log).await;
            return Ok(());
        }
        loop {
            let page = match self.client.pull(key, after, PULL_PAGE).await {
                Ok(page) => page,
                Err(CallError::SnapshotRequired { .. }) => {
                    after = self.rebootstrap(key, &store, &engine, &log, r).await?;
                    continue;
                }
                Err(e) => return Err(e.into()),
            };
            let known = log.cursors()?.pulled_epoch;
            if let (Some(known), Some(got)) = (&known, &page.epoch) {
                if known != got && after > 0 {
                    after = self.rebootstrap(key, &store, &engine, &log, r).await?;
                    continue;
                }
            }
            if page.more && page.ops.is_empty() {
                anyhow::bail!("the server said more ops follow {after} but sent none");
            }
            // This device's own ops are applied too: the fold dedupes by op
            // id, and a restored data dir or a copied device id can leave
            // ops with this device's id on the server that this log lacks.
            let ops: Vec<_> = page.ops.into_iter().map(|s| s.op).collect();
            r.pulled += ops.len();
            r.changed += self.apply_page(&engine, &ops).await?;
            let next = page.next.max(after);
            let page_epoch = page.epoch.clone();
            log.update_cursors(|c| {
                c.pulled_seq = Some(next);
                if page_epoch.is_some() {
                    c.pulled_epoch = page_epoch;
                }
                c.last_pull_ms = Some(now_ms());
            })?;
            after = next;
            if !page.more {
                break;
            }
        }
        compact_when_due(key, &log).await;
        Ok(())
    }

    /// Apply one pulled page and, with eager transcript fetching, fetch the
    /// copies it announces; the number of memories written or removed.
    async fn apply_page(&self, engine: &RetrievalEngine, ops: &[Op]) -> anyhow::Result<usize> {
        if ops.is_empty() {
            return Ok(0);
        }
        let (outcome, _embeds) = crate::ops::sync_apply::apply_remote(engine, ops).await?;
        if self
            .global
            .sync
            .transcripts_fetch_for(crate::storage::config::security_profile())
            == engram_types::settings::TranscriptsFetch::Eager
            && self.global.sync.transcripts
        {
            super::blobs::fetch_announced(&self.client, engine.store(), ops).await;
        }
        Ok(outcome.written.len() + outcome.deleted.len())
    }

    /// Push every unacknowledged local op of the store; the count pushed.
    async fn push_unacked(&self, key: &StoreKey, log: &OpLog) -> anyhow::Result<usize> {
        let l = log.clone();
        let unacked = tokio::task::spawn_blocking(move || l.unacked_local()).await??;
        // An op no replica accepts (a memory id that is not a file name on
        // every system, from a log written before ops were checked) is
        // never sent: it is dropped, loudly, and acknowledged with the
        // ops around it, so the push does not stop on it forever.
        let (unacked, refused): (Vec<Op>, Vec<Op>) = unacked
            .into_iter()
            .partition(|op| op.validate_received().is_ok());
        let mut dropped: HashSet<OpId> = HashSet::new();
        for op in &refused {
            tracing::warn!(
                "sync: op {} of {key} is not sent and never will be: {}",
                op.id,
                op.validate_received().err().unwrap_or_default()
            );
            dropped.insert(op.id);
        }
        if unacked.is_empty() && !dropped.is_empty() {
            let (l, ids) = (log.clone(), dropped.clone());
            tokio::task::spawn_blocking(move || l.ack_pushed(&ids)).await??;
        }
        let mut pushed = 0;
        let mut batches: std::collections::VecDeque<Vec<Op>> = batches(unacked).into();
        while let Some(mut batch) = batches.pop_front() {
            // A copy's bytes reach the server before its record does.
            super::blobs::upload_for(&self.client, key, &batch, log.device()).await?;
            match self.client.push(key, &batch).await {
                Ok(_) => {}
                // The server refuses one op (a newer server's stricter
                // check): drop that op with a warning and push the rest,
                // rather than retry the same batch forever.
                Err(CallError::Server {
                    status: 400,
                    code,
                    message,
                }) if code == "invalid_op" => {
                    let refused =
                        refused_op_id(&message).filter(|id| batch.iter().any(|op| op.id == *id));
                    let Some(id) = refused else {
                        anyhow::bail!("the server refused an op of {key}: {message}");
                    };
                    let (gone, mem) = drop_refused(&mut batch, &mut batches, id);
                    match &mem {
                        Some(mem) => tracing::warn!(
                            "sync: the server refused op {id} of {key} ({message}); it and \
                             every other unsent change to memory {mem} ({} op(s)) are \
                             dropped: this device's copy of memory {mem} now differs from \
                             the server's",
                            gone.len()
                        ),
                        None => tracing::warn!(
                            "sync: the server refused op {id} of {key} ({message}); it is \
                             dropped and stays on this device only"
                        ),
                    }
                    dropped.extend(gone);
                    if batch.is_empty() {
                        let (l, ids) = (log.clone(), dropped.clone());
                        tokio::task::spawn_blocking(move || l.ack_pushed(&ids)).await??;
                    } else {
                        batches.push_front(batch);
                    }
                    continue;
                }
                // Too large for the server's body limit: halve it.
                Err(CallError::Server { status: 413, .. }) if batch.len() > 1 => {
                    let mut first = batch;
                    let second = first.split_off(first.len() / 2);
                    batches.push_front(second);
                    batches.push_front(first);
                    continue;
                }
                Err(e) => return Err(e.into()),
            }
            // Dropped ops ride every acknowledgement: the mark moves only
            // over a run of acknowledged ops.
            let ids: HashSet<OpId> = batch
                .iter()
                .map(|op| op.id)
                .chain(dropped.iter().copied())
                .collect();
            let l = log.clone();
            tokio::task::spawn_blocking(move || l.ack_pushed(&ids)).await??;
            pushed += batch.len();
        }
        if pushed > 0 {
            log.update_cursors(|c| c.last_push_ms = Some(now_ms()))?;
        }
        Ok(pushed)
    }

    /// Replace the store's state by the server's snapshot plus this
    /// device's unacknowledged ops, push those ops again, and return the
    /// sequence to pull after.
    async fn rebootstrap(
        &self,
        key: &StoreKey,
        store: &MemoryStore,
        engine: &RetrievalEngine,
        log: &OpLog,
        r: &mut StoreReport,
    ) -> anyhow::Result<u64> {
        if r.rebootstrapped {
            anyhow::bail!("the server asked for a second re-bootstrap in one cycle");
        }
        r.rebootstrapped = true;
        tracing::info!("sync: re-bootstrapping {key} from the server's snapshot");
        let snap = self.client.snapshot(key).await?;
        let (outcome, _unacked) = store.rebootstrap_remote(snap.snapshot, snap.seq).await?;
        r.changed += outcome.written.len() + outcome.deleted.len();
        engine.spawn_embed_applied(outcome.written);
        crate::ops::sync_apply::apply_all_summaries(engine).await;
        let epoch = snap.epoch;
        log.update_cursors(|c| {
            c.pulled_seq = Some(snap.seq);
            c.pulled_epoch = epoch;
        })?;
        r.pushed += self.push_unacked(key, log).await?;
        Ok(snap.seq)
    }
}

/// Take the op `id` out of `batch` and the batches still to push, with
/// every other op of the same memory (sent alone, the rest would build a
/// different memory on the server than here). Returns the ids taken and
/// the memory, if the op is a memory's. Ops of other memories stay.
fn drop_refused(
    batch: &mut Vec<Op>,
    rest: &mut std::collections::VecDeque<Vec<Op>>,
    id: OpId,
) -> (Vec<OpId>, Option<String>) {
    let mem = batch
        .iter()
        .find(|op| op.id == id)
        .and_then(|op| op.body.mem().map(str::to_string));
    let mut gone = Vec::new();
    let mut take = |b: &mut Vec<Op>| {
        b.retain(|op| {
            let hit = op.id == id || (mem.is_some() && op.body.mem() == mem.as_deref());
            if hit {
                gone.push(op.id);
            }
            !hit
        });
    };
    take(batch);
    for b in rest.iter_mut() {
        take(b);
    }
    rest.retain(|b| !b.is_empty());
    (gone, mem)
}

/// The op a 400 `invalid_op` names: its message starts `op <id>:`.
fn refused_op_id(message: &str) -> Option<OpId> {
    message
        .strip_prefix("op ")?
        .split(':')
        .next()?
        .trim()
        .parse()
        .ok()
}

/// How one store compares with the server (`sync verify`).
#[derive(Debug, Clone, Serialize)]
pub struct VerifyReport {
    pub store: StoreKey,
    /// Whether the local fold equals the server's.
    pub same: bool,
    /// Memories this device has and the server does not.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub only_here: Vec<String>,
    /// Memories the server has and this device does not.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub only_server: Vec<String>,
    /// Memories both have, with different state.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub differ: Vec<String>,
    /// Why the store could not be compared, when it could not.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl DeviceSync {
    /// Replicate a project this machine has no checkout of into
    /// `<data>/hosted/<id>` (`sync attach-project`): check the server holds
    /// it, create the hosted store (`hosted/` 0700), and sync that store.
    pub async fn attach_project(&self, id: &str) -> anyhow::Result<CycleReport> {
        let key = StoreKey::project(id).map_err(|e| anyhow::anyhow!("{id}: {e}"))?;
        if !super::stores::is_valid_key(&key) {
            anyhow::bail!("{id} is not a project id (16 hex characters)");
        }
        let heads = self.client.heads().await?;
        if !heads.heads.contains_key(&key) {
            anyhow::bail!("{} holds no project {id}", self.client.url());
        }
        super::stores::open_or_create(&key, self.registry.as_ref()).await?;
        self.cycle(Some(std::slice::from_ref(&key))).await
    }

    /// Sync, then compare each store's fold with the server's snapshot.
    /// A store whose server feed moved between the two reads is reported
    /// as an error (run the check again), never as a difference.
    pub async fn verify(
        &self,
        only: Option<&[StoreKey]>,
    ) -> anyhow::Result<(CycleReport, Vec<VerifyReport>)> {
        let cycle = self.cycle(only).await?;
        let mut out = Vec::new();
        for s in &cycle.stores {
            let mut v = VerifyReport {
                store: s.store.clone(),
                same: false,
                only_here: Vec::new(),
                only_server: Vec::new(),
                differ: Vec::new(),
                error: None,
            };
            if let Some(e) = &s.error {
                v.error = Some(format!("did not sync: {e}"));
            } else {
                match self.compare(&s.store, &mut v).await {
                    // Sync is off for the store here: nothing to compare.
                    Ok(false) => continue,
                    Ok(true) => {}
                    Err(e) => v.error = Some(format!("{e:#}")),
                }
            }
            out.push(v);
        }
        Ok((cycle, out))
    }

    /// Fill `v`; `false` when sync is off for the store on this device.
    async fn compare(&self, key: &StoreKey, v: &mut VerifyReport) -> anyhow::Result<bool> {
        let Some(target) = super::stores::target_for(key, self.registry.as_ref()).await? else {
            anyhow::bail!("this device does not have the store");
        };
        let store = MemoryStore::open_target(&target, OpenMode::ReadWrite).await?;
        let Some(sync) = store.sync().cloned() else {
            return Ok(false);
        };
        let log = sync.log().clone();
        let snap = self.client.snapshot(key).await?;
        let l = log.clone();
        let (mine, cursors) = tokio::task::spawn_blocking(move || -> crate::storage::Result<_> {
            Ok((l.fold()?, l.cursors()?))
        })
        .await??;
        // A store never pulled (an empty feed) has no cursor and no epoch.
        let epoch_moved = matches!(
            (&cursors.pulled_epoch, &snap.epoch),
            (Some(mine), Some(theirs)) if mine != theirs
        );
        if cursors.pulled_seq.unwrap_or(0) != snap.seq || epoch_moved {
            anyhow::bail!(
                "the server's feed moved during the check (here {}, server {}); run it again",
                cursors.pulled_seq.unwrap_or(0),
                snap.seq
            );
        }
        if !log.unacked_local()?.is_empty() {
            anyhow::bail!("this device wrote during the check; run it again");
        }
        let theirs = snap.snapshot.state;
        for (id, m) in &mine.memories {
            match theirs.memories.get(id) {
                None => v.only_here.push(id.clone()),
                Some(t) if t != m => v.differ.push(id.clone()),
                Some(_) => {}
            }
        }
        for id in theirs.memories.keys() {
            if !mine.memories.contains_key(id) {
                v.only_server.push(id.clone());
            }
        }
        v.same = v.only_here.is_empty() && v.only_server.is_empty() && v.differ.is_empty();
        Ok(true)
    }
}

/// One store's sync state on this device (`sync status`).
#[derive(Debug, Clone, Serialize)]
pub struct StoreStatus {
    pub store: StoreKey,
    /// Whether `[sync]` turns this store on here.
    pub enabled: bool,
    /// Local ops not acknowledged by the server yet.
    pub pending: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pulled_seq: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pulled_epoch: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_push_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_pull_ms: Option<u64>,
    /// How many memories are live in sync and have no file in this checkout:
    /// git took the file away, so no delete was sent.
    #[serde(skip_serializing_if = "is_zero")]
    pub absent: usize,
    /// The first [`ABSENT_LISTED`] of them.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub absent_memories: Vec<AbsentMemory>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// How many absent memories `sync status` and `doctor` name.
pub const ABSENT_LISTED: usize = 10;

fn is_zero(n: &usize) -> bool {
    *n == 0
}

/// The id of the project store in `dir` when sync is on for it but the
/// project is not in the registry: such a checkout does not sync until it
/// is registered (`init`, or a session start). `None` otherwise, and for
/// the project's hosted copy, which needs no entry. Reads the registry and
/// computes the id (which may ask git for the remote); writes nothing.
pub async fn unregistered_store(
    registry: &dyn RegistryBackend,
    dir: &std::path::Path,
    global: &GlobalConfig,
) -> Option<String> {
    use crate::storage::paths;
    if !paths::project_dir(dir).is_dir() {
        return None;
    }
    let id = crate::storage::project_id::compute_project_id(dir);
    crate::storage::store::sync::sync_options(&id, global)?;
    let here = dir.canonicalize().ok();
    if paths::hosted_project_dir(&id)
        .ok()
        .and_then(|h| h.canonicalize().ok())
        .is_some_and(|h| Some(h) == here)
    {
        return None;
    }
    let reg = registry.load().await.ok()?;
    (!reg.projects.iter().any(|e| e.project_id == id)).then_some(id)
}

/// Every replicated store's sync state, read from the op logs only (no
/// network, no store opened, no log created).
pub async fn status(
    registry: &dyn RegistryBackend,
    global: &GlobalConfig,
) -> anyhow::Result<Vec<StoreStatus>> {
    let keys = super::stores::local_keys(registry).await?;
    let projects = registry.load().await?.projects;
    let global = global.clone();
    Ok(tokio::task::spawn_blocking(move || {
        keys.into_iter()
            .map(|key| {
                let mut s = StoreStatus {
                    store: key.clone(),
                    enabled: false,
                    pending: 0,
                    pulled_seq: None,
                    pulled_epoch: None,
                    last_push_ms: None,
                    last_pull_ms: None,
                    absent: 0,
                    absent_memories: Vec::new(),
                    error: None,
                };
                let Some(id) = super::stores::project_id_of(&key) else {
                    return s;
                };
                let mut read = || -> crate::storage::Result<()> {
                    if crate::storage::store::sync::sync_options(&id, &global).is_none() {
                        return Ok(());
                    }
                    s.enabled = true;
                    // A store that never had a log has nothing to report, and
                    // status creates nothing.
                    if !crate::storage::oplog::oplog_dir(&key)?.is_dir() {
                        return Ok(());
                    }
                    let Some(sync) = crate::storage::store::sync::open_for(&id, &global)? else {
                        return Ok(());
                    };
                    let log = sync.log();
                    s.pending = log.unacked_local()?.len();
                    let c = log.cursors()?;
                    s.pulled_seq = c.pulled_seq;
                    s.pulled_epoch = c.pulled_epoch;
                    s.last_push_ms = c.last_push_ms;
                    s.last_pull_ms = c.last_pull_ms;
                    // Only a project has a git checkout that can lose files.
                    if key.as_str().starts_with("p:") {
                        let dir = projects
                            .iter()
                            .filter(|e| e.project_id == id)
                            .map(|e| std::path::PathBuf::from(&e.project_path))
                            .find(|p| crate::storage::paths::project_dir(p).is_dir());
                        let dir = match dir {
                            Some(dir) => dir,
                            None => crate::storage::paths::hosted_project_dir(&id)?,
                        };
                        let mut absent = sync.absent_memories(&dir, &id)?;
                        s.absent = absent.len();
                        absent.truncate(ABSENT_LISTED);
                        s.absent_memories = absent;
                    }
                    Ok(())
                };
                if let Err(e) = read() {
                    s.error = Some(e.to_string());
                }
                s
            })
            .collect()
    })
    .await?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use engram_types::sync::{DeviceId, Hlc, OpBody};

    /// `sync status` names a store in the current directory that sync
    /// would cover but that is not registered (so does not sync), and says
    /// nothing once it is registered or when sync is off.
    #[tokio::test]
    async fn an_unregistered_store_here_is_named() {
        use crate::storage::{InMemoryRegistry, MemoryStore, RegistryBackend};
        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path().join("app");
        std::fs::create_dir_all(&dir).unwrap();
        let id = MemoryStore::init(&dir, &InMemoryRegistry::new())
            .await
            .unwrap()
            .project_id
            .clone();
        let mut on = GlobalConfig::default();
        on.sync.enabled = Some(true);
        let empty = InMemoryRegistry::new();
        assert_eq!(
            unregistered_store(&empty, &dir, &on).await.as_deref(),
            Some(id.as_str())
        );
        assert_eq!(
            unregistered_store(&empty, &dir, &GlobalConfig::default()).await,
            None
        );
        let registered = InMemoryRegistry::new();
        registered.update(&dir, &id).await.unwrap();
        assert_eq!(unregistered_store(&registered, &dir, &on).await, None);
        assert_eq!(
            unregistered_store(&empty, tmp.path(), &on).await,
            None,
            "no store here"
        );
    }

    #[test]
    fn the_op_a_refused_push_names_is_read_from_the_message() {
        let id = op(1, 1).id;
        assert_eq!(
            refused_op_id(&format!("op {id}: memory id \"con\" cannot name a file")),
            Some(id)
        );
        assert_eq!(refused_op_id("something else"), None);
    }

    /// A refused op takes every unsent op of its memory with it, from this
    /// batch and the ones still to push; other memories' ops stay.
    #[test]
    fn a_refused_op_drops_every_unsent_op_of_its_memory() {
        let set = |n: u64, mem: &str| {
            Op::new(
                Hlc::new(1_700_000_000_000 + n, 0, DeviceId([1; 8])),
                StoreKey::global(),
                OpBody::Set {
                    mem: mem.into(),
                    field: "summary".into(),
                    val: serde_json::json!(n),
                },
            )
        };
        let mut batch = vec![set(1, "a"), set(2, "b"), set(3, "a")];
        let mut rest: std::collections::VecDeque<Vec<Op>> =
            vec![vec![set(4, "a")], vec![set(5, "b"), set(6, "a")]].into();
        let refused = batch[0].id;
        let (gone, mem) = drop_refused(&mut batch, &mut rest, refused);
        assert_eq!(mem.as_deref(), Some("a"));
        assert_eq!(gone.len(), 4);
        assert!(gone.contains(&refused));
        let left: Vec<&str> = batch
            .iter()
            .chain(rest.iter().flatten())
            .filter_map(|op| op.body.mem())
            .collect();
        assert_eq!(left, ["b", "b"]);
        assert_eq!(rest.len(), 1, "an emptied batch is not pushed");
    }

    fn op(n: u64, bytes: usize) -> Op {
        Op::new(
            Hlc::new(1_700_000_000_000 + n, 0, DeviceId([1; 8])),
            StoreKey::global(),
            OpBody::Set {
                mem: format!("m{n}"),
                field: "content".into(),
                val: serde_json::json!("x".repeat(bytes)),
            },
        )
    }

    #[test]
    fn push_batches_are_capped_by_count_and_bytes() {
        let small: Vec<Op> = (0..2500).map(|n| op(n, 10)).collect();
        let sizes: Vec<usize> = batches(small).iter().map(Vec::len).collect();
        assert_eq!(sizes, vec![1000, 1000, 500]);

        let big: Vec<Op> = (0..5).map(|n| op(n, PUSH_BATCH_BYTES / 2)).collect();
        let sizes: Vec<usize> = batches(big).iter().map(Vec::len).collect();
        assert_eq!(sizes, vec![1, 1, 1, 1, 1]);

        let huge = vec![op(0, PUSH_BATCH_BYTES * 2), op(1, 10)];
        assert_eq!(batches(huge).len(), 2);
        assert!(batches(Vec::new()).is_empty());
    }
}
