//! One device's sync cycle with the server (plan §6.9–§6.11).
//!
//! For each store the device replicates ([`super::stores::local_keys`]):
//!
//! 1. **Scan.** External changes (an editor, `git checkout`) become ops
//!    (`ops::sync_apply::scan_external`), so every local edit is in the log
//!    before anything is sent or replaced.
//! 2. **Push.** This device's unacknowledged ops (`OpLog::unacked_local`),
//!    in HLC order, in batches of at most [`MAX_PUSH_OPS`]. After each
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
use crate::storage::{MemoryStore, OpenMode, RegistryBackend};
use engram_types::sync::StoreKey;
use engram_types::sync_wire::{Hello, MAX_PUSH_OPS};
use engram_types::GlobalConfig;
use serde::Serialize;

use super::client::{CallError, RemoteClient};

/// Ops per pull request.
const PULL_PAGE: usize = 1000;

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

/// A device's sync with one server.
pub struct DeviceSync {
    client: RemoteClient,
    global: GlobalConfig,
    registry: Arc<dyn RegistryBackend>,
    cache: ProviderCache,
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
        let device = crate::storage::oplog::load_or_create_device_id(
            &crate::storage::oplog::device_id_path()?,
        )?;
        let hello = self
            .client
            .hello(&Hello {
                device: Some(device),
                label: self.global.sync.device_label.clone(),
                version: Some(env!("CARGO_PKG_VERSION").to_string()),
                stores: keys.clone(),
                extra: Default::default(),
            })
            .await?;
        let mut report = CycleReport {
            server: self.client.url().to_string(),
            server_version: hello.server_version.clone(),
            stores: Vec::new(),
        };
        for key in keys {
            let head = hello.heads.get(&key).copied();
            let epoch = hello.epochs.get(&key).cloned();
            let mut r = StoreReport::new(key.clone());
            if let Err(e) = self.sync_store(&key, head, epoch, &mut r).await {
                r.error = Some(format!("{e:#}"));
            }
            report.stores.push(r);
        }
        Ok(report)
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
        let engine = super::stores::engine_for(store.clone(), &self.cache).await;

        let (scan, _embeds) = crate::ops::sync_apply::scan_external(&engine).await?;
        r.scanned = scan.changed.len();
        r.pushed += self.push_unacked(key, &log).await?;

        let cursors = log.cursors()?;
        let same_epoch = match (&cursors.pulled_epoch, &epoch) {
            (Some(mine), Some(theirs)) => mine == theirs,
            // Never pulled: any epoch is fine.
            (None, _) => true,
            // The server has no feed for the store (any more).
            (Some(_), None) => cursors.pulled_seq.unwrap_or(0) == 0,
        };
        let mut after = cursors.pulled_seq.unwrap_or(0);
        if !same_epoch {
            after = self.rebootstrap(key, &store, &engine, &log, r).await?;
        } else if head.is_some_and(|h| h == after) || (head.is_none() && after == 0) {
            log.update_cursors(|c| c.last_pull_ms = Some(now_ms()))?;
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
            let ops: Vec<_> = page
                .ops
                .into_iter()
                .map(|s| s.op)
                .filter(|op| op.device() != log.device())
                .collect();
            r.pulled += ops.len();
            if !ops.is_empty() {
                let (outcome, _embeds) =
                    crate::ops::sync_apply::apply_remote(&engine, &ops).await?;
                r.changed += outcome.written.len() + outcome.deleted.len();
            }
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
        Ok(())
    }

    /// Push every unacknowledged local op of the store; the count pushed.
    async fn push_unacked(&self, key: &StoreKey, log: &OpLog) -> anyhow::Result<usize> {
        let l = log.clone();
        let unacked = tokio::task::spawn_blocking(move || l.unacked_local()).await??;
        let mut pushed = 0;
        for batch in unacked.chunks(MAX_PUSH_OPS) {
            self.client.push(key, batch).await?;
            let last = batch
                .iter()
                .map(|op| op.hlc)
                .max()
                .expect("a batch is not empty");
            log.mark_acked(last)?;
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
        let epoch = snap.epoch;
        log.update_cursors(|c| {
            c.pulled_seq = Some(snap.seq);
            c.pulled_epoch = epoch;
        })?;
        r.pushed += self.push_unacked(key, log).await?;
        Ok(snap.seq)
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Every replicated store's sync state, read from the op logs only (no
/// network, no store opened).
pub async fn status(
    registry: &dyn RegistryBackend,
    global: &GlobalConfig,
) -> anyhow::Result<Vec<StoreStatus>> {
    let keys = super::stores::local_keys(registry).await?;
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
                    error: None,
                };
                let Some(id) = super::stores::project_id_of(&key) else {
                    return s;
                };
                let mut read = || -> crate::storage::Result<()> {
                    let Some(sync) = crate::storage::store::sync::open_for(&id, &global)? else {
                        return Ok(());
                    };
                    s.enabled = true;
                    let log = sync.log();
                    s.pending = log.unacked_local()?.len();
                    let c = log.cursors()?;
                    s.pulled_seq = c.pulled_seq;
                    s.pulled_epoch = c.pulled_epoch;
                    s.last_push_ms = c.last_push_ms;
                    s.last_pull_ms = c.last_pull_ms;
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
