//! The `/sync/v1` routes (server plan §6.9): devices push the ops they made
//! and pull every other replica's.
//!
//! | Route | Does |
//! |---|---|
//! | `POST /sync/v1/hello` | Records the device; answers the server's version and every store's head and epoch. |
//! | `GET /sync/v1/heads` | Every store's head and epoch: one small request answers "did anything change?". |
//! | `POST /sync/v1/stores/{store}/ops` | Applies the ops the server does not hold yet, then numbers them. Retries are safe. |
//! | `GET /sync/v1/stores/{store}/ops?after=&limit=` | The ops after a sequence, or 410 `snapshot_required` below the floor or past the head. |
//! | `GET /sync/v1/stores/{store}/snapshot` | The store's folded state, the sequence it stands for and the epoch. |
//!
//! # How a store's ops reach the feed
//!
//! Each store has a [`Feed`] next to its op log: the ops in the order the
//! server took them, numbered. Three things add to it:
//!
//! - **A push.** The new ops are applied first (`ops::sync_apply`: the log,
//!   the files, the index, then background embeds with no follow-ups), and
//!   only then numbered. A crash between the two leaves them unacknowledged,
//!   and the device pushes them again.
//! - **The server's own writes** (`/mcp`, maintenance). They are in the
//!   server's op log as local ops; the hub moves the ones it has not fed yet
//!   (`OpLog::unacked_local`, then `mark_acked`) before it answers a heads,
//!   pull or snapshot request for that store. This process is told of its
//!   own appends ([`engramdb::storage::oplog::subscribe_local_appends`]).
//! - **Reconciliation** at each maintenance pass ([`SyncHub::compact`]):
//!   every op in the log that the feed does not hold is numbered. That
//!   covers a write by another process on the server machine (a CLI),
//!   and an op an earlier failure left applied but unnumbered.
//!
//! An op the feed dropped by its retention but the log still keeps (an op
//! that arrived long after it was made) is numbered again by the
//! reconciliation. A device that already holds it ignores it (the fold is
//! idempotent); declared.
//!
//! # Epochs
//!
//! A feed has a random epoch, made when it is first created. A device keeps
//! the epoch with its cursor; a different epoch (the server's data was
//! deleted or restored from a backup) means its cursor is meaningless, and
//! it re-bootstraps from the snapshot. A cursor past the head is answered
//! with 410 for the same reason.
//!
//! Pushes to one store are serialized. Requests for different stores run in
//! parallel. Feed reads and writes run on the blocking pool.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use axum::body::Bytes;
use axum::extract::{Path, RawQuery, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use engram_mcp::server::NetworkState;
use engramdb::ops::ProviderCache;
use engramdb::storage::oplog::feed::{Feed, Pulled};
use engramdb::storage::oplog::{self, DeviceRecord, OpLog, OplogOptions, Snapshot};
use engramdb::types::sync::{DeviceId, Family, Op, StoreKey};
use engramdb::types::sync_wire::{
    Heads, Hello, HelloReply, PullReply, PushBatch, PushReply, SeqOp, SyncError,
    DEFAULT_PULL_LIMIT, MAX_PULL_LIMIT, MAX_PUSH_OPS, SNAPSHOT_REQUIRED,
};

/// One store's log and feed on the server.
struct HubStore {
    key: StoreKey,
    log: OpLog,
    feed: Arc<Mutex<Feed>>,
    epoch: String,
    /// Devices take this numbering's state as it is (a restore to a point
    /// in time, [`Feed::follows`]): its snapshots say `follow: true`.
    follow: bool,
    /// The feed's head, readable without its lock.
    head: AtomicU64,
    /// Pushes, feeding and snapshots of this store, one at a time.
    serial: tokio::sync::Mutex<()>,
    /// The server may have local ops not fed yet. Starts set: a restart does
    /// not know what the last run fed.
    dirty: AtomicBool,
    /// The store this one was merged into as an alias (§5.3): from then on
    /// every request for it is served from that store. Read from the log's
    /// marker when the store is loaded; set under `serial`.
    merged_into: Mutex<Option<StoreKey>>,
}

impl HubStore {
    fn head(&self) -> u64 {
        self.head.load(Ordering::Acquire)
    }

    fn merged_into(&self) -> Option<StoreKey> {
        self.merged_into
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

/// The server side of sync: every store's feed, the apply path and the
/// device list.
pub struct SyncHub {
    state: Arc<NetworkState>,
    cache: ProviderCache,
    device: DeviceId,
    opts: OplogOptions,
    stores: tokio::sync::Mutex<HashMap<StoreKey, Arc<HubStore>>>,
    /// Loads of a store's feed, one at a time (the feed's lock is
    /// exclusive, so two loads of one store would fail one of them).
    loading: tokio::sync::Mutex<()>,
    /// Stores this process appended local ops to since the last request,
    /// filled by a background task from [`oplog::subscribe_local_appends`].
    pending: Arc<Mutex<HashSet<StoreKey>>>,
    /// The alias map (§5.3) and when it was read from the registry.
    /// Read under a plain lock that is never held across an await; one
    /// request at a time re-reads the registry (`refreshing`), the others
    /// use the map read last.
    aliases: std::sync::RwLock<(Option<std::time::Instant>, AliasMap)>,
    refreshing: tokio::sync::Mutex<()>,
    /// An import changed the registry: merge pending aliases. Cleared only
    /// by [`SyncHub::merge_pending_aliases`], set again when a merge fails.
    merge_pending: AtomicBool,
    /// Alias pairs whose merge failed: retried only by maintenance
    /// ([`SyncHub::merge_pending_aliases`] with `force`), not after every push.
    failed_merges: Mutex<HashSet<(StoreKey, StoreKey)>>,
    /// Alias merges, one at a time.
    merging: tokio::sync::Mutex<()>,
}

/// Project id → the project it is an alias of.
type AliasMap = Arc<BTreeMap<String, String>>;

/// How long the alias map read from the registry is used before it is
/// read again. An import by this process clears it at once.
const ALIAS_REFRESH: std::time::Duration = std::time::Duration::from_secs(2);

/// What [`SyncHub::push_ops`] did.
enum Pushed {
    Done(PushReply),
    /// The store was merged into this one; nothing was applied.
    Moved(StoreKey),
}

/// An error answer.
#[derive(Debug)]
pub struct SyncFailure {
    status: StatusCode,
    body: Box<SyncError>,
}

impl SyncFailure {
    fn new(status: StatusCode, code: &str, message: impl Into<String>) -> Self {
        Self {
            status,
            body: Box::new(SyncError {
                error: code.to_string(),
                message: message.into(),
                ..Default::default()
            }),
        }
    }

    fn bad_request(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "bad_request", message)
    }

    fn internal(e: impl std::fmt::Display) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, "internal", e.to_string())
    }

    fn snapshot_required(message: impl Into<String>, floor: u64) -> Self {
        let mut f = Self::new(StatusCode::GONE, SNAPSHOT_REQUIRED, message);
        f.body.floor = Some(floor);
        f
    }

    /// The error's message.
    pub fn message(&self) -> &str {
        &self.body.message
    }
}

impl IntoResponse for SyncFailure {
    fn into_response(self) -> Response {
        json_bytes(
            self.status,
            serde_json::to_vec(&*self.body).unwrap_or_default(),
        )
    }
}

fn json_bytes(status: StatusCode, body: Vec<u8>) -> Response {
    (status, [(header::CONTENT_TYPE, "application/json")], body).into_response()
}

fn json_ok<T: serde::Serialize>(value: &T) -> Result<Response, SyncFailure> {
    Ok(json_bytes(
        StatusCode::OK,
        serde_json::to_vec(value).map_err(SyncFailure::internal)?,
    ))
}

async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> engramdb::storage::Result<T> + Send + 'static,
) -> Result<T, SyncFailure> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(SyncFailure::internal)?
        .map_err(SyncFailure::internal)
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Append `ops` to the store's feed on the blocking pool and move the head.
async fn feed_append(s: &Arc<HubStore>, ops: Vec<Op>) -> Result<(), SyncFailure> {
    if ops.is_empty() {
        return Ok(());
    }
    let feed = s.feed.clone();
    let (r, head) = blocking(move || {
        let mut feed = feed.lock().unwrap_or_else(|e| e.into_inner());
        let r = feed.append(&ops).map(drop);
        // Also after a failure: the feed re-read its directory.
        Ok((r, feed.head()))
    })
    .await?;
    s.head.store(head, Ordering::Release);
    r.map_err(SyncFailure::internal)
}

impl SyncHub {
    /// The hub over `state`'s registry, with this process's models for the
    /// embeds an apply starts, and the op log settings of `[sync]`. Must be
    /// called inside a Tokio runtime.
    pub fn new(
        state: Arc<NetworkState>,
        cache: ProviderCache,
        sync: &engramdb::types::SyncConfig,
    ) -> anyhow::Result<Arc<Self>> {
        let device = oplog::load_or_create_device_id(&oplog::device_id_path()?)?;
        let pending = Arc::new(Mutex::new(HashSet::new()));
        let mut rx = oplog::subscribe_local_appends();
        let sink = Arc::downgrade(&pending);
        // Keeps the channel empty between requests; the set holds each
        // store once however many writes it had.
        tokio::spawn(async move {
            while let Some(key) = rx.recv().await {
                let Some(set) = sink.upgrade() else { break };
                set.lock().unwrap_or_else(|e| e.into_inner()).insert(key);
            }
        });
        Ok(Arc::new(Self {
            state,
            cache,
            device,
            opts: OplogOptions {
                segment_bytes: sync.segment_bytes,
                keep_ops_days: sync.keep_ops_days,
                keep_unacked_local: false,
            },
            stores: tokio::sync::Mutex::new(HashMap::new()),
            loading: tokio::sync::Mutex::new(()),
            pending,
            aliases: std::sync::RwLock::new((None, AliasMap::default())),
            refreshing: tokio::sync::Mutex::new(()),
            merge_pending: AtomicBool::new(true),
            failed_merges: Mutex::new(HashSet::new()),
            merging: tokio::sync::Mutex::new(()),
        }))
    }

    /// The server's device id.
    pub fn device(&self) -> DeviceId {
        self.device
    }

    /// Mark the stores this process appended local ops to.
    async fn drain_local(&self) {
        let keys: Vec<StoreKey> = {
            let mut set = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            set.drain().collect()
        };
        if keys.is_empty() {
            return;
        }
        let stores = self.stores.lock().await;
        for k in keys {
            if let Some(s) = stores.get(&k) {
                s.dirty.store(true, Ordering::Release);
            }
        }
    }

    /// The hub's handle on a store, loading its feed on first use. With
    /// `create` false, `None` for a store that has no op log on this server.
    async fn store(
        &self,
        key: &StoreKey,
        create: bool,
    ) -> Result<Option<Arc<HubStore>>, SyncFailure> {
        if let Some(s) = self.stores.lock().await.get(key) {
            return Ok(Some(s.clone()));
        }
        let _loading = self.loading.lock().await;
        if let Some(s) = self.stores.lock().await.get(key) {
            return Ok(Some(s.clone()));
        }
        let dir = oplog::oplog_dir(key).map_err(SyncFailure::internal)?;
        if !create && !dir.is_dir() {
            return Ok(None);
        }
        // Loaded without the map lock (it reads the kept segments), so
        // requests for stores already loaded are not held up.
        let (k, device, opts) = (key.clone(), self.device, self.opts.clone());
        let (log, feed, merged) = blocking(move || {
            let log = OpLog::open(&dir, k, device, opts.clone())?;
            let feed = Feed::open(&dir, opts.segment_bytes, opts.keep_ops_days)?;
            let merged = log.merged_into()?.and_then(|m| m.parse::<StoreKey>().ok());
            Ok((log, feed, merged))
        })
        .await?;
        let s = Arc::new(HubStore {
            key: key.clone(),
            log,
            epoch: feed.epoch().to_string(),
            follow: feed.follows(),
            head: AtomicU64::new(feed.head()),
            feed: Arc::new(Mutex::new(feed)),
            serial: tokio::sync::Mutex::new(()),
            dirty: AtomicBool::new(true),
            merged_into: Mutex::new(merged),
        });
        self.stores.lock().await.insert(key.clone(), s.clone());
        Ok(Some(s))
    }

    /// Feed the server's own local ops of `s` that are not in the feed yet.
    /// Caller holds `s.serial`.
    async fn feed_local(&self, s: &Arc<HubStore>) -> Result<(), SyncFailure> {
        if !s.dirty.swap(false, Ordering::AcqRel) {
            return Ok(());
        }
        let log = s.log.clone();
        let r = async {
            let ops = blocking(move || log.unacked_local()).await?;
            if ops.is_empty() {
                return Ok(());
            }
            let fed: std::collections::HashSet<_> = ops.iter().map(|op| op.id).collect();
            feed_append(s, ops).await?;
            let log = s.log.clone();
            // By id, not by the newest HLC: another process's write with an
            // older HLC, appended meanwhile, must not be marked fed.
            blocking(move || log.ack_pushed(&fed).map(drop)).await
        }
        .await;
        if r.is_err() {
            s.dirty.store(true, Ordering::Release);
        }
        r
    }

    /// Every store with an op log on this server.
    fn known_keys() -> anyhow::Result<Vec<StoreKey>> {
        let data = engramdb::storage::paths::global_data_dir()?;
        let mut keys = Vec::new();
        if data.join("global").join("oplog").is_dir() {
            keys.push(StoreKey::global());
        }
        for (sub, make) in [
            (
                "projects",
                StoreKey::project as fn(&str) -> Result<StoreKey, String>,
            ),
            ("groups", StoreKey::group),
        ] {
            let Ok(entries) = std::fs::read_dir(data.join(sub)) else {
                continue;
            };
            for e in entries.flatten() {
                let Some(name) = e.file_name().to_str().map(str::to_string) else {
                    continue;
                };
                if e.path().join("oplog").is_dir() {
                    if let Ok(k) = make(&name) {
                        if engramdb::sync::stores::is_valid_key(&k) {
                            keys.push(k);
                        }
                    }
                }
            }
        }
        keys.sort();
        Ok(keys)
    }

    /// Every store's head and epoch, after feeding the server's own new ops.
    pub async fn heads(&self) -> Result<Heads, SyncFailure> {
        self.drain_local().await;
        let keys = tokio::task::spawn_blocking(Self::known_keys)
            .await
            .map_err(SyncFailure::internal)?
            .map_err(SyncFailure::internal)?;
        let mut heads = Heads::default();
        let mut routed = Vec::new();
        let logged: HashSet<StoreKey> = keys.iter().cloned().collect();
        for key in keys {
            // One store whose feed will not open must not hide every other
            // store's head.
            let s = match self.store(&key, false).await {
                Ok(Some(s)) => s,
                Ok(None) => continue,
                Err(e) => {
                    tracing::warn!("sync: store {key} left out of the heads: {}", e.message());
                    continue;
                }
            };
            if s.dirty.load(Ordering::Acquire) {
                let _serial = s.serial.lock().await;
                if let Err(e) = self.feed_local(&s).await {
                    tracing::warn!("sync: feeding {key} failed: {}", e.message());
                }
            }
            if let Some(to) = s.merged_into() {
                routed.push((key, to));
                continue;
            }
            heads.heads.insert(key.clone(), s.head());
            heads.epochs.insert(key, s.epoch.clone());
        }
        // An alias with no log here is served from its target too.
        for (from, to) in self.refresh_aliases(false).await.iter() {
            if let (Ok(from), Ok(to)) = (StoreKey::project(from), StoreKey::project(to)) {
                // Only a project with no log here at all: one whose log did
                // not open is not merged, so it is not routed either.
                if !logged.contains(&from) {
                    routed.push((from, to));
                }
            }
        }
        // An alias is served from its target: same head, same epoch.
        for (from, to) in routed {
            if let (Some(h), Some(e)) = (heads.heads.get(&to), heads.epochs.get(&to)) {
                let (h, e) = (*h, e.clone());
                heads.heads.insert(from.clone(), h);
                heads.epochs.insert(from, e);
            }
        }
        Ok(heads)
    }

    /// The alias map, re-read from the registry when older than
    /// [`ALIAS_REFRESH`] by one request while the others use the map read
    /// last. A registry that will not load keeps that map.
    async fn refresh_aliases(&self, force: bool) -> AliasMap {
        let (fresh, map) = {
            let g = self.aliases.read().unwrap_or_else(|e| e.into_inner());
            (
                g.0.is_some_and(|t| t.elapsed() < ALIAS_REFRESH),
                g.1.clone(),
            )
        };
        if fresh && !force {
            return map;
        }
        let _refreshing = if force {
            self.refreshing.lock().await
        } else {
            match self.refreshing.try_lock() {
                Ok(g) => g,
                Err(_) => return map,
            }
        };
        match self.state.registry().load().await {
            Ok(reg) => {
                let map = Arc::new(reg.aliases);
                *self.aliases.write().unwrap_or_else(|e| e.into_inner()) =
                    (Some(std::time::Instant::now()), map.clone());
                map
            }
            Err(e) => {
                tracing::warn!("sync: the registry did not load; aliases as last read ({e})");
                map
            }
        }
    }

    /// The store a request for `key` is served from (§5.3). A store merged
    /// into another is served from it (the marker pins it, whatever the
    /// registry says later). A project with no log here that the registry
    /// names as an alias is served from its target. Anything else, an alias
    /// not merged yet included, is served from itself.
    async fn route(&self, key: &StoreKey) -> Result<StoreKey, SyncFailure> {
        let Some(id) = key.as_str().strip_prefix("p:") else {
            return Ok(key.clone());
        };
        if let Some(s) = self.store(key, false).await? {
            return Ok(s.merged_into().unwrap_or_else(|| key.clone()));
        }
        Ok(self
            .refresh_aliases(false)
            .await
            .get(id)
            .and_then(|to| StoreKey::project(to).ok())
            .unwrap_or_else(|| key.clone()))
    }

    /// Merge every alias whose project still has an unmerged log here
    /// ([`Self::merge_alias`]). `force` runs it even when no import asked
    /// for it (maintenance retries). A failure is warned and leaves the
    /// alias unserved until a later run merges it.
    pub async fn merge_pending_aliases(&self, force: bool) {
        if !self.merge_pending.swap(false, Ordering::AcqRel) && !force {
            return;
        }
        // A request dropped mid-merge (the client went away) must not lose
        // the merge: the flag goes back up unless the run finished.
        struct Rearm<'a>(&'a AtomicBool, bool);
        impl Drop for Rearm<'_> {
            fn drop(&mut self) {
                if !self.1 {
                    self.0.store(true, Ordering::Release);
                }
            }
        }
        let mut rearm = Rearm(&self.merge_pending, false);
        let _merging = self.merging.lock().await;
        let aliases = self.refresh_aliases(true).await;
        for (from, to) in aliases.iter() {
            let (Ok(from), Ok(to)) = (StoreKey::project(from), StoreKey::project(to)) else {
                continue;
            };
            let pair = (from.clone(), to.clone());
            let failed = |set: &Mutex<HashSet<_>>| {
                set.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .contains(&pair)
            };
            if !force && failed(&self.failed_merges) {
                continue;
            }
            let r = self.merge_alias(&from, &to).await;
            let mut set = self.failed_merges.lock().unwrap_or_else(|e| e.into_inner());
            match r {
                Ok(()) => {
                    set.remove(&pair);
                }
                Err(e) => {
                    set.insert(pair);
                    tracing::warn!(
                        "sync: merging {from} into {to} failed (retried at the next maintenance \
                         pass): {}",
                        e.message()
                    );
                }
            }
        }
        rearm.1 = true;
    }

    /// Fold what this server holds of `from` into `to`, then serve `from`
    /// from `to` (§5.3). Every live memory of `from` that `to` did not
    /// delete and does not hold under another create is pushed into `to`
    /// at the HLCs its parts carry ([`StoreState::recreate_ops_at`]: a newer
    /// write in `to` wins); every record field at its own `at`; the
    /// telemetry rows the log still keeps, with their ids. Memory ids are
    /// UUIDv7, so the two sets merge as a union. A memory's ops are never
    /// split across two pushes. `from.serial` is held throughout, so no
    /// push lands in `from` after its state was read; the marker
    /// `merged_into`, written last, switches the routing. `from`'s files
    /// and log stay, unserved. A run that failed is repeated whole: the
    /// same ops at the same HLCs change nothing.
    ///
    /// [`StoreState::recreate_ops_at`]: oplog::StoreState::recreate_ops_at
    async fn merge_alias(&self, from: &StoreKey, to: &StoreKey) -> Result<(), SyncFailure> {
        let Some(a) = self.store(from, false).await? else {
            return Ok(());
        };
        let _serial = a.serial.lock().await;
        if a.merged_into().is_none() {
            // The marker may be on disk from a run that was dropped before
            // it set the in-memory copy.
            let log = a.log.clone();
            let on_disk = blocking(move || log.merged_into()).await?;
            if let Some(t) = on_disk.and_then(|t| t.parse::<StoreKey>().ok()) {
                *a.merged_into.lock().unwrap_or_else(|e| e.into_inner()) = Some(t);
            }
        }
        match a.merged_into() {
            Some(t) if t == *to => return Ok(()),
            Some(t) => {
                tracing::warn!("sync: {from} was merged into {t}; the alias to {to} is ignored");
                return Ok(());
            }
            None => {}
        }
        if let Some(t) = self.store(to, false).await?.and_then(|b| b.merged_into()) {
            // A record stamped earlier than a merged alias of `to` (declared).
            tracing::warn!("sync: {to} was merged into {t}; the alias {from} → {to} is ignored");
            return Ok(());
        }
        self.feed_local(&a).await?;
        let log = a.log.clone();
        let (state, telemetry) = blocking(move || {
            let state = log.snapshot()?.state;
            let telemetry = log.read_family(Family::Telemetry)?.ops;
            Ok((state, telemetry))
        })
        .await?;
        let known = match self.store(to, false).await? {
            Some(b) => {
                let log = b.log.clone();
                Some(blocking(move || Ok(log.snapshot()?.state)).await?)
            }
            None => None,
        };
        // Ids derived from what each op says, so a repeated run sends the
        // very same ops and the feed numbers nothing twice.
        let stamp = |hlc, body| {
            let mut op = Op::new(hlc, to.clone(), body);
            op.id = engramdb::types::sync::OpId::nil();
            let bytes = serde_json::to_vec(&op).unwrap_or_default();
            op.id = oplog::derived_op_id(&[b"alias-merge", from.as_str().as_bytes(), &bytes]);
            op
        };
        let mut groups: Vec<Vec<Op>> = Vec::new();
        // A deletion is final everywhere: without it a device of `from`
        // that still holds the memory would push it back as new.
        for (id, hlc) in &state.deleted {
            if !known.as_ref().is_some_and(|k| k.deleted.contains_key(id)) {
                groups.push(vec![stamp(
                    *hlc,
                    engramdb::types::sync::OpBody::Delete { mem: id.clone() },
                )]);
            }
        }
        for (id, m) in state.live() {
            let skip = known.as_ref().is_some_and(|k| {
                k.deleted.contains_key(id)
                    || k.memories
                        .get(id)
                        .is_some_and(|t| t.exists() && t.created != m.created)
            });
            if skip {
                tracing::warn!(
                    "sync: memory {id} of {from} not merged: {to} deleted it or holds another copy"
                );
                continue;
            }
            groups.push(oplog::StoreState::recreate_ops_at(m, id, &stamp));
        }
        for (ns, records) in &state.records {
            for (key, r) in records {
                let record = |at, fields, remove| {
                    stamp(
                        at,
                        engramdb::types::sync::OpBody::Record {
                            ns: ns.clone(),
                            key: key.clone(),
                            at,
                            fields,
                            remove,
                        },
                    )
                };
                let mut group = Vec::new();
                if let Some(at) = r.removed {
                    group.push(record(at, Default::default(), true));
                }
                for (name, f) in &r.fields {
                    let mut fields = serde_json::Map::new();
                    fields.insert(name.clone(), f.val.clone());
                    group.push(record(f.at, fields, false));
                }
                groups.push(group);
            }
        }
        // Telemetry rows keep their op ids and HLCs: a device that already
        // sent them to `to` adds nothing.
        groups.extend(telemetry.into_iter().map(|mut op| {
            op.store = to.clone();
            vec![op]
        }));
        let count: usize = groups.iter().map(Vec::len).sum();
        let mut chunk: Vec<Op> = Vec::new();
        for group in groups {
            if !chunk.is_empty() && chunk.len() + group.len() > MAX_PUSH_OPS {
                self.push_into(to, std::mem::take(&mut chunk)).await?;
            }
            chunk.extend(group);
        }
        if !chunk.is_empty() {
            self.push_into(to, chunk).await?;
        }
        let (log, target) = (a.log.clone(), to.clone());
        blocking(move || log.set_merged_into(&target)).await?;
        *a.merged_into.lock().unwrap_or_else(|e| e.into_inner()) = Some(to.clone());
        tracing::info!("sync: merged {from} into {to} ({count} op(s)); {from} is now an alias");
        Ok(())
    }

    /// [`Self::push_ops`] into a store that must not itself be merged away.
    async fn push_into(&self, key: &StoreKey, ops: Vec<Op>) -> Result<PushReply, SyncFailure> {
        match self.push_ops(key, ops).await? {
            Pushed::Done(r) => Ok(r),
            Pushed::Moved(t) => Err(SyncFailure::internal(format!(
                "{key} was itself merged into {t}"
            ))),
        }
    }

    /// Record a device and answer with the heads.
    pub async fn hello(&self, hello: Hello) -> Result<HelloReply, SyncFailure> {
        // A device without a required feature would turn this server's
        // memories of a type it does not know into deletes: refuse it
        // before it records anything or pulls an op.
        let missing = engramdb::types::sync_wire::missing_features(&hello.features);
        if !missing.is_empty() {
            return Err(SyncFailure::new(
                StatusCode::CONFLICT,
                engramdb::types::sync_wire::UPGRADE_REQUIRED,
                format!(
                    "this device's engramdb ({}) lacks {}; upgrade it to the server's version ({})",
                    hello.version.as_deref().unwrap_or("unknown version"),
                    missing.join(", "),
                    env!("CARGO_PKG_VERSION"),
                ),
            ));
        }
        if let Some(device) = hello.device {
            // Client-chosen text kept in the devices file: bounded.
            let record = DeviceRecord {
                label: hello.label.as_deref().map(cap_text),
                version: hello.version.as_deref().map(cap_text),
                last_seen_ms: now_ms(),
                ..Default::default()
            };
            blocking(move || oplog::record_device(&oplog::devices_path()?, device, record)).await?;
        }
        let heads = self.heads().await?;
        Ok(HelloReply {
            server_version: env!("CARGO_PKG_VERSION").to_string(),
            op_format: engramdb::types::sync::OP_FORMAT_VERSION,
            server_device: Some(self.device),
            heads: heads.heads,
            epochs: heads.epochs,
            features: engramdb::types::sync_wire::own_features(),
            extra: Default::default(),
        })
    }

    /// Apply and number the ops of a push that the server does not hold.
    pub async fn push(&self, key: &StoreKey, batch: PushBatch) -> Result<PushReply, SyncFailure> {
        check_key(key)?;
        if batch.ops.len() > MAX_PUSH_OPS {
            return Err(SyncFailure::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "too_many_ops",
                format!("a push holds at most {MAX_PUSH_OPS} ops"),
            ));
        }
        if let Some(op) = batch.ops.iter().find(|op| op.store != *key) {
            return Err(SyncFailure::new(
                StatusCode::BAD_REQUEST,
                "store_mismatch",
                format!("op {} is for store {}, not {key}", op.id, op.store),
            ));
        }
        // Received ops reach file names and are kept forever: a memory id
        // that cannot name a file (`../x`), or an unbounded id or name, is
        // refused before anything is applied, naming the op.
        if let Some((op, e)) = batch
            .ops
            .iter()
            .find_map(|op| op.validate_received().err().map(|e| (op, e)))
        {
            return Err(SyncFailure::new(
                StatusCode::BAD_REQUEST,
                "invalid_op",
                format!("op {}: {e}", op.id),
            ));
        }
        // An alias's ops go to its target, keeping ids and HLCs. A push that
        // found its store merged away once it held the store's lock goes
        // round once more.
        let mut target = self.route(key).await?;
        let reply = loop {
            let mut ops = batch.ops.clone();
            if target != *key {
                for op in &mut ops {
                    op.store = target.clone();
                }
            }
            match self.push_ops(&target, ops).await? {
                Pushed::Done(r) => break r,
                Pushed::Moved(t) if t != target => target = t,
                Pushed::Moved(t) => {
                    return Err(SyncFailure::internal(format!(
                        "{target} is merged into {t}"
                    )))
                }
            }
        };
        // An import this push started (the global store, or a project new
        // here) may have brought an alias.
        self.merge_pending_aliases(false).await;
        Ok(reply)
    }

    /// Apply and number `ops` of store `key` (every op's store is `key`),
    /// or `Moved` when `key` was merged into another store (nothing done).
    async fn push_ops(&self, key: &StoreKey, ops: Vec<Op>) -> Result<Pushed, SyncFailure> {
        let acked = ops.iter().map(|op| op.id).collect();
        let mut seen = HashSet::new();
        let ops: Vec<Op> = ops.into_iter().filter(|op| seen.insert(op.id)).collect();
        // A store the server does not have yet: apply first, so a push that
        // fails leaves no feed behind. Applying is idempotent, so a
        // concurrent first push applying the same ops is harmless.
        let mut applied = false;
        let s = match self.store(key, false).await? {
            Some(s) => s,
            None if ops.is_empty() => {
                return Ok(Pushed::Done(PushReply {
                    acked,
                    new: 0,
                    head: 0,
                    extra: Default::default(),
                }))
            }
            None => {
                self.apply(key, &ops).await?;
                applied = true;
                let s = self
                    .store(key, true)
                    .await?
                    .ok_or_else(|| SyncFailure::internal("the store's op log did not open"))?;
                // A push that routed on an alias map read before the alias
                // arrived made a log the merge has to take in.
                let aliased = key.as_str().strip_prefix("p:").is_some_and(|id| {
                    self.aliases
                        .read()
                        .unwrap_or_else(|e| e.into_inner())
                        .1
                        .contains_key(id)
                });
                if aliased {
                    self.merge_pending.store(true, Ordering::Release);
                }
                s
            }
        };
        let _serial = s.serial.lock().await;
        if let Some(t) = s.merged_into() {
            return Ok(Pushed::Moved(t));
        }
        let feed = s.feed.clone();
        let new: Vec<Op> = blocking(move || {
            let feed = feed.lock().unwrap_or_else(|e| e.into_inner());
            Ok(ops
                .into_iter()
                .filter(|op| !feed.contains(&op.id))
                .collect())
        })
        .await?;
        let count = new.len();
        if !new.is_empty() {
            if !applied {
                self.apply(key, &new).await?;
            }
            feed_append(&s, new).await?;
        }
        self.drain_local().await;
        if let Err(e) = self.feed_local(&s).await {
            tracing::warn!("sync: feeding {key} failed: {}", e.message());
        }
        Ok(Pushed::Done(PushReply {
            acked,
            new: count,
            head: s.head(),
            extra: Default::default(),
        }))
    }

    /// Apply received ops to the store's files and index, and start the
    /// embeds of what changed (no proposals, challenges or usage events).
    async fn apply(&self, key: &StoreKey, ops: &[Op]) -> Result<(), SyncFailure> {
        // A project new to this server is registered by the open below; the
        // registry facts already received for it (its subscriptions) are
        // imported then.
        let is_new = engramdb::sync::stores::target_for(key, self.state.registry().as_ref())
            .await
            .map_err(SyncFailure::internal)?
            .is_none();
        let store = engramdb::sync::stores::open_or_create(key, self.state.registry().as_ref())
            .await
            .map_err(SyncFailure::internal)?;
        if store.sync().is_none() {
            return Err(SyncFailure::new(
                StatusCode::CONFLICT,
                "sync_off",
                format!("sync is off for store {key} on this server ([sync] settings)"),
            ));
        }
        // Before the apply: a removal takes the blob's name out of the fold.
        engramdb::sync::blobs::note_blobs(&store, ops).await;
        let engine = engramdb::sync::stores::engine_for(store.clone(), &self.cache).await;
        let (outcome, _embeds) = engramdb::ops::sync_apply::apply_remote(&engine, ops)
            .await
            .map_err(SyncFailure::internal)?;
        for m in &outcome.written {
            self.state.remember_store(&m.id, &store).await;
        }
        // Copies whose blob was uploaded become the server's own copies.
        engramdb::sync::blobs::materialize_from_blobs(&store, ops).await;
        // Registry facts (§7.6) ride the global store's log.
        if *key == StoreKey::global() || is_new {
            match engramdb::storage::registry_sync::import(self.state.registry().as_ref()).await {
                Ok(true) => self.merge_pending.store(true, Ordering::Release),
                Ok(false) => {}
                Err(e) => tracing::warn!("sync: registry facts not applied ({e})"),
            }
        }
        Ok(())
    }

    /// The ops after `after`.
    pub async fn pull(
        &self,
        key: &StoreKey,
        after: u64,
        limit: usize,
    ) -> Result<PullReply, SyncFailure> {
        check_key(key)?;
        // An alias reads its target's feed (another epoch, so a device that
        // pulled the alias before re-bootstraps), in the alias's name.
        let target = self.route(key).await?;
        let mut reply = self.pull_from(&target, after, limit).await?;
        if target != *key {
            for s in &mut reply.ops {
                s.op.store = key.clone();
            }
        }
        Ok(reply)
    }

    async fn pull_from(
        &self,
        key: &StoreKey,
        after: u64,
        limit: usize,
    ) -> Result<PullReply, SyncFailure> {
        self.drain_local().await;
        let Some(s) = self.store(key, false).await? else {
            if after > 0 {
                // The device pulled from a store this server no longer has.
                return Err(SyncFailure::snapshot_required(
                    format!("this server holds no ops for {key}; re-bootstrap from the snapshot"),
                    0,
                ));
            }
            return Ok(PullReply::default());
        };
        {
            let _serial = s.serial.lock().await;
            self.feed_local(&s).await?;
        }
        let feed = s.feed.clone();
        let (plan, head) = blocking(move || {
            let feed = feed.lock().unwrap_or_else(|e| e.into_inner());
            Ok((feed.pull_plan(after), feed.head()))
        })
        .await?;
        let plan = match plan {
            Ok(plan) => plan,
            Err(floor) => {
                return Err(SyncFailure::snapshot_required(
                    format!(
                        "ops after {after} are no longer kept (floor {floor}); \
                         re-bootstrap from the snapshot"
                    ),
                    floor,
                ))
            }
        };
        if after > head {
            // This server lost ops the device pulled (a restore from an
            // older backup): the device's cursor means nothing here.
            return Err(SyncFailure::snapshot_required(
                format!("cursor {after} is past this server's head {head}; re-bootstrap"),
                head,
            ));
        }
        let limit = limit.clamp(1, MAX_PULL_LIMIT);
        match blocking(move || plan.read(limit)).await? {
            Pulled::SnapshotRequired { floor } => Err(SyncFailure::snapshot_required(
                format!("ops after {after} are no longer kept (floor {floor})"),
                floor,
            )),
            Pulled::Ops { ops, more } => {
                let next = ops.last().map(|(s, _)| *s).unwrap_or(after);
                Ok(PullReply {
                    ops: ops.into_iter().map(|(seq, op)| SeqOp { seq, op }).collect(),
                    next,
                    head,
                    more,
                    epoch: Some(s.epoch.clone()),
                    extra: Default::default(),
                })
            }
        }
    }

    /// The store's fold and the sequence it covers, as response bytes (a
    /// snapshot can be tens of MB, so it is not built as a JSON value).
    pub async fn snapshot(&self, key: &StoreKey) -> Result<Vec<u8>, SyncFailure> {
        check_key(key)?;
        let target = self.route(key).await?;
        self.drain_local().await;
        let Some(s) = self.store(&target, false).await? else {
            let empty = Snapshot {
                v: oplog::SNAPSHOT_FORMAT_VERSION,
                store: key.clone(),
                cut: None,
                state: Default::default(),
                extra: Default::default(),
            };
            return snapshot_body(0, None, &empty);
        };
        let _serial = s.serial.lock().await;
        self.feed_local(&s).await?;
        // Every op the feed numbered is in the log already, so the fold
        // read after the head covers every sequence up to it.
        let seq = s.head();
        let log = s.log.clone();
        let mut snap = blocking(move || log.snapshot()).await?;
        // An alias's snapshot is its target's state, in the alias's name.
        snap.store = key.clone();
        if s.follow {
            snap.extra.insert(
                oplog::SNAPSHOT_FOLLOW_KEY.into(),
                serde_json::Value::Bool(true),
            );
        }
        snapshot_body(seq, Some(&s.epoch), &snap)
    }

    /// Feed the server's own ops and every other op of the log the feed
    /// does not hold, then compact the store's log and feed (maintenance).
    pub async fn compact(&self, key: &StoreKey) {
        if *key == StoreKey::global() {
            // Retries a merge that failed after the push that brought it.
            self.merge_pending_aliases(true).await;
        }
        let Ok(Some(s)) = self.store(key, false).await else {
            return;
        };
        let _serial = s.serial.lock().await;
        s.dirty.store(true, Ordering::Release);
        if let Err(e) = self.feed_local(&s).await {
            tracing::warn!("sync: feeding {key} failed: {}", e.message());
            return;
        }
        if let Err(e) = self.reconcile(&s).await {
            tracing::warn!("sync: reconciling {key} failed: {}", e.message());
        }
        let (log, feed) = (s.log.clone(), s.feed.clone());
        let r = blocking(move || {
            log.compact()?;
            let mut feed = feed.lock().unwrap_or_else(|e| e.into_inner());
            feed.compact()?;
            Ok(feed.head())
        })
        .await;
        match r {
            Ok(head) => s.head.store(head, Ordering::Release),
            Err(e) => tracing::warn!("sync: compacting {} failed: {}", s.key, e.message()),
        }
    }

    /// Number every op in the log the feed does not hold: a write by
    /// another process, or an op an earlier failure left unnumbered.
    /// Caller holds `s.serial`.
    async fn reconcile(&self, s: &Arc<HubStore>) -> Result<(), SyncFailure> {
        let (log, feed) = (s.log.clone(), s.feed.clone());
        let missing = blocking(move || {
            let mut ops = Vec::new();
            for family in Family::ALL {
                ops.extend(log.read_family(family)?.ops);
            }
            let feed = feed.lock().unwrap_or_else(|e| e.into_inner());
            let mut missing: Vec<Op> = ops
                .into_iter()
                .filter(|op| !feed.contains(&op.id))
                .collect();
            missing.sort_by(|a, b| a.hlc.cmp(&b.hlc).then(a.id.cmp(&b.id)));
            Ok(missing)
        })
        .await?;
        if !missing.is_empty() {
            tracing::info!(
                "sync: numbering {} op(s) of {} written outside this process",
                missing.len(),
                s.key
            );
        }
        feed_append(s, missing).await
    }
}

fn snapshot_body(seq: u64, epoch: Option<&str>, snap: &Snapshot) -> Result<Vec<u8>, SyncFailure> {
    let mut out = format!("{{\"seq\":{seq},").into_bytes();
    if let Some(epoch) = epoch {
        out.extend_from_slice(b"\"epoch\":");
        serde_json::to_writer(&mut out, epoch).map_err(SyncFailure::internal)?;
        out.push(b',');
    }
    out.extend_from_slice(b"\"snapshot\":");
    serde_json::to_writer(&mut out, snap).map_err(SyncFailure::internal)?;
    out.push(b'}');
    Ok(out)
}

/// A key that names no store this server could hold is the caller's
/// mistake, and must not create anything.
fn check_key(key: &StoreKey) -> Result<(), SyncFailure> {
    if engramdb::sync::stores::is_valid_key(key) {
        Ok(())
    } else {
        Err(SyncFailure::bad_request(format!(
            "store: {key} is not global, a canonical project id or a canonical group id"
        )))
    }
}

fn parse_key(raw: &str) -> Result<StoreKey, SyncFailure> {
    let key: StoreKey = raw
        .parse()
        .map_err(|e: String| SyncFailure::bad_request(format!("store: {e}")))?;
    check_key(&key)?;
    Ok(key)
}

fn parse_body<T: serde::de::DeserializeOwned>(body: &Bytes) -> Result<T, SyncFailure> {
    serde_json::from_slice(body).map_err(|e| SyncFailure::bad_request(format!("body: {e}")))
}

/// `after` and `limit` from a query string.
fn pull_params(query: Option<&str>) -> Result<(u64, usize), SyncFailure> {
    let mut after = 0;
    let mut limit = DEFAULT_PULL_LIMIT;
    for pair in query.unwrap_or("").split('&').filter(|p| !p.is_empty()) {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        match k {
            "after" => {
                after = v
                    .parse()
                    .map_err(|_| SyncFailure::bad_request("after must be a number"))?
            }
            "limit" => {
                limit = v
                    .parse()
                    .map_err(|_| SyncFailure::bad_request("limit must be a number"))?
            }
            _ => {}
        }
    }
    Ok((after, limit))
}

async fn hello(State(hub): State<Arc<SyncHub>>, body: Bytes) -> Result<Response, SyncFailure> {
    json_ok(&hub.hello(parse_body(&body)?).await?)
}

async fn heads(State(hub): State<Arc<SyncHub>>) -> Result<Response, SyncFailure> {
    json_ok(&hub.heads().await?)
}

async fn push(
    State(hub): State<Arc<SyncHub>>,
    Path(store): Path<String>,
    body: Bytes,
) -> Result<Response, SyncFailure> {
    let key = parse_key(&store)?;
    json_ok(&hub.push(&key, parse_body(&body)?).await?)
}

async fn pull(
    State(hub): State<Arc<SyncHub>>,
    Path(store): Path<String>,
    RawQuery(query): RawQuery,
) -> Result<Response, SyncFailure> {
    let key = parse_key(&store)?;
    let (after, limit) = pull_params(query.as_deref())?;
    json_ok(&hub.pull(&key, after, limit).await?)
}

async fn snapshot(
    State(hub): State<Arc<SyncHub>>,
    Path(store): Path<String>,
) -> Result<Response, SyncFailure> {
    let key = parse_key(&store)?;
    Ok(json_bytes(StatusCode::OK, hub.snapshot(&key).await?))
}

fn blob_name(raw: &str) -> Result<String, SyncFailure> {
    if engramdb::storage::transcript_sync::is_sha256(raw) {
        Ok(raw.to_string())
    } else {
        Err(SyncFailure::new(
            StatusCode::BAD_REQUEST,
            "bad_blob",
            "a blob is named by its lowercase hex SHA-256",
        ))
    }
}

/// Store a transcript copy's compressed bytes (§7.4). The bytes must hash
/// to the name; storing a blob the server holds changes nothing.
async fn put_blob(
    Path(sha): Path<String>,
    body: axum::body::Bytes,
) -> Result<Response, SyncFailure> {
    let sha = blob_name(&sha)?;
    let stored =
        tokio::task::spawn_blocking(move || engramdb::sync::blobs::store_blob(&sha, &body))
            .await
            .map_err(SyncFailure::internal)?
            .map_err(|e| {
                SyncFailure::new(StatusCode::UNPROCESSABLE_ENTITY, "bad_blob", e.to_string())
            })?;
    json_ok(&serde_json::json!({ "stored": stored }))
}

async fn get_blob(Path(sha): Path<String>) -> Result<Response, SyncFailure> {
    let sha = blob_name(&sha)?;
    let bytes = tokio::task::spawn_blocking(move || engramdb::sync::blobs::read_blob(&sha))
        .await
        .map_err(SyncFailure::internal)?
        .map_err(SyncFailure::internal)?;
    match bytes {
        Some(b) => Ok((
            StatusCode::OK,
            [(header::CONTENT_TYPE, "application/octet-stream")],
            b,
        )
            .into_response()),
        None => Err(SyncFailure::new(
            StatusCode::NOT_FOUND,
            "unknown_blob",
            "the server holds no such blob",
        )),
    }
}

/// The `/sync/v1` routes, with a push body capped at `max_body_bytes` and a
/// blob upload at `max_blob_bytes`.
pub fn router(hub: Arc<SyncHub>, max_body_bytes: usize, max_blob_bytes: usize) -> axum::Router {
    use axum::extract::DefaultBodyLimit;
    use axum::routing::{get, post};
    axum::Router::new()
        .route("/sync/v1/hello", post(hello))
        .route("/sync/v1/heads", get(heads))
        .route("/sync/v1/stores/{store}/ops", post(push).get(pull))
        .route("/sync/v1/stores/{store}/snapshot", get(snapshot))
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .route(
            "/sync/v1/blobs/{sha}",
            axum::routing::put(put_blob)
                .get(get_blob)
                .layer(DefaultBodyLimit::max(max_blob_bytes)),
        )
        .with_state(hub)
}

/// The most bytes of a device's label or version the server keeps.
const MAX_DEVICE_TEXT_BYTES: usize = 256;

/// `s` cut to [`MAX_DEVICE_TEXT_BYTES`] at a character boundary, with
/// control characters removed.
fn cap_text(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars().filter(|c| !c.is_control()) {
        if out.len() + c.len_utf8() > MAX_DEVICE_TEXT_BYTES {
            break;
        }
        out.push(c);
    }
    out
}
