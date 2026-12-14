//! The `/sync/v1` routes (server plan §6.9): devices push the ops they made
//! and pull every other replica's.
//!
//! | Route | Does |
//! |---|---|
//! | `POST /sync/v1/hello` | Records the device; answers the server's version and every store's head. |
//! | `GET /sync/v1/heads` | Every store's head: one small request answers "did anything change?". |
//! | `POST /sync/v1/stores/{store}/ops` | Applies the ops the server does not hold yet, then numbers them. Retries are safe. |
//! | `GET /sync/v1/stores/{store}/ops?after=&limit=` | The ops after a sequence, or 410 `snapshot_required` below the floor. |
//! | `GET /sync/v1/stores/{store}/snapshot` | The store's folded state and the sequence it stands for. |
//!
//! # How a store's ops reach the feed
//!
//! Each store has a [`Feed`] next to its op log: the ops in the order the
//! server took them, numbered. Two things add to it:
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
//!   A write by another process on the server machine (a CLI) is taken at
//!   the store's next maintenance pass, or the next push to it (declared).
//!
//! Pushes to one store are serialized. Requests for different stores run in
//! parallel.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use axum::body::Bytes;
use axum::extract::{Path, RawQuery, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use engram_mcp::server::NetworkState;
use engramdb::ops::ProviderCache;
use engramdb::storage::oplog::feed::{Feed, Pulled};
use engramdb::storage::oplog::{self, DeviceRecord, OpLog, OplogOptions, Snapshot};
use engramdb::types::sync::{DeviceId, Op, StoreKey};
use engramdb::types::sync_wire::{
    Heads, Hello, HelloReply, PullReply, PushBatch, PushReply, SeqOp, SyncError,
    DEFAULT_PULL_LIMIT, MAX_PULL_LIMIT, MAX_PUSH_OPS, SNAPSHOT_REQUIRED,
};

/// One store's log and feed on the server.
struct HubStore {
    key: StoreKey,
    log: OpLog,
    feed: Arc<Mutex<Feed>>,
    /// Pushes, feeding and snapshots of this store, one at a time.
    serial: tokio::sync::Mutex<()>,
    /// The server may have local ops not fed yet. Starts set: a restart does
    /// not know what the last run fed.
    dirty: AtomicBool,
}

/// The server side of sync: every store's feed, the apply path and the
/// device list.
pub struct SyncHub {
    state: Arc<NetworkState>,
    cache: ProviderCache,
    device: DeviceId,
    opts: OplogOptions,
    stores: tokio::sync::Mutex<HashMap<StoreKey, Arc<HubStore>>>,
    local: Mutex<tokio::sync::mpsc::UnboundedReceiver<StoreKey>>,
}

/// An error answer.
#[derive(Debug)]
pub struct SyncFailure {
    status: StatusCode,
    body: SyncError,
}

impl SyncFailure {
    fn new(status: StatusCode, code: &str, message: impl Into<String>) -> Self {
        Self {
            status,
            body: SyncError {
                error: code.to_string(),
                message: message.into(),
                ..Default::default()
            },
        }
    }

    fn bad_request(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "bad_request", message)
    }

    fn internal(e: impl std::fmt::Display) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, "internal", e.to_string())
    }
}

impl IntoResponse for SyncFailure {
    fn into_response(self) -> Response {
        json_bytes(
            self.status,
            serde_json::to_vec(&self.body).unwrap_or_default(),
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

impl SyncHub {
    /// The hub over `state`'s registry, with this process's models for the
    /// embeds an apply starts, and the op log settings of `[sync]`.
    pub fn new(
        state: Arc<NetworkState>,
        cache: ProviderCache,
        sync: &engramdb::types::SyncConfig,
    ) -> anyhow::Result<Arc<Self>> {
        let device = oplog::load_or_create_device_id(&oplog::device_id_path()?)?;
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
            local: Mutex::new(oplog::subscribe_local_appends()),
        }))
    }

    /// The server's device id.
    pub fn device(&self) -> DeviceId {
        self.device
    }

    /// Mark the stores this process appended local ops to.
    async fn drain_local(&self) {
        let keys: Vec<StoreKey> = {
            let mut rx = self.local.lock().unwrap_or_else(|e| e.into_inner());
            std::iter::from_fn(|| rx.try_recv().ok()).collect()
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
        let dir = oplog::oplog_dir(key).map_err(SyncFailure::internal)?;
        if !create && !dir.is_dir() {
            return Ok(None);
        }
        let (k, device, opts) = (key.clone(), self.device, self.opts.clone());
        let opened = blocking(move || {
            let log = OpLog::open(&dir, k.clone(), device, opts.clone())?;
            let feed = Feed::open(&dir, opts.segment_bytes, opts.keep_ops_days)?;
            Ok((log, feed))
        });
        // Loaded outside the map lock (it reads the kept segments); the
        // first to finish wins, and a loser's feed lock is dropped with it.
        let mut stores = self.stores.lock().await;
        if let Some(s) = stores.get(key) {
            return Ok(Some(s.clone()));
        }
        let (log, feed) = match opened.await {
            Ok(v) => v,
            Err(e) => {
                // Another load of the same store holds the feed lock; it is
                // in the map by now, or will be.
                if let Some(s) = stores.get(key) {
                    return Ok(Some(s.clone()));
                }
                return Err(e);
            }
        };
        let s = Arc::new(HubStore {
            key: key.clone(),
            log,
            feed: Arc::new(Mutex::new(feed)),
            serial: tokio::sync::Mutex::new(()),
            dirty: AtomicBool::new(true),
        });
        stores.insert(key.clone(), s.clone());
        Ok(Some(s))
    }

    /// Feed the server's own local ops of `s` that are not in the feed yet.
    /// Caller holds `s.serial`.
    async fn feed_local(&self, s: &Arc<HubStore>) -> Result<(), SyncFailure> {
        if !s.dirty.swap(false, Ordering::AcqRel) {
            return Ok(());
        }
        let (log, feed) = (s.log.clone(), s.feed.clone());
        let r = blocking(move || {
            let ops = log.unacked_local()?;
            let Some(last) = ops.iter().map(|op| op.hlc).max() else {
                return Ok(());
            };
            feed.lock()
                .unwrap_or_else(|e| e.into_inner())
                .append(&ops)?;
            log.mark_acked(last)
        })
        .await;
        if r.is_err() {
            s.dirty.store(true, Ordering::Release);
        }
        r
    }

    fn head_of(s: &HubStore) -> u64 {
        s.feed.lock().unwrap_or_else(|e| e.into_inner()).head()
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
                        keys.push(k);
                    }
                }
            }
        }
        keys.sort();
        Ok(keys)
    }

    /// Every store's head, after feeding the server's own new ops.
    pub async fn heads(&self) -> Result<Heads, SyncFailure> {
        self.drain_local().await;
        let keys = tokio::task::spawn_blocking(Self::known_keys)
            .await
            .map_err(SyncFailure::internal)?
            .map_err(SyncFailure::internal)?;
        let mut heads = Heads::default();
        for key in keys {
            // One store whose feed will not open must not hide every other
            // store's head.
            let s = match self.store(&key, false).await {
                Ok(Some(s)) => s,
                Ok(None) => continue,
                Err(e) => {
                    tracing::warn!(
                        "sync: store {key} left out of the heads: {}",
                        e.body.message
                    );
                    continue;
                }
            };
            if s.dirty.load(Ordering::Acquire) {
                let _serial = s.serial.lock().await;
                if let Err(e) = self.feed_local(&s).await {
                    tracing::warn!("sync: feeding {} failed: {}", key, e.body.message);
                }
            }
            heads.heads.insert(key, Self::head_of(&s));
        }
        Ok(heads)
    }

    /// Record a device and answer with the heads.
    pub async fn hello(&self, hello: Hello) -> Result<HelloReply, SyncFailure> {
        if let Some(device) = hello.device {
            let record = DeviceRecord {
                label: hello.label.clone(),
                version: hello.version.clone(),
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
            extra: Default::default(),
        })
    }

    /// Apply and number the ops of a push that the server does not hold.
    pub async fn push(&self, key: &StoreKey, batch: PushBatch) -> Result<PushReply, SyncFailure> {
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
        let acked = batch.ops.iter().map(|op| op.id).collect();
        let s = self
            .store(key, true)
            .await?
            .ok_or_else(|| SyncFailure::internal("the store's op log did not open"))?;
        let _serial = s.serial.lock().await;
        let new: Vec<Op> = {
            let feed = s.feed.lock().unwrap_or_else(|e| e.into_inner());
            let mut seen = std::collections::HashSet::new();
            batch
                .ops
                .into_iter()
                .filter(|op| !feed.contains(&op.id) && seen.insert(op.id))
                .collect()
        };
        let count = new.len();
        if !new.is_empty() {
            self.apply(key, &new).await?;
            let feed = s.feed.clone();
            blocking(move || {
                feed.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .append(&new)
                    .map(drop)
            })
            .await?;
        }
        self.drain_local().await;
        if let Err(e) = self.feed_local(&s).await {
            tracing::warn!("sync: feeding {key} failed: {}", e.body.message);
        }
        Ok(PushReply {
            acked,
            new: count,
            head: Self::head_of(&s),
            extra: Default::default(),
        })
    }

    /// Apply received ops to the store's files and index, and start the
    /// embeds of what changed (no proposals, challenges or usage events).
    async fn apply(&self, key: &StoreKey, ops: &[Op]) -> Result<(), SyncFailure> {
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
        let engine = engramdb::sync::stores::engine_for(store.clone(), &self.cache).await;
        let (outcome, _embeds) = engramdb::ops::sync_apply::apply_remote(&engine, ops)
            .await
            .map_err(SyncFailure::internal)?;
        for m in &outcome.written {
            self.state.remember_store(&m.id, &store).await;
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
        self.drain_local().await;
        let Some(s) = self.store(key, false).await? else {
            return Ok(PullReply {
                next: 0,
                ..Default::default()
            });
        };
        {
            let _serial = s.serial.lock().await;
            self.feed_local(&s).await?;
        }
        let feed = s.feed.clone();
        let limit = limit.clamp(1, MAX_PULL_LIMIT);
        let (pulled, head) = blocking(move || {
            let feed = feed.lock().unwrap_or_else(|e| e.into_inner());
            Ok((feed.after(after, limit)?, feed.head()))
        })
        .await?;
        match pulled {
            Pulled::SnapshotRequired { floor } => Err(SyncFailure {
                status: StatusCode::GONE,
                body: SyncError {
                    error: SNAPSHOT_REQUIRED.to_string(),
                    message: format!(
                        "ops after {after} are no longer kept (floor {floor}); \
                         re-bootstrap from the snapshot"
                    ),
                    floor: Some(floor),
                    ..Default::default()
                },
            }),
            Pulled::Ops { ops, more } => {
                // A cursor past the head: this server lost ops (a restore
                // from an older backup). Start over from its head.
                let next = ops.last().map(|(s, _)| *s).unwrap_or(after.min(head));
                Ok(PullReply {
                    ops: ops.into_iter().map(|(seq, op)| SeqOp { seq, op }).collect(),
                    next,
                    head,
                    more,
                    extra: Default::default(),
                })
            }
        }
    }

    /// The store's fold and the sequence it covers, as response bytes (a
    /// snapshot can be tens of MB, so it is not built as a JSON value).
    pub async fn snapshot(&self, key: &StoreKey) -> Result<Vec<u8>, SyncFailure> {
        self.drain_local().await;
        let Some(s) = self.store(key, false).await? else {
            let empty = Snapshot {
                v: oplog::SNAPSHOT_FORMAT_VERSION,
                store: key.clone(),
                cut: None,
                state: Default::default(),
                extra: Default::default(),
            };
            return snapshot_body(0, &empty);
        };
        let _serial = s.serial.lock().await;
        self.feed_local(&s).await?;
        // Every op the feed numbered is in the log already, so the fold
        // read after the head covers every sequence up to it.
        let seq = Self::head_of(&s);
        let log = s.log.clone();
        let snap = blocking(move || log.snapshot()).await?;
        snapshot_body(seq, &snap)
    }

    /// Feed the server's own ops, then compact the store's log and feed
    /// (maintenance).
    pub async fn compact(&self, key: &StoreKey) {
        let Ok(Some(s)) = self.store(key, false).await else {
            return;
        };
        let _serial = s.serial.lock().await;
        s.dirty.store(true, Ordering::Release);
        if let Err(e) = self.feed_local(&s).await {
            tracing::warn!("sync: feeding {key} failed: {}", e.body.message);
            return;
        }
        let (log, feed) = (s.log.clone(), s.feed.clone());
        let r = blocking(move || {
            log.compact()?;
            feed.lock().unwrap_or_else(|e| e.into_inner()).compact()
        })
        .await;
        if let Err(e) = r {
            tracing::warn!("sync: compacting {} failed: {}", s.key, e.body.message);
        }
    }
}

fn snapshot_body(seq: u64, snap: &Snapshot) -> Result<Vec<u8>, SyncFailure> {
    let mut out = format!("{{\"seq\":{seq},\"snapshot\":").into_bytes();
    serde_json::to_writer(&mut out, snap).map_err(SyncFailure::internal)?;
    out.push(b'}');
    Ok(out)
}

fn parse_key(raw: &str) -> Result<StoreKey, SyncFailure> {
    raw.parse()
        .map_err(|e: String| SyncFailure::bad_request(format!("store: {e}")))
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

/// The `/sync/v1` routes, with the push body capped at `max_body_bytes`.
pub fn router(hub: Arc<SyncHub>, max_body_bytes: usize) -> axum::Router {
    use axum::routing::{get, post};
    axum::Router::new()
        .route("/sync/v1/hello", post(hello))
        .route("/sync/v1/heads", get(heads))
        .route("/sync/v1/stores/{store}/ops", post(push).get(pull))
        .route("/sync/v1/stores/{store}/snapshot", get(snapshot))
        .layer(axum::extract::DefaultBodyLimit::max(max_body_bytes))
        .with_state(hub)
}
