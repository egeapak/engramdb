//! The per-store op log (§6.3, §6.11 of the server plan).
//!
//! A store's replicated state is the fold of its log: a snapshot plus the
//! ops after it ([`StoreState`]). This module owns the files; what produces
//! ops (the write chokepoints) and what ships them (the sync loop) sit
//! above it.
//!
//! # Files
//!
//! ```text
//! <data>/projects/<id>/oplog/       0700 (global/oplog, groups/<gid>/oplog alike)
//!   lock                            flock held by every call that changes the log
//!   hlc                             the last HLC issued or observed
//!   cursors.json                    last acknowledged local op, last pulled sequence
//!   memory/<first>.jsonl            the open segment: O_APPEND + fsync
//!   memory/<min>_<max>_<tag>.jsonl.zst   closed segments, zstd level 3
//!   telemetry/…                     the same, for usage and hook-stat ops
//!   snapshot/<generation>.json.zst  the folded state at the last compaction
//! ```
//!
//! `<first>`, `<min>` and `<max>` are [`Hlc::file_key`]s; `<tag>` is random,
//! so a closed segment never replaces another by name. A segment's ops are in
//! append order, not HLC order (received ops keep their own HLCs), which is
//! why a closed segment is named by the HLC range it holds.
//!
//! # Rules
//!
//! - **Every open goes through `state_file`** (`O_NOFOLLOW`, `O_NONBLOCK`,
//!   regular-file check, unique `O_EXCL` temps). A refused read is an
//!   error, never "empty": an empty fold would mean "nothing exists".
//! - **One lock.** Appends, rotation, compaction and re-bootstrap take the
//!   log's own `flock` exclusively, so two processes never rotate or compact
//!   one family at once. Reads take it shared: a reader that listed a
//!   segment a writer then removed would miss its ops without an error, and
//!   one that read snapshot N before a compaction wrote N+1 and removed the
//!   folded segments would see neither.
//! - **A batch is durable per family, not across families.** A batch with
//!   memory and telemetry ops appends to two files; a crash between them
//!   keeps the first. A rotation that fails after the append is a warning,
//!   never a failed append (a retry would write the change twice).
//! - **Rotation.** When the open segment reaches
//!   [`OplogOptions::segment_bytes`] it is compressed to a temp, renamed into
//!   place, and only then removed. A crash in between leaves both; the next
//!   append rotates the plain copy again into a second closed file with the
//!   same ops, which costs space and never changes the fold.
//! - **Compaction** ([`OpLog::compact_at`]). Memory segments whose newest op
//!   is older than `keep_ops_days` are folded into a new snapshot and
//!   deleted, whether or not every device has synced them. Telemetry
//!   segments that old are deleted without folding (each replica already
//!   holds those events in its own tables; a device that was offline for the
//!   whole window loses its unsent telemetry, declared). The new snapshot is
//!   renamed into place before anything is deleted. On a device that pushes
//!   to a server ([`OplogOptions::keep_unacked_local`]), its own memory ops
//!   that the server has not acknowledged are copied into new *carry*
//!   segments first (tag `carry-…`, split at `segment_bytes`), so a re-bootstrap
//!   can still push them. A pass whose only old segments are carry segments
//!   with every op still unsent does nothing.
//! - **Nothing a newer binary wrote is deleted.** An op with keys this
//!   binary does not know is kept whole in the snapshot (`carried`), and a
//!   line that is JSON but not a readable op is kept verbatim (`raw`). A
//!   snapshot with a newer `v` is refused, never rewritten. Unknown kinds
//!   stay in `carried` until a binary that knows them folds them, so they
//!   count against the "bounded log" estimate meanwhile.
//! - **Re-bootstrap** ([`OpLog::rebootstrap_at`]). A device whose pull
//!   cursor fell behind the server's oldest kept op replaces its memory log
//!   with the server's snapshot plus its own unacknowledged ops. A memory it
//!   holds that neither knows is recreated as new ops, never dropped. It
//!   needs `keep_unacked_local`, and refuses without it.
//!
//! # Declared losses
//!
//! - A crash mid-append can leave a torn last line. It is skipped and
//!   counted ([`ReadOutcome::malformed`]); the op was never reported as
//!   written, because the call had not returned.
//! - Telemetry older than the window is deleted unsent (above).
//! - Lines that are not JSON at all (torn writes) in a segment that
//!   compaction folds are dropped, with a warning.
//!
//! All calls are blocking file IO. From async code, run them on the blocking
//! pool.

mod cache;
pub mod convert;
pub mod feed;
mod state;

#[cfg(test)]
mod tests;

pub use cache::FoldCache;
pub use state::{
    ChallengeState, LinkState, Lww, MemoryState, OrElem, Proposal, RecordState, StoreState,
};

use crate::error::{Result, StorageError};
use crate::paths;
use crate::state_file;
use engram_types::sync::{DeviceId, Family, Hlc, HlcClock, Op, OpBody, OpId, StoreKey};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// zstd level for closed segments and snapshots: the transcript copies' level.
const ZSTD_LEVEL: i32 = 3;

/// The largest decompressed closed segment read. A segment closes at
/// `segment_bytes` (4 MiB by default) plus one op, and memory content has
/// no length cap, so the bound is generous.
pub const MAX_SEGMENT_BYTES: u64 = 256 * 1024 * 1024;

/// The largest decompressed snapshot read (~30 MB for 10,000 memories).
pub const MAX_SNAPSHOT_BYTES: u64 = 1024 * 1024 * 1024;

/// The snapshot format version this binary writes.
pub const SNAPSHOT_FORMAT_VERSION: u32 = 1;

const MS_PER_DAY: u64 = 86_400_000;

/// The latest `physical_ms` a received op may carry: a year before the end
/// of the clock's range ([`engram_types::sync::MAX_PHYSICAL_MS`]), so a
/// clock that observed it can keep ticking.
pub const MAX_RECEIVED_PHYSICAL_MS: u64 = engram_types::sync::MAX_PHYSICAL_MS - 366 * MS_PER_DAY;

/// Issue a local reading, or fail when the clock is at the end of its range
/// (only a refused far-future op could put it there).
fn tick(clock: &mut HlcClock, wall_ms: u64) -> Result<Hlc> {
    clock.try_tick(wall_ms).ok_or_else(|| {
        StorageError::Validation(format!(
            "the op log's clock ({}) is at the end of its range; no later reading exists",
            clock.last()
        ))
    })
}

/// An op id derived from `parts` (SHA-256, shaped as a UUID of version 8):
/// the same parts give the same id, so ops a process re-derives (the
/// server's alias merge) are recognized as the ones it sent before.
pub fn derived_op_id(parts: &[&[u8]]) -> engram_types::sync::OpId {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    for p in parts {
        h.update((p.len() as u64).to_le_bytes());
        h.update(p);
    }
    let d = h.finalize();
    let mut b = [0u8; 16];
    b.copy_from_slice(&d[..16]);
    b[6] = (b[6] & 0x0f) | 0x80;
    b[8] = (b[8] & 0x3f) | 0x80;
    uuid::Uuid::from_bytes(b)
}

/// [`OpLog::merged_into`] for the log in `dir`, without opening it (the
/// network server's name resolution reads it).
pub fn merged_into(dir: &Path) -> Result<Option<String>> {
    Ok(state_file::read_state_file(&dir.join("merged_into"))?
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty()))
}

/// Processes that want to know when this process appended local ops (the
/// server feeds its own writes to devices; the daemon's sync loop pushes
/// them). Each gets the store key of every local append.
static LOCAL_APPEND_LISTENERS: std::sync::Mutex<Vec<tokio::sync::mpsc::UnboundedSender<StoreKey>>> =
    std::sync::Mutex::new(Vec::new());

/// Be told the store of every local append this process makes from now on
/// ([`OpLog::append_local`]). Received ops are not reported. A listener
/// whose receiver was dropped is forgotten on the next append.
pub fn subscribe_local_appends() -> tokio::sync::mpsc::UnboundedReceiver<StoreKey> {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    LOCAL_APPEND_LISTENERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(tx);
    rx
}

type LocalAppendHook = Box<dyn Fn(&StoreKey) + Send + Sync>;

static LOCAL_APPEND_HOOK: std::sync::OnceLock<LocalAppendHook> = std::sync::OnceLock::new();

/// Run `hook` after every local append this process makes, outside the
/// log's lock (a writing process tells the daemon's sync loop to push).
/// Set once per process; a second call is ignored and answers `false`.
pub fn set_local_append_hook(hook: impl Fn(&StoreKey) + Send + Sync + 'static) -> bool {
    LOCAL_APPEND_HOOK.set(Box::new(hook)).is_ok()
}

fn notify_local_append(store: &StoreKey) {
    if let Some(hook) = LOCAL_APPEND_HOOK.get() {
        hook(store);
    }
    let mut listeners = LOCAL_APPEND_LISTENERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    listeners.retain(|tx| tx.send(store.clone()).is_ok());
}

/// Retention and rotation settings for one log.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OplogOptions {
    /// Close the open segment once it reaches this many bytes.
    pub segment_bytes: u64,
    /// Fold memory segments, and delete telemetry segments, whose newest op
    /// is older than this many days.
    pub keep_ops_days: u32,
    /// Keep this device's own unacknowledged memory ops through compaction.
    /// On for a device that pushes to a server; off for the server itself
    /// and for a device with no remote (whose initial sync builds ops from
    /// its files instead).
    pub keep_unacked_local: bool,
}

impl Default for OplogOptions {
    fn default() -> Self {
        Self {
            segment_bytes: 4 * 1024 * 1024,
            keep_ops_days: 30,
            keep_unacked_local: false,
        }
    }
}

/// The log directory of a store under the data dir.
pub fn oplog_dir(store: &StoreKey) -> Result<PathBuf> {
    Ok(oplog_dir_in(&paths::global_data_dir()?, store))
}

/// [`oplog_dir`] under the data directory `data`.
pub fn oplog_dir_in(data: &Path, store: &StoreKey) -> PathBuf {
    let s = store.as_str();
    if let Some(id) = s.strip_prefix("p:") {
        data.join("projects").join(id).join("oplog")
    } else if let Some(id) = s.strip_prefix("g:") {
        data.join("groups").join(id).join("oplog")
    } else {
        data.join("global").join("oplog")
    }
}

/// Remove from a received state (a server's snapshot) every memory whose
/// id cannot name a file ([`engram_types::sync::is_portable_memory_id`], within
/// [`engram_types::sync::MAX_ID_BYTES`]) and every carried op that fails
/// [`Op::validate_received`]; the ids and op ids removed, for a warning.
/// The snapshot is the one received input that is not ops, so it gets the
/// same check a pulled op gets.
pub fn drop_unsafe_received(state: &mut StoreState) -> Vec<String> {
    let ok = |id: &str| {
        id.len() <= engram_types::sync::MAX_ID_BYTES
            && engram_types::sync::is_portable_memory_id(id)
    };
    let mut dropped: Vec<String> = Vec::new();
    state.memories.retain(|id, _| {
        let keep = ok(id);
        if !keep {
            dropped.push(id.clone());
        }
        keep
    });
    state.deleted.retain(|id, _| {
        let keep = ok(id);
        if !keep {
            dropped.push(id.clone());
        }
        keep
    });
    state.carried.retain(|id, op| {
        let keep = op.validate_received().is_ok();
        if !keep {
            dropped.push(id.to_string());
        }
        keep
    });
    dropped
}

/// Whether a memory id is this system's file name but not every system's
/// (`con`, `a:b` on Linux): such a memory stays on the device that has it.
fn is_local_only_id(id: &str) -> bool {
    id.len() <= engram_types::sync::MAX_ID_BYTES
        && engram_types::sync::is_path_safe_id(id)
        && !engram_types::sync::is_portable_memory_id(id)
}

/// An op that is refused on receipt only because its memory id is not
/// portable, and that is valid here: a local-only memory's op.
fn is_local_only_op(op: &Op) -> bool {
    op.body.mem().is_some_and(is_local_only_id) && op.body.validate().is_ok()
}

/// Drop every memory whose id cannot name a file here (or is unbounded),
/// and every carried op refused on receipt; return what was dropped.
fn drop_unsafe_local(state: &mut StoreState) -> Vec<String> {
    let ok = |id: &str| {
        id.len() <= engram_types::sync::MAX_ID_BYTES && engram_types::sync::is_path_safe_id(id)
    };
    let mut dropped: Vec<String> = Vec::new();
    state.memories.retain(|id, _| {
        let keep = ok(id);
        if !keep {
            dropped.push(id.clone());
        }
        keep
    });
    state.deleted.retain(|id, _| {
        let keep = ok(id);
        if !keep {
            dropped.push(id.clone());
        }
        keep
    });
    dropped
}

/// Move this device's local-only memories ([`is_local_only_id`]) out of
/// `state`, into the state returned.
fn take_local_only(state: &mut StoreState) -> StoreState {
    let mut out = StoreState::default();
    let ids: Vec<String> = state
        .memories
        .keys()
        .filter(|id| is_local_only_id(id))
        .cloned()
        .collect();
    for id in ids {
        if let Some(m) = state.memories.remove(&id) {
            out.memories.insert(id, m);
        }
    }
    let ids: Vec<String> = state
        .deleted
        .keys()
        .filter(|id| is_local_only_id(id))
        .cloned()
        .collect();
    for id in ids {
        if let Some(h) = state.deleted.remove(&id) {
            out.deleted.insert(id, h);
        }
    }
    out
}

/// `<data>/sync/device_id`.
pub fn device_id_path() -> Result<PathBuf> {
    Ok(paths::global_data_dir()?.join("sync").join("device_id"))
}

/// This machine's device id, created on first use (8 random bytes as 16 hex
/// digits). An unreadable or malformed file is an error, never replaced: a
/// silently new identity would make this device's own ops look foreign.
pub fn load_or_create_device_id(path: &Path) -> Result<DeviceId> {
    if let Some(text) = state_file::read_state_file(path)? {
        return text.trim().parse().map_err(|e| {
            StorageError::Validation(format!("{} is not a device id: {e}", path.display()))
        });
    }
    if let Some(parent) = path.parent() {
        paths::ensure_private_dir(parent)?;
    }
    let id = DeviceId::random();
    // Two processes can race to create it. The file is created only when
    // absent (never replaced), so the first id written is the one every
    // process uses: replacing it would leave the loser's process writing
    // ops under an id no later process pushes.
    if state_file::create_state_file_exclusive(path, &format!("{id}\n"))? {
        return Ok(id);
    }
    match state_file::read_state_file(path)? {
        Some(text) => text.trim().parse().map_err(|e| {
            StorageError::Validation(format!("{} is not a device id: {e}", path.display()))
        }),
        None => Err(StorageError::Validation(format!(
            "{} was created by another process and is gone",
            path.display()
        ))),
    }
}

/// What the server knows of one device (`<data>/sync/devices.json`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DeviceRecord {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// When it last said hello (wall-clock ms).
    #[serde(default)]
    pub last_seen_ms: u64,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// `<data>/sync/devices.json`: the devices that said hello to this server.
pub fn devices_path() -> Result<PathBuf> {
    Ok(paths::global_data_dir()?.join("sync").join("devices.json"))
}

/// Every device that said hello, by device id.
pub fn load_devices(path: &Path) -> Result<std::collections::BTreeMap<String, DeviceRecord>> {
    match state_file::read_state_file(path)? {
        None => Ok(Default::default()),
        Some(text) => serde_json::from_str(&text)
            .map_err(|e| StorageError::InvalidFormat(format!("{}: {e}", path.display()))),
    }
}

/// The most devices `<data>/sync/devices.json` lists.
pub const MAX_DEVICES: usize = 1024;

/// Record a device's hello (label, version, time). A file that does not
/// parse is replaced: it holds nothing but this record of who said hello.
pub fn record_device(path: &Path, device: DeviceId, record: DeviceRecord) -> Result<()> {
    if let Some(parent) = path.parent() {
        paths::ensure_private_dir(parent)?;
    }
    let lock = state_file::open_lock_file(&path.with_extension("lock"))?;
    lock.lock()?;
    let mut all = load_devices(path).unwrap_or_default();
    let key = device.to_string();
    // Any client can say hello with a fresh id: the file keeps at most
    // `MAX_DEVICES`, the one seen longest ago making room (SEC-4).
    while !all.contains_key(&key) && all.len() >= MAX_DEVICES {
        let Some(oldest) = all
            .iter()
            .min_by_key(|(_, r)| r.last_seen_ms)
            .map(|(k, _)| k.clone())
        else {
            break;
        };
        all.remove(&oldest);
    }
    all.insert(key, record);
    let r = state_file::write_state_json(path, &serde_json::to_string_pretty(&all)?);
    let _ = lock.unlock();
    r
}

/// The folded state at a point, as a file and as the server sends it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Snapshot {
    pub v: u32,
    pub store: StoreKey,
    /// The largest HLC folded in; `None` for an empty state.
    pub cut: Option<Hlc>,
    pub state: StoreState,
    /// Keys a newer binary added, kept verbatim.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Sync progress of this device for one store.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Cursors {
    /// Every local op at or before this HLC is acknowledged by the server.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acked_local: Option<Hlc>,
    /// The last server sequence pulled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pulled_seq: Option<u64>,
    /// The server feed's epoch `pulled_seq` belongs to. Another epoch on the
    /// server means the cursor is meaningless (re-bootstrap).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pulled_epoch: Option<String>,
    /// When this device last pushed this store successfully (ms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_push_ms: Option<u64>,
    /// When this device last pulled this store successfully (ms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_pull_ms: Option<u64>,
    /// Ops to push although their HLC is at or before `acked_local` (or
    /// they are another device's): what a re-bootstrap merges back into a
    /// server restored from an older backup ([`OpLog::rebootstrap_at`]).
    /// Each id leaves the set once the server acknowledged it.
    #[serde(default, skip_serializing_if = "std::collections::BTreeSet::is_empty")]
    pub pending_push: std::collections::BTreeSet<OpId>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Ops read back, with the count of lines that did not parse.
#[derive(Debug, Default)]
pub struct ReadOutcome {
    /// In file order (closed segments by name, then the open one),
    /// duplicates by id removed.
    pub ops: Vec<Op>,
    /// Lines that are not JSON objects (a torn write).
    pub malformed: usize,
    /// Lines that are JSON objects but not ops this binary parses (a newer
    /// format). Kept verbatim in the fold's `raw`.
    pub foreign: Vec<String>,
}

/// What one compaction did.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct CompactReport {
    /// Memory segments folded into the snapshot and deleted.
    pub folded_segments: usize,
    /// Ops folded.
    pub folded_ops: usize,
    /// Unacknowledged local ops copied forward.
    pub carried_unacked: usize,
    /// Telemetry segments deleted.
    pub dropped_telemetry_segments: usize,
    /// Generation of the snapshot written, if one was.
    pub snapshot_generation: Option<u64>,
}

/// What a re-bootstrap did, for the caller to materialize and push.
#[derive(Debug)]
pub struct RebootstrapOutcome {
    /// The fold before.
    pub previous: StoreState,
    /// The fold now: the server snapshot plus `unacked`.
    pub state: StoreState,
    /// Ops to push: the unacknowledged local ops that were kept, the ops
    /// that recreate memories neither side knew and the merged-back ops,
    /// sorted by HLC.
    pub unacked: Vec<Op>,
    /// Ids of the memories recreated.
    pub recreated: Vec<String>,
}

/// One store's log.
#[derive(Clone, Debug)]
pub struct OpLog {
    dir: PathBuf,
    store: StoreKey,
    device: DeviceId,
    opts: OplogOptions,
}

struct LockGuard(std::fs::File);

impl Drop for LockGuard {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

#[derive(Debug)]
struct ClosedSegment {
    path: PathBuf,
    max: Hlc,
}

#[derive(Debug, Default)]
struct Listing {
    /// Plain segments, sorted by name.
    open: Vec<PathBuf>,
    /// Closed segments, sorted by name.
    closed: Vec<ClosedSegment>,
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

impl OpLog {
    /// Open (creating, 0700) the log at `dir` for `store`, as `device`.
    pub fn open(dir: &Path, store: StoreKey, device: DeviceId, opts: OplogOptions) -> Result<Self> {
        paths::ensure_private_dir(dir)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            store,
            device,
            opts,
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn store(&self) -> &StoreKey {
        &self.store
    }

    pub fn device(&self) -> DeviceId {
        self.device
    }

    fn family_dir(&self, family: Family) -> PathBuf {
        self.dir.join(family.as_str())
    }

    fn snapshot_dir(&self) -> PathBuf {
        self.dir.join("snapshot")
    }

    fn lock(&self) -> Result<LockGuard> {
        let file = state_file::open_lock_file(&self.dir.join("lock"))?;
        file.lock()?;
        Ok(LockGuard(file))
    }

    /// The shared lock every read takes. Readers do not race a rotation,
    /// a compaction or a re-bootstrap: a reader that listed a segment which
    /// a writer then removed would miss its ops without an error, and one
    /// that read snapshot N before a compaction wrote N+1 and deleted the
    /// segments would see neither.
    fn lock_shared(&self) -> Result<LockGuard> {
        let file = state_file::open_lock_file(&self.dir.join("lock"))?;
        file.lock_shared()?;
        Ok(LockGuard(file))
    }

    /// Every kept op of one family (not the snapshot).
    pub fn read_family(&self, family: Family) -> Result<ReadOutcome> {
        let _g = self.lock_shared()?;
        self.read_family_inner(family)
    }

    /// The newest snapshot and its generation, if there is one.
    pub fn read_snapshot(&self) -> Result<Option<(u64, Snapshot)>> {
        let _g = self.lock_shared()?;
        self.read_snapshot_inner()
    }

    /// The store's state: the snapshot plus every kept memory op.
    pub fn fold(&self) -> Result<StoreState> {
        let _g = self.lock_shared()?;
        self.fold_inner()
    }

    /// Sync progress of this device.
    pub fn cursors(&self) -> Result<Cursors> {
        let _g = self.lock_shared()?;
        self.cursors_inner()
    }

    /// This device's ops the server has not acknowledged, both families, in
    /// HLC order.
    pub fn unacked_local(&self) -> Result<Vec<Op>> {
        let _g = self.lock_shared()?;
        self.unacked_local_inner()
    }

    // -- clock -------------------------------------------------------------

    /// The clock, resumed from the `hlc` file. A missing or unreadable file
    /// falls back to the largest HLC in the log.
    fn load_clock_locked(&self) -> Result<HlcClock> {
        let path = self.dir.join("hlc");
        let saved = state_file::read_state_file(&path)?.and_then(|t| parse_clock_line(&t));
        let last = match saved {
            Some(h) => Some(h),
            None => self.max_hlc_in_log()?,
        };
        Ok(HlcClock::resume(self.device, last))
    }

    fn max_hlc_in_log(&self) -> Result<Option<Hlc>> {
        let mut max = self.read_snapshot_inner()?.and_then(|(_, s)| s.cut);
        for family in Family::ALL {
            for op in self.read_family_inner(family)?.ops {
                if max.is_none_or(|m| op.hlc > m) {
                    max = Some(op.hlc);
                }
            }
        }
        Ok(max)
    }

    /// Saved in place (one small write and a `sync_data`, no rename): it
    /// runs on every append. The reading is written twice on the line, so a
    /// torn write (old bytes after new ones) reads as two different
    /// readings, which [`parse_clock_line`] treats as no clock, and
    /// [`Self::load_clock_locked`] then takes the newest HLC in the log. A
    /// tear inside one copy would otherwise parse as a valid reading behind
    /// both the old and the new one.
    fn save_clock_locked(&self, clock: &HlcClock) -> Result<()> {
        // Padded to one width, so a shorter reading never leaves the tail
        // of a longer one behind.
        let last = clock.last();
        let line = format!("{:<127}\n", format!("{last} {last}"));
        state_file::overwrite_state_bytes_durable(&self.dir.join("hlc"), line.as_bytes())
    }

    /// The last HLC issued or observed (for `doctor` and tests).
    pub fn last_hlc(&self) -> Result<Hlc> {
        let _g = self.lock()?;
        Ok(self.load_clock_locked()?.last())
    }

    // -- appends -----------------------------------------------------------

    /// Stamp and append ops made on this device now. See [`Self::append_local_at`].
    pub fn append_local(&self, bodies: Vec<OpBody>) -> Result<Vec<Op>> {
        self.append_local_at(now_ms(), bodies)
    }

    /// Stamp `bodies` with fresh HLCs (wall time `wall_ms`) and ids, append
    /// them durably and return them. Each body is checked first
    /// ([`OpBody::validate`]); one bad body writes nothing.
    ///
    /// The new clock reading is saved before the ops are written, so a crash
    /// between the two leaves the clock ahead, never behind.
    pub fn append_local_at(&self, wall_ms: u64, bodies: Vec<OpBody>) -> Result<Vec<Op>> {
        for b in &bodies {
            b.validate().map_err(StorageError::Validation)?;
        }
        if bodies.is_empty() {
            return Ok(Vec::new());
        }
        let ops = {
            let _g = self.lock()?;
            let mut clock = self.load_clock_locked()?;
            let ops: Vec<Op> = bodies
                .into_iter()
                .map(|b| tick(&mut clock, wall_ms).map(|h| Op::new(h, self.store.clone(), b)))
                .collect::<Result<_>>()?;
            self.save_clock_locked(&clock)?;
            self.write_ops_locked(&ops)?;
            ops
        };
        // Outside the lock: a listener may talk to another process.
        notify_local_append(&self.store);
        Ok(ops)
    }

    /// [`Self::append_local`], with an earlier wall time for some bodies.
    ///
    /// A body with `Some(ms)` earlier than the clock gets the HLC
    /// `(ms, n, this device)` without moving the clock (`n` counts the
    /// stamped bodies of one millisecond in this call); any other body gets
    /// a fresh reading. A device's first sync uses it for memories found on
    /// disk (§6.11 of the plan), and so does a server's first scan of a store:
    /// a memory last edited long ago must not beat
    /// a newer edit of the same memory elsewhere. Only safe before this
    /// device ever pushed: [`Self::unacked_local`] sends ops after the
    /// acknowledged mark, and a stamp below it would never be sent.
    pub fn append_local_stamped(&self, bodies: Vec<(Option<u64>, OpBody)>) -> Result<Vec<Op>> {
        for (_, b) in &bodies {
            b.validate().map_err(StorageError::Validation)?;
        }
        if bodies.is_empty() {
            return Ok(Vec::new());
        }
        let ops = {
            let _g = self.lock()?;
            // Decided under the lock: once the server acknowledged
            // anything, an op stamped in the past could sort below the
            // acknowledged mark and never be sent.
            let stamping = self.cursors_inner()?.acked_local.is_none();
            let mut clock = self.load_clock_locked()?;
            let now = now_ms();
            // A new log's clock reads 0, which no wall time is before: move
            // it to now, or the first memory of every log would be stamped
            // as edited now. It also keeps the clock ahead of every op here.
            if stamping {
                tick(&mut clock, now)?;
            }
            let mut counters: HashMap<u64, u16> = HashMap::new();
            let mut ops = Vec::with_capacity(bodies.len());
            for (stamp, body) in bodies {
                let hlc = match stamp {
                    Some(ms) if stamping && ms < clock.last().physical_ms => {
                        let n = counters.entry(ms).or_insert(0);
                        let hlc = Hlc::new(ms, *n, self.device);
                        *n = n.saturating_add(1);
                        hlc
                    }
                    _ => tick(&mut clock, now)?,
                };
                ops.push(Op::new(hlc, self.store.clone(), body));
            }
            self.save_clock_locked(&clock)?;
            self.write_ops_locked(&ops)?;
            ops
        };
        notify_local_append(&self.store);
        Ok(ops)
    }

    /// Take this store's sync lock (`sync.lock` beside the log) without
    /// waiting: one push/pull cycle of a store at a time on this machine.
    /// `None` when another cycle holds it. Released when the file drops.
    pub fn try_sync_lock(&self) -> Result<Option<std::fs::File>> {
        let file = state_file::open_lock_file(&self.dir.join("sync.lock"))?;
        match file.try_lock() {
            Ok(()) => Ok(Some(file)),
            Err(std::fs::TryLockError::WouldBlock) => Ok(None),
            Err(std::fs::TryLockError::Error(e)) => Err(e.into()),
        }
    }

    /// Whether this log keeps its unacknowledged local ops through
    /// compaction (a device that pushes to a server).
    pub fn keeps_unacked_local(&self) -> bool {
        self.opts.keep_unacked_local
    }

    /// Append ops made elsewhere, verbatim, and move the clock past them.
    /// An op for another store, or one that fails
    /// [`Op::validate_received`] (a memory id that cannot name a file, an
    /// unbounded id or name), is refused and nothing is written: callers
    /// check first (the server answers 400, a device skips the op), this is
    /// the last line. Duplicates are harmless to the fold; the caller
    /// dedupes by id if it cares.
    pub fn append_received(&self, ops: &[Op]) -> Result<()> {
        if let Some(op) = ops.iter().find(|op| op.store != self.store) {
            return Err(StorageError::Validation(format!(
                "op {} is for store {}, not {}",
                op.id, op.store, self.store
            )));
        }
        for op in ops {
            op.validate_received()
                .map_err(|e| StorageError::Validation(format!("op {}: {e}", op.id)))?;
        }
        // An op this close to the end of the clock's range would leave this
        // device unable to issue a later reading (see `tick`). No real clock
        // gets there; refusing it is loud, where accepting it would stop
        // every later local write.
        if let Some(op) = ops
            .iter()
            .find(|op| op.hlc.physical_ms > MAX_RECEIVED_PHYSICAL_MS)
        {
            return Err(StorageError::Validation(format!(
                "op {} has HLC {}, too close to the end of the clock's range",
                op.id, op.hlc
            )));
        }
        // This device's own ops are kept too: after a restore from backup
        // the server can hold own ops the local log no longer has. An echo
        // of an op already here is a duplicate the reads drop.
        if ops.is_empty() {
            return Ok(());
        }
        let _g = self.lock()?;
        let mut clock = self.load_clock_locked()?;
        for op in ops {
            clock.observe(&op.hlc);
        }
        self.save_clock_locked(&clock)?;
        self.write_ops_locked(ops)
    }

    fn write_ops_locked(&self, ops: &[Op]) -> Result<()> {
        for family in Family::ALL {
            let mut buf = Vec::new();
            let mut first: Option<Hlc> = None;
            for op in ops.iter().filter(|op| op.family() == family) {
                first.get_or_insert(op.hlc);
                serde_json::to_writer(&mut buf, op)?;
                buf.push(b'\n');
            }
            let Some(first) = first else { continue };
            let dir = self.family_dir(family);
            let listing = list_family(&dir)?;
            let path = match listing.open.last() {
                Some(p) => p.clone(),
                None => dir.join(format!("{}.jsonl", first.file_key())),
            };
            let len = state_file::append_state_bytes_durable(&path, &buf)?;
            // The ops are durable now. A failed rotation must not report the
            // append as failed (the caller would retry and write the change
            // twice under new ids); the next append tries again.
            if len >= self.opts.segment_bytes {
                if let Err(e) = rotate(&path) {
                    tracing::warn!(
                        "{}: rotation failed, retried on the next append: {e}",
                        path.display()
                    );
                }
            }
        }
        Ok(())
    }

    // -- reads -------------------------------------------------------------

    /// Every kept op of one family (not the snapshot).
    fn read_family_inner(&self, family: Family) -> Result<ReadOutcome> {
        let listing = list_family(&self.family_dir(family))?;
        let mut out = ReadOutcome::default();
        // Duplicates are dropped only when they are the same op: two
        // different ops that share an id (a forged or broken peer) are both
        // kept, so the fold does not depend on which file listed first.
        let mut seen: HashMap<OpId, Vec<usize>> = HashMap::new();
        let mut take = |bytes: &[u8], out: &mut ReadOutcome| {
            let parsed = parse_lines(bytes);
            out.malformed += parsed.malformed;
            out.foreign.extend(parsed.foreign);
            for op in parsed.ops {
                let at = seen.entry(op.id).or_default();
                if at.iter().any(|i| out.ops[*i] == op) {
                    continue;
                }
                at.push(out.ops.len());
                out.ops.push(op);
            }
        };
        for seg in &listing.closed {
            let bytes = read_zst(&seg.path, MAX_SEGMENT_BYTES)?;
            take(&bytes, &mut out);
        }
        for path in &listing.open {
            if let Some(bytes) = state_file::read_state_bytes(path)? {
                take(&bytes, &mut out);
            }
        }
        if out.malformed > 0 {
            tracing::warn!(
                "{}: {} op line(s) did not parse and were skipped (a torn write?)",
                self.family_dir(family).display(),
                out.malformed
            );
        }
        Ok(out)
    }

    /// The newest snapshot and its generation, if there is one.
    fn read_snapshot_inner(&self) -> Result<Option<(u64, Snapshot)>> {
        let Some((generation, path)) = list_snapshots(&self.snapshot_dir())?.pop() else {
            return Ok(None);
        };
        let bytes = read_zst(&path, MAX_SNAPSHOT_BYTES)?;
        let snap: Snapshot = serde_json::from_slice(&bytes).map_err(|e| {
            StorageError::InvalidFormat(format!("snapshot {}: {e}", path.display()))
        })?;
        check_snapshot_version(&snap)?;
        if snap.store != self.store {
            return Err(StorageError::InvalidFormat(format!(
                "snapshot {} is for store {}, not {}",
                path.display(),
                snap.store,
                self.store
            )));
        }
        Ok(Some((generation, snap)))
    }

    /// The store's state: the snapshot plus every kept memory op.
    fn fold_inner(&self) -> Result<StoreState> {
        let mut state = self
            .read_snapshot_inner()?
            .map(|(_, s)| s.state)
            .unwrap_or_default();
        let read = self.read_family_inner(Family::Memory)?;
        state.apply_all(&read.ops);
        state.raw.extend(read.foreign);
        Ok(state)
    }

    /// The current state as a snapshot (what the server sends a device).
    pub fn snapshot(&self) -> Result<Snapshot> {
        let _g = self.lock_shared()?;
        let state = self.fold_inner()?;
        Ok(Snapshot {
            v: SNAPSHOT_FORMAT_VERSION,
            store: self.store.clone(),
            cut: state.max_hlc(),
            state,
            extra: Map::new(),
        })
    }

    // -- alias merge marker (server) ---------------------------------------

    /// The store this log's state was merged into when its project became
    /// an alias (server plan §5.3), or `None` when it never was. Only the
    /// server writes it ([`Self::set_merged_into`]).
    pub fn merged_into(&self) -> Result<Option<String>> {
        merged_into(&self.dir)
    }

    /// Record that this log's state was merged into `target`.
    pub fn set_merged_into(&self, target: &StoreKey) -> Result<()> {
        state_file::write_state_file(&self.dir.join("merged_into"), &format!("{target}\n"))
    }

    // -- cursors -----------------------------------------------------------

    fn cursors_path(&self) -> PathBuf {
        self.dir.join("cursors.json")
    }

    fn cursors_inner(&self) -> Result<Cursors> {
        match state_file::read_state_file(&self.cursors_path())? {
            None => Ok(Cursors::default()),
            Some(text) => serde_json::from_str(&text).map_err(|e| {
                StorageError::InvalidFormat(format!("{}: {e}", self.cursors_path().display()))
            }),
        }
    }

    fn write_cursors_locked(&self, c: &Cursors) -> Result<()> {
        state_file::write_state_json(&self.cursors_path(), &serde_json::to_string(c)?)
    }

    /// Acknowledge the ops of `pushed` that the server answered for: move
    /// `acked_local` up through this device's unacknowledged ops, in HLC
    /// order, as long as every op at each HLC was pushed. An op appended
    /// after the push read its batch (another process's write, or one
    /// stamped in the past) stops the mark below it, so it is sent next
    /// time rather than skipped. Returns the new mark.
    pub fn ack_pushed(&self, pushed: &std::collections::HashSet<OpId>) -> Result<Option<Hlc>> {
        let _g = self.lock()?;
        let mut c = self.cursors_inner()?;
        let pending_before = c.pending_push.len();
        c.pending_push.retain(|id| !pushed.contains(id));
        let pending_changed = c.pending_push.len() != pending_before;
        // The mark moves over this device's own ops after it only; a
        // merged-back op sits at an older HLC and must not pull it back.
        let acked = c.acked_local;
        let unacked: Vec<Op> = self
            .unacked_local_inner()?
            .into_iter()
            .filter(|op| op.device() == self.device && Some(op.hlc) > acked)
            .collect();
        let mut mark = c.acked_local;
        let mut i = 0;
        while i < unacked.len() {
            let hlc = unacked[i].hlc;
            let mut j = i;
            while j < unacked.len() && unacked[j].hlc == hlc {
                j += 1;
            }
            if !unacked[i..j].iter().all(|op| pushed.contains(&op.id)) {
                break;
            }
            mark = Some(hlc);
            i = j;
        }
        if mark != c.acked_local || pending_changed {
            c.acked_local = mark;
            self.write_cursors_locked(&c)?;
        }
        Ok(mark)
    }

    /// Record that the server acknowledged every local op at or before
    /// `through`. Never moves the mark backwards.
    pub fn mark_acked(&self, through: Hlc) -> Result<()> {
        let _g = self.lock()?;
        let mut c = self.cursors_inner()?;
        if c.acked_local.is_none_or(|a| through > a) {
            c.acked_local = Some(through);
            self.write_cursors_locked(&c)?;
        }
        Ok(())
    }

    /// Move the pull cursor forward to `seq`; never back. Two sync runs of
    /// one store (the daemon's loop and a foreground `engramdb sync`) may
    /// finish in either order.
    pub fn advance_pulled_seq(&self, seq: u64) -> Result<()> {
        let _g = self.lock()?;
        let mut c = self.cursors_inner()?;
        if c.pulled_seq.is_none_or(|p| seq > p) {
            c.pulled_seq = Some(seq);
            self.write_cursors_locked(&c)?;
        }
        Ok(())
    }

    /// Change the cursors under the log's lock.
    pub fn update_cursors(&self, f: impl FnOnce(&mut Cursors)) -> Result<()> {
        let _g = self.lock()?;
        let mut c = self.cursors_inner()?;
        let before = c.clone();
        f(&mut c);
        if c != before {
            self.write_cursors_locked(&c)?;
        }
        Ok(())
    }

    /// Record the last server sequence pulled.
    pub fn set_pulled_seq(&self, seq: u64) -> Result<()> {
        let _g = self.lock()?;
        let mut c = self.cursors_inner()?;
        c.pulled_seq = Some(seq);
        self.write_cursors_locked(&c)
    }

    /// This device's ops the server has not acknowledged, both families, in
    /// HLC order.
    /// Whether `op` still has to be pushed: a local op after the
    /// acknowledged mark, or one a re-bootstrap queued to merge back.
    fn is_unsent(&self, op: &Op, c: &Cursors) -> bool {
        (op.device() == self.device && Some(op.hlc) > c.acked_local)
            || c.pending_push.contains(&op.id)
    }

    fn unacked_local_inner(&self) -> Result<Vec<Op>> {
        let c = self.cursors_inner()?;
        let mut out = Vec::new();
        for family in Family::ALL {
            out.extend(
                self.read_family_inner(family)?
                    .ops
                    .into_iter()
                    .filter(|op| self.is_unsent(op, &c)),
            );
        }
        out.sort_by_key(|op| (op.hlc, op.id));
        Ok(out)
    }

    // -- compaction --------------------------------------------------------

    /// Compact by the wall clock. See [`Self::compact_at`].
    pub fn compact(&self) -> Result<CompactReport> {
        self.compact_at(now_ms())
    }

    /// Fold memory segments whose newest op is older than
    /// `now_ms - keep_ops_days` into a new snapshot, and delete telemetry
    /// segments that old. An open segment that old is folded too (a store
    /// with few writes may never fill one). See the module docs for the
    /// order of the steps and why the fold is unchanged.
    pub fn compact_at(&self, now_ms: u64) -> Result<CompactReport> {
        let _g = self.lock()?;
        let cutoff = now_ms.saturating_sub(u64::from(self.opts.keep_ops_days) * MS_PER_DAY);
        let mut report = CompactReport::default();

        // Telemetry: delete, no fold.
        let tdir = self.family_dir(Family::Telemetry);
        for path in old_segments(&tdir, cutoff)? {
            remove_file(&path)?;
            report.dropped_telemetry_segments += 1;
        }
        if report.dropped_telemetry_segments > 0 {
            state_file::sync_dir(&tdir);
        }

        // Memory: fold into the snapshot.
        let mdir = self.family_dir(Family::Memory);
        let old = old_segments(&mdir, cutoff)?;
        if old.is_empty() {
            return Ok(report);
        }
        let cursors = self.cursors_inner()?;
        let unacked_here = |op: &Op| self.is_unsent(op, &cursors);
        // Carry segments hold ops that are already in the snapshot. Folding
        // them again changes nothing, so while every one of their ops is
        // still unsent, skip the rewrite instead of writing an identical
        // snapshot on every pass.
        if self.opts.keep_unacked_local && old.iter().all(|p| is_carry(p)) {
            let mut all_unsent = true;
            for path in &old {
                if !parse_lines(&read_segment(path)?)
                    .ops
                    .iter()
                    .all(unacked_here)
                {
                    all_unsent = false;
                    break;
                }
            }
            if all_unsent {
                return Ok(report);
            }
        }
        let previous = self.read_snapshot_inner()?;
        let generation = previous.as_ref().map_or(1, |(g, _)| g + 1);
        let (mut state, mut cut) = match previous {
            Some((_, s)) => (s.state, s.cut),
            None => (StoreState::default(), None),
        };
        let mut carry = Vec::new();
        let mut seen: HashMap<OpId, Vec<Op>> = HashMap::new();
        for path in &old {
            let parsed = parse_lines(&read_segment(path)?);
            if parsed.malformed > 0 {
                tracing::warn!(
                    "{}: {} line(s) are not JSON (a torn write) and are dropped by compaction",
                    path.display(),
                    parsed.malformed
                );
            }
            state.raw.extend(parsed.foreign);
            for op in parsed.ops {
                let same_id = seen.entry(op.id).or_default();
                if same_id.contains(&op) {
                    continue;
                }
                same_id.push(op.clone());
                report.folded_ops += 1;
                if cut.is_none_or(|c| op.hlc > c) {
                    cut = Some(op.hlc);
                }
                state.apply(&op);
                if self.opts.keep_unacked_local && unacked_here(&op) {
                    carry.push(op);
                }
            }
        }
        let snap = Snapshot {
            v: SNAPSHOT_FORMAT_VERSION,
            store: self.store.clone(),
            cut,
            state,
            extra: Map::new(),
        };
        self.write_snapshot_locked(generation, &snap)?;
        if !carry.is_empty() {
            write_carry(&mdir, &carry, self.opts.segment_bytes)?;
            report.carried_unacked = carry.len();
        }
        for path in &old {
            remove_file(path)?;
        }
        state_file::sync_dir(&mdir);
        self.remove_snapshots_before_locked(generation)?;
        report.folded_segments = old.len();
        report.snapshot_generation = Some(generation);
        Ok(report)
    }

    fn write_snapshot_locked(&self, generation: u64, snap: &Snapshot) -> Result<()> {
        let dir = self.snapshot_dir();
        std::fs::create_dir_all(&dir)?;
        let json = serde_json::to_vec(snap)?;
        // Never commit a snapshot that cannot be read back: from then on
        // every fold, compaction and re-bootstrap of the store would fail.
        if let Err(e) = serde_json::from_slice::<Snapshot>(&json) {
            return Err(StorageError::InvalidFormat(format!(
                "refusing to write a snapshot that does not parse back: {e}"
            )));
        }
        if json.len() as u64 > MAX_SNAPSHOT_BYTES {
            return Err(StorageError::InvalidFormat(format!(
                "refusing to write a snapshot over {MAX_SNAPSHOT_BYTES} bytes"
            )));
        }
        let packed = zstd::bulk::compress(&json, ZSTD_LEVEL)?;
        state_file::replace_state_file_if(
            &dir.join(format!("{generation:020}.json.zst")),
            &packed,
            || true,
        )?;
        Ok(())
    }

    fn remove_snapshots_before_locked(&self, generation: u64) -> Result<()> {
        let dir = self.snapshot_dir();
        for (g, path) in list_snapshots(&dir)? {
            if g < generation {
                remove_file(&path)?;
            }
        }
        state_file::sync_dir(&dir);
        Ok(())
    }

    // -- re-bootstrap ------------------------------------------------------

    /// Re-bootstrap by the wall clock. See [`Self::rebootstrap_at`].
    pub fn rebootstrap(&self, server: Snapshot, pulled_seq: u64) -> Result<RebootstrapOutcome> {
        self.rebootstrap_at(now_ms(), server, pulled_seq)
    }

    /// Replace the memory log with the server's snapshot plus this device's
    /// unacknowledged memory ops (§6.11). The caller runs the external-change
    /// scan before (so every local edit is an op), and afterwards
    /// materializes `previous → state`, pushes `unacked` and pulls the tail.
    ///
    /// A memory that exists here, is absent from the new state and is not
    /// deleted there cannot come from a correct history; if one is found it
    /// is recreated with fresh ops (part of `unacked`), never dropped. Then
    /// everything else of the previous fold the snapshot lacks is merged
    /// back ([`StoreState::merge_back_ops`]). Neither happens when the
    /// snapshot asks to be followed ([`follows`]): its state is taken as it
    /// is, and only this device's unsent ops are kept.
    ///
    /// Steps, each safe to crash after: the pending ids are written, the
    /// kept ops are written as a new segment, the new snapshot is renamed
    /// into place (a later generation, so it wins), the old memory segments
    /// and snapshots are deleted, and the pull cursor moves. Telemetry
    /// segments are not touched.
    pub fn rebootstrap_at(
        &self,
        wall_ms: u64,
        server: Snapshot,
        pulled_seq: u64,
    ) -> Result<RebootstrapOutcome> {
        if server.store != self.store {
            return Err(StorageError::Validation(format!(
                "snapshot is for store {}, not {}",
                server.store, self.store
            )));
        }
        check_snapshot_version(&server)?;
        // Without it, compaction may already have folded unsent edits into
        // the local snapshot, where nothing can find them to push again.
        if !self.opts.keep_unacked_local {
            return Err(StorageError::Validation(
                "re-bootstrap needs a log opened with keep_unacked_local (a device that pushes)"
                    .into(),
            ));
        }
        let mut server = server;
        let dropped = drop_unsafe_received(&mut server.state);
        if !dropped.is_empty() {
            tracing::warn!(
                "the server's snapshot of {} holds {} entries this device refuses \
                 (a memory id that cannot name a file, or an unbounded id): {:?}; they are \
                 left out",
                self.store,
                dropped.len(),
                dropped
            );
        }
        let _g = self.lock()?;
        let snapshot = self.read_snapshot_inner()?;
        let generation = snapshot.as_ref().map_or(1, |(g, _)| g + 1);
        let mut previous = snapshot.map(|(_, s)| s.state).unwrap_or_default();
        let read = self.read_family_inner(Family::Memory)?;
        // A log can hold ops pulled before received ops were checked. Nothing
        // that would be refused on receipt is recreated, merged back or
        // pushed again from here: the re-bootstrap drops it from the log
        // with a warning. A memory whose id names a file here but not on
        // every system (`con` on Linux) is this device's own: it stays in
        // the log and on disk, and is never pushed (`OpBody::validate`).
        let (memory_ops, rest): (Vec<Op>, Vec<Op>) = read
            .ops
            .into_iter()
            .partition(|op| op.validate_received().is_ok());
        let (local_ops, refused): (Vec<Op>, Vec<Op>) = rest.into_iter().partition(is_local_only_op);
        let mut dropped = drop_unsafe_local(&mut previous);
        dropped.extend(refused.iter().map(|op| op.id.to_string()));
        previous.apply_all(&memory_ops);
        previous.apply_all(&local_ops);
        dropped.extend(drop_unsafe_local(&mut previous));
        let local_only = take_local_only(&mut previous);
        dropped.extend(drop_unsafe_received(&mut previous));
        if !dropped.is_empty() {
            tracing::warn!(
                "sync: re-bootstrapping {} drops {} entries of this device's log that no \
                 replica accepts (a memory id that cannot name a file on every system, or \
                 an unbounded id): {:?}",
                self.store,
                dropped.len(),
                dropped
            );
        }
        previous.raw.extend(read.foreign);
        // Lines this binary cannot read are kept, not deleted with the log.
        server.state.raw.extend(previous.raw.iter().cloned());

        // A server that asks to be followed (restored to a point in time)
        // lacks memories on purpose: nothing is recreated or merged back,
        // and ops merged back for an earlier re-bootstrap are not sent
        // either (only this device's own unsent edits are).
        let follow = follows(&server);
        let cursors = self.cursors_inner()?;
        let mut unacked: Vec<Op> = memory_ops
            .into_iter()
            .filter(|op| {
                if follow {
                    op.device() == self.device && Some(op.hlc) > cursors.acked_local
                } else {
                    self.is_unsent(op, &cursors)
                }
            })
            .collect();
        unacked.sort_by_key(|op| (op.hlc, op.id));

        // This device's local-only memories go into the new base as they
        // were (the server's snapshot cannot name them).
        server.state.memories.extend(local_only.memories);
        server.state.deleted.extend(local_only.deleted);
        let mut state = server.state.clone();
        state.apply_all(&unacked);

        let mut clock = self.load_clock_locked()?;
        for h in [server.state.max_hlc(), server.cut].into_iter().flatten() {
            clock.observe(&h);
        }
        // What the server lost: a server restored from an older backup
        // lacks changes this device pushed and saw acknowledged. They go
        // back at their own HLCs, so a later write on the server still
        // wins; a server that asks devices to follow it (a restore to a
        // point in time) gets none.
        let mut merged_back = Vec::new();
        if !follow && !previous.carried.is_empty() {
            tracing::warn!(
                "sync: {} op(s) this binary cannot read are not merged back to the server",
                previous.carried.len()
            );
        }
        if !follow {
            let ops = state.merge_back_ops(&previous, |hlc, body| {
                Op::new(hlc, self.store.clone(), body)
            });
            if !ops.is_empty() {
                tracing::info!(
                    "sync: {} change(s) the server's snapshot lacks are pushed back",
                    ops.len()
                );
            }
            state.apply_all(&ops);
            merged_back = ops;
        }
        let mut recreated = Vec::new();
        for (id, m) in previous.live() {
            let known = state.memories.get(id).is_some_and(MemoryState::exists)
                || state.deleted.contains_key(id);
            if known || follow {
                continue;
            }
            tracing::warn!(
                "memory {id} is in this device's log but not in the server's snapshot; \
                 pushing it again as new"
            );
            let mut stamp_failed = None;
            let ops = StoreState::recreate_ops(m, id, |body| {
                let hlc = tick(&mut clock, wall_ms).unwrap_or_else(|e| {
                    stamp_failed = Some(e);
                    clock.last()
                });
                Op::new(hlc, self.store.clone(), body)
            });
            if let Some(e) = stamp_failed {
                return Err(e);
            }
            state.apply_all(&ops);
            unacked.extend(ops);
            recreated.push(id.clone());
        }
        self.save_clock_locked(&clock)?;

        let merged_ids: std::collections::BTreeSet<OpId> =
            merged_back.iter().map(|op| op.id).collect();
        unacked.extend(merged_back);
        unacked.sort_by_key(|op| (op.hlc, op.id));

        // The merged-back ops carry HLCs at or below the acknowledged mark,
        // so they are marked pending before they are written: a crash
        // between the two leaves an id with no op (dropped by the next
        // re-bootstrap), never an op nothing would push. Pending ids whose
        // op is no longer kept are dropped here.
        let pending: std::collections::BTreeSet<OpId> = unacked
            .iter()
            .map(|op| op.id)
            .filter(|id| cursors.pending_push.contains(id) || merged_ids.contains(id))
            .collect();
        if pending != cursors.pending_push {
            let mut c = self.cursors_inner()?;
            c.pending_push = pending;
            self.write_cursors_locked(&c)?;
        }
        // The kept ops are written before the server's snapshot: until it
        // is in place the device's own snapshot still holds `previous`, so
        // a crash here re-reads it (the carry folds in idempotently) rather
        // than losing what merge-back restates.
        let mdir = self.family_dir(Family::Memory);
        let old = list_family(&mdir)?;
        if !unacked.is_empty() {
            write_carry(&mdir, &unacked, self.opts.segment_bytes)?;
        }
        self.write_snapshot_locked(generation, &server)?;
        for path in old.open.iter().chain(old.closed.iter().map(|c| &c.path)) {
            remove_file(path)?;
        }
        state_file::sync_dir(&mdir);
        self.remove_snapshots_before_locked(generation)?;
        let mut c = self.cursors_inner()?;
        c.pulled_seq = Some(pulled_seq);
        self.write_cursors_locked(&c)?;

        Ok(RebootstrapOutcome {
            previous,
            state,
            unacked,
            recreated,
        })
    }
}

impl OpLog {
    /// The newest HLC the snapshot folds (`None`: no snapshot, or an
    /// empty one): a rewind cannot go back before it.
    pub fn snapshot_cut(&self) -> Result<Option<Hlc>> {
        let _g = self.lock_shared()?;
        Ok(self.read_snapshot_inner()?.and_then(|(_, s)| s.cut))
    }

    /// Rewind the memory family to its state at `cut`: the snapshot plus
    /// every op at or before `cut` become the new snapshot, and every later
    /// op is dropped (a restore to a point in time). The pull cursor is
    /// cleared, so a device re-bootstraps; pending pushes are dropped with
    /// their ops, and a device's own unsent ops at or before the cut are
    /// folded into the snapshot, where no push finds them (declared: the
    /// rewind is meant for the server). Telemetry segments are not touched.
    ///
    /// Records (`OpBody::Record`: ledger, transcript, summary, registry) are
    /// kept whatever their time, like the ledger file and the transcript
    /// copies they describe: only memories go back.
    ///
    /// Refused when the snapshot already folds ops after `cut`: they cannot
    /// be told apart from older ones. The error names the earliest time
    /// this log reaches back to.
    ///
    /// Not safe to crash in the middle (declared): the new snapshot is
    /// written before the old segments are removed, so a crash between the
    /// two folds the dropped ops back in. A restore is the only caller, and
    /// a crashed restore is done again from an empty data directory.
    pub fn rewind_to(&self, cut: Hlc) -> Result<StoreState> {
        let _g = self.lock()?;
        let snapshot = self.read_snapshot_inner()?;
        if let Some((_, snap)) = &snapshot {
            if let Some(c) = snap.cut.filter(|c| *c > cut) {
                return Err(StorageError::Validation(format!(
                    "the op log of {} folded its ops up to {} into a snapshot; it cannot \
                     go back before that time",
                    self.store,
                    hlc_time(&c)
                )));
            }
        }
        let generation = snapshot.as_ref().map_or(1, |(g, _)| g + 1);
        let (mut state, extra, old_cut) = snapshot
            .map(|(_, s)| (s.state, s.extra, s.cut))
            .unwrap_or_default();
        let read = self.read_family_inner(Family::Memory)?;
        let kept: Vec<Op> = read
            .ops
            .into_iter()
            .filter(|op| op.hlc <= cut || matches!(op.body, OpBody::Record { .. }))
            .collect();
        // What the new snapshot folds: never less than the old one did, and
        // every kept op (records included, which `max_hlc` does not see).
        let new_cut = kept.iter().map(|op| op.hlc).chain(old_cut).max();
        state.apply_all(&kept);
        state.raw.extend(read.foreign);
        let snap = Snapshot {
            v: SNAPSHOT_FORMAT_VERSION,
            store: self.store.clone(),
            cut: new_cut.max(state.max_hlc()),
            state,
            extra,
        };
        let mdir = self.family_dir(Family::Memory);
        let old = list_family(&mdir)?;
        self.write_snapshot_locked(generation, &snap)?;
        for path in old.open.iter().chain(old.closed.iter().map(|c| &c.path)) {
            remove_file(path)?;
        }
        state_file::sync_dir(&mdir);
        self.remove_snapshots_before_locked(generation)?;
        let mut c = self.cursors_inner()?;
        c.pulled_seq = None;
        c.pulled_epoch = None;
        c.pending_push.clear();
        self.write_cursors_locked(&c)?;
        Ok(snap.state)
    }
}

/// The cut of the newest snapshot in the op log at `oplog_dir`, read
/// without opening the log (it writes nothing: a backup's copy is read
/// before a restore).
pub fn snapshot_cut_in(oplog_dir: &Path) -> Result<Option<Hlc>> {
    let Some((_, path)) = list_snapshots(&oplog_dir.join("snapshot"))?.pop() else {
        return Ok(None);
    };
    let bytes = read_zst(&path, MAX_SNAPSHOT_BYTES)?;
    let snap: Snapshot = serde_json::from_slice(&bytes)
        .map_err(|e| StorageError::InvalidFormat(format!("snapshot {}: {e}", path.display())))?;
    check_snapshot_version(&snap)?;
    Ok(snap.cut)
}

/// An HLC's wall time, for messages.
pub fn hlc_time(h: &Hlc) -> String {
    i64::try_from(h.physical_ms)
        .ok()
        .and_then(chrono::DateTime::from_timestamp_millis)
        .map_or_else(|| h.to_string(), |t| t.to_rfc3339())
}

/// The snapshot key with which a server tells re-bootstrapping devices to
/// take its state as it is, without merging back what it lacks (a restore to
/// a point in time).
pub const SNAPSHOT_FOLLOW_KEY: &str = "follow";

/// Whether the server asks its devices to follow it.
pub fn follows(snap: &Snapshot) -> bool {
    snap.extra
        .get(SNAPSHOT_FOLLOW_KEY)
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

/// A snapshot in a newer format may hold state this binary would drop on
/// the next rewrite, so it is refused rather than read.
fn check_snapshot_version(snap: &Snapshot) -> Result<()> {
    if snap.v > SNAPSHOT_FORMAT_VERSION {
        return Err(StorageError::InvalidFormat(format!(
            "snapshot format {} is newer than this binary reads ({SNAPSHOT_FORMAT_VERSION}); \
             upgrade engramdb",
            snap.v
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Segment files
// ---------------------------------------------------------------------------

/// Parse `<min>_<max>_<tag>.jsonl.zst` into its max HLC.
fn closed_max(name: &str) -> Option<Hlc> {
    let stem = name.strip_suffix(".jsonl.zst")?;
    let mut parts = stem.split('_');
    let min = Hlc::from_file_key(parts.next()?)?;
    let max = Hlc::from_file_key(parts.next()?)?;
    let tag = parts.next()?;
    if parts.next().is_some() || tag.is_empty() || min > max {
        return None;
    }
    Some(max)
}

fn list_family(dir: &Path) -> Result<Listing> {
    let mut listing = Listing::default();
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(listing),
        Err(e) => return Err(e.into()),
    };
    for entry in entries {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if name.starts_with('.') {
            continue; // a temp, ours or a crashed writer's
        }
        if let Some(max) = closed_max(name) {
            listing.closed.push(ClosedSegment {
                path: entry.path(),
                max,
            });
        } else if name
            .strip_suffix(".jsonl")
            .is_some_and(|stem| Hlc::from_file_key(stem).is_some())
        {
            listing.open.push(entry.path());
        } else {
            tracing::warn!(
                "{}: unexpected file in the op log, ignored",
                entry.path().display()
            );
        }
    }
    listing.open.sort();
    listing.closed.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(listing)
}

/// Segments of a family whose newest op is before `cutoff_ms`: closed ones
/// by name, open ones by reading them.
fn old_segments(dir: &Path, cutoff_ms: u64) -> Result<Vec<PathBuf>> {
    let listing = list_family(dir)?;
    let mut out: Vec<PathBuf> = listing
        .closed
        .iter()
        .filter(|c| c.max.physical_ms < cutoff_ms)
        .map(|c| c.path.clone())
        .collect();
    for path in listing.open {
        let Some(bytes) = state_file::read_state_bytes(&path)? else {
            continue;
        };
        let ops = parse_lines(&bytes).ops;
        if ops.iter().all(|op| op.hlc.physical_ms < cutoff_ms) {
            out.push(path);
        }
    }
    Ok(out)
}

fn read_segment(path: &Path) -> Result<Vec<u8>> {
    if path.extension().is_some_and(|e| e == "zst") {
        read_zst(path, MAX_SEGMENT_BYTES)
    } else {
        Ok(state_file::read_state_bytes(path)?.unwrap_or_default())
    }
}

/// Decompress a file, refusing more than `limit` bytes of output.
fn read_zst(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let Some(file) = state_file::open_state_file_for_read(path)? else {
        return Err(StorageError::NotFound(path.display().to_string()));
    };
    let decoder = zstd::stream::Decoder::new(file)?;
    let mut out = Vec::new();
    decoder
        .take(limit + 1)
        .read_to_end(&mut out)
        .map_err(|e| StorageError::InvalidFormat(format!("{}: {e}", path.display())))?;
    if out.len() as u64 > limit {
        return Err(StorageError::InvalidFormat(format!(
            "{} decompresses to more than {limit} bytes",
            path.display()
        )));
    }
    Ok(out)
}

#[derive(Default)]
struct Parsed {
    ops: Vec<Op>,
    malformed: usize,
    foreign: Vec<String>,
}

/// Parse JSON lines. Blank lines are skipped. A line that is a JSON object
/// but not an op is `foreign`; anything else that does not parse is counted
/// as `malformed`.
fn parse_lines(bytes: &[u8]) -> Parsed {
    let mut out = Parsed::default();
    for line in bytes.split(|b| *b == b'\n') {
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        match serde_json::from_slice::<Op>(line) {
            Ok(op) => out.ops.push(op),
            Err(_) => match std::str::from_utf8(line) {
                Ok(text) if serde_json::from_str::<Map<String, Value>>(text).is_ok() => {
                    out.foreign.push(text.trim().to_string())
                }
                _ => out.malformed += 1,
            },
        }
    }
    out
}

/// Write `bytes` (the lines of `ops`) as a new closed segment.
/// Is this a segment of carried ops (tag `carry-…`)?
fn is_carry(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .and_then(|n| n.strip_suffix(".jsonl.zst"))
        .and_then(|stem| stem.rsplit('_').next())
        .is_some_and(|tag| tag.starts_with("carry-"))
}

/// Write carried ops as closed segments of at most about `segment_bytes`
/// each, so no segment outgrows the read cap however many ops a device has
/// not sent.
fn write_carry(dir: &Path, ops: &[Op], segment_bytes: u64) -> Result<()> {
    let mut start = 0;
    let mut buf = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        serde_json::to_writer(&mut buf, op)?;
        buf.push(b'\n');
        if buf.len() as u64 >= segment_bytes || i + 1 == ops.len() {
            write_closed_tagged(dir, &buf, &ops[start..=i], "carry-")?;
            buf.clear();
            start = i + 1;
        }
    }
    Ok(())
}

fn write_closed(dir: &Path, bytes: &[u8], ops: &[Op]) -> Result<PathBuf> {
    write_closed_tagged(dir, bytes, ops, "")
}

fn write_closed_tagged(dir: &Path, bytes: &[u8], ops: &[Op], prefix: &str) -> Result<PathBuf> {
    let min = ops.iter().map(|op| op.hlc).min();
    let max = ops.iter().map(|op| op.hlc).max();
    let (Some(min), Some(max)) = (min, max) else {
        return Err(StorageError::Validation(
            "a closed segment needs ops".into(),
        ));
    };
    write_closed_named(dir, bytes, min, max, prefix)
}

fn write_closed_named(
    dir: &Path,
    bytes: &[u8],
    min: Hlc,
    max: Hlc,
    prefix: &str,
) -> Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let mut encoder = zstd::stream::Encoder::new(Vec::new(), ZSTD_LEVEL)?;
    encoder.write_all(bytes)?;
    let packed = encoder.finish()?;
    let tag = uuid::Uuid::now_v7().as_u128() as u32;
    let path = dir.join(format!(
        "{}_{}_{prefix}{tag:08x}.jsonl.zst",
        min.file_key(),
        max.file_key()
    ));
    state_file::replace_state_file_if(&path, &packed, || true)?;
    Ok(path)
}

/// Close the open segment at `path`: compress it into place, then remove it.
fn rotate(path: &Path) -> Result<()> {
    let bytes = state_file::read_state_bytes(path)?.unwrap_or_default();
    let ops = parse_lines(&bytes).ops;
    let dir = path.parent().unwrap_or(Path::new("."));
    if ops.is_empty() {
        // Nothing parses (it is all torn lines): keep the bytes anyway, named
        // by the open segment's own first HLC.
        let first = path
            .file_stem()
            .and_then(|s| s.to_str())
            .and_then(Hlc::from_file_key)
            .unwrap_or_default();
        write_closed_named(dir, &bytes, first, first, "")?;
    } else {
        // The raw bytes, not a re-serialization: lines are kept exactly as
        // written, unparseable ones included.
        write_closed(dir, &bytes, &ops)?;
    }
    remove_file(path)?;
    state_file::sync_dir(dir);
    Ok(())
}

fn list_snapshots(dir: &Path) -> Result<Vec<(u64, PathBuf)>> {
    let mut out = Vec::new();
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(out),
        Err(e) => return Err(e.into()),
    };
    for entry in entries {
        let entry = entry?;
        let name = entry.file_name();
        let Some(generation) = name
            .to_str()
            .and_then(|n| n.strip_suffix(".json.zst"))
            .filter(|n| n.len() == 20 && n.bytes().all(|b| b.is_ascii_digit()))
            .and_then(|n| n.parse::<u64>().ok())
        else {
            continue;
        };
        out.push((generation, entry.path()));
    }
    out.sort();
    Ok(out)
}

fn remove_file(path: &Path) -> Result<()> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}

/// The clock file's reading: the two copies [`OpLog::save_clock_locked`]
/// writes, which must agree. Anything else is no clock: a torn write, and
/// a one-reading file from an older binary too. The clock then starts at
/// the newest HLC in the log, the same rule as for a new log.
pub(crate) fn parse_clock_line(text: &str) -> Option<Hlc> {
    let mut parts = text.split_whitespace();
    let first = parts.next()?.parse::<Hlc>().ok()?;
    let second = parts.next()?.parse::<Hlc>().ok()?;
    (parts.next().is_none() && first == second).then_some(first)
}
