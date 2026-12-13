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
//!   log's own `flock`, so two processes never rotate or compact one family
//!   at once. Reads take no lock: a closed segment appears by rename before
//!   its plain copy is removed, and the fold is idempotent, so a reader that
//!   sees both reads some ops twice and folds the same state.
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
//!   that the server has not acknowledged are copied into a new segment
//!   first, so a re-bootstrap can still push them.
//! - **Re-bootstrap** ([`OpLog::rebootstrap_at`]). A device whose pull
//!   cursor fell behind the server's oldest kept op replaces its memory log
//!   with the server's snapshot plus its own unacknowledged ops. A memory it
//!   holds that neither knows is recreated as new ops, never dropped.
//!
//! # Declared losses
//!
//! - A crash mid-append can leave a torn last line. It is skipped and
//!   counted ([`ReadOutcome::malformed`]); the op was never reported as
//!   written, because the call had not returned.
//! - Telemetry older than the window is deleted unsent (above).
//!
//! All calls are blocking file IO. From async code, run them on the blocking
//! pool.

mod state;

#[cfg(test)]
mod tests;

pub use state::{ChallengeState, LinkState, Lww, MemoryState, OrElem, Proposal, StoreState};

use crate::error::{Result, StorageError};
use crate::paths;
use crate::state_file;
use engram_types::sync::{DeviceId, Family, Hlc, HlcClock, Op, OpBody, OpId, StoreKey};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashSet;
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
    let data = paths::global_data_dir()?;
    let s = store.as_str();
    Ok(if let Some(id) = s.strip_prefix("p:") {
        data.join("projects").join(id).join("oplog")
    } else if let Some(id) = s.strip_prefix("g:") {
        data.join("groups").join(id).join("oplog")
    } else {
        data.join("global").join("oplog")
    })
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
    state_file::write_state_file(path, &format!("{id}\n"))?;
    // Two processes can race to create it; whichever rename landed last is
    // the id, so read it back.
    match state_file::read_state_file(path)? {
        Some(text) => text.trim().parse().map_err(|e| {
            StorageError::Validation(format!("{} is not a device id: {e}", path.display()))
        }),
        None => Ok(id),
    }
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
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Ops read back, with the count of lines that did not parse.
#[derive(Debug, Default)]
pub struct ReadOutcome {
    /// In file order (closed segments by name, then the open one),
    /// duplicates by id removed.
    pub ops: Vec<Op>,
    pub malformed: usize,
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
    /// Ops to push: the unacknowledged local ops that were kept, then the
    /// ops that recreate memories neither side knew.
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

    // -- clock -------------------------------------------------------------

    /// The clock, resumed from the `hlc` file. A missing or unreadable file
    /// falls back to the largest HLC in the log.
    fn load_clock_locked(&self) -> Result<HlcClock> {
        let path = self.dir.join("hlc");
        let saved = state_file::read_state_file(&path)?.and_then(|t| t.trim().parse::<Hlc>().ok());
        let last = match saved {
            Some(h) => Some(h),
            None => self.max_hlc_in_log()?,
        };
        Ok(HlcClock::resume(self.device, last))
    }

    fn max_hlc_in_log(&self) -> Result<Option<Hlc>> {
        let mut max = self.read_snapshot()?.and_then(|(_, s)| s.cut);
        for family in Family::ALL {
            for op in self.read_family(family)?.ops {
                if max.is_none_or(|m| op.hlc > m) {
                    max = Some(op.hlc);
                }
            }
        }
        Ok(max)
    }

    fn save_clock_locked(&self, clock: &HlcClock) -> Result<()> {
        state_file::write_state_file(&self.dir.join("hlc"), &format!("{}\n", clock.last()))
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
        let _g = self.lock()?;
        let mut clock = self.load_clock_locked()?;
        let ops: Vec<Op> = bodies
            .into_iter()
            .map(|b| Op::new(clock.tick(wall_ms), self.store.clone(), b))
            .collect();
        self.save_clock_locked(&clock)?;
        self.write_ops_locked(&ops)?;
        Ok(ops)
    }

    /// Append ops made elsewhere, verbatim, and move the clock past them.
    /// An op for another store is refused (nothing is written). Duplicates
    /// are harmless to the fold; the caller dedupes by id if it cares.
    pub fn append_received(&self, ops: &[Op]) -> Result<()> {
        if let Some(op) = ops.iter().find(|op| op.store != self.store) {
            return Err(StorageError::Validation(format!(
                "op {} is for store {}, not {}",
                op.id, op.store, self.store
            )));
        }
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
            if len >= self.opts.segment_bytes {
                rotate(&path)?;
            }
        }
        Ok(())
    }

    // -- reads -------------------------------------------------------------

    /// Every kept op of one family (not the snapshot).
    pub fn read_family(&self, family: Family) -> Result<ReadOutcome> {
        let listing = list_family(&self.family_dir(family))?;
        let mut out = ReadOutcome::default();
        let mut seen: HashSet<OpId> = HashSet::new();
        let mut take = |bytes: &[u8], out: &mut ReadOutcome| {
            let (ops, bad) = parse_lines(bytes);
            out.malformed += bad;
            out.ops
                .extend(ops.into_iter().filter(|op| seen.insert(op.id)));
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
    pub fn read_snapshot(&self) -> Result<Option<(u64, Snapshot)>> {
        let Some((generation, path)) = list_snapshots(&self.snapshot_dir())?.pop() else {
            return Ok(None);
        };
        let bytes = read_zst(&path, MAX_SNAPSHOT_BYTES)?;
        let snap: Snapshot = serde_json::from_slice(&bytes).map_err(|e| {
            StorageError::InvalidFormat(format!("snapshot {}: {e}", path.display()))
        })?;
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
    pub fn fold(&self) -> Result<StoreState> {
        let mut state = self
            .read_snapshot()?
            .map(|(_, s)| s.state)
            .unwrap_or_default();
        state.apply_all(&self.read_family(Family::Memory)?.ops);
        Ok(state)
    }

    /// The current state as a snapshot (what the server sends a device).
    pub fn snapshot(&self) -> Result<Snapshot> {
        let state = self.fold()?;
        Ok(Snapshot {
            v: SNAPSHOT_FORMAT_VERSION,
            store: self.store.clone(),
            cut: state.max_hlc(),
            state,
            extra: Map::new(),
        })
    }

    // -- cursors -----------------------------------------------------------

    fn cursors_path(&self) -> PathBuf {
        self.dir.join("cursors.json")
    }

    pub fn cursors(&self) -> Result<Cursors> {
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

    /// Record that the server acknowledged every local op at or before
    /// `through`. Never moves the mark backwards.
    pub fn mark_acked(&self, through: Hlc) -> Result<()> {
        let _g = self.lock()?;
        let mut c = self.cursors()?;
        if c.acked_local.is_none_or(|a| through > a) {
            c.acked_local = Some(through);
            self.write_cursors_locked(&c)?;
        }
        Ok(())
    }

    /// Record the last server sequence pulled.
    pub fn set_pulled_seq(&self, seq: u64) -> Result<()> {
        let _g = self.lock()?;
        let mut c = self.cursors()?;
        c.pulled_seq = Some(seq);
        self.write_cursors_locked(&c)
    }

    /// This device's ops the server has not acknowledged, both families, in
    /// HLC order.
    pub fn unacked_local(&self) -> Result<Vec<Op>> {
        let acked = self.cursors()?.acked_local;
        let mut out = Vec::new();
        for family in Family::ALL {
            out.extend(
                self.read_family(family)?
                    .ops
                    .into_iter()
                    .filter(|op| op.device() == self.device && Some(op.hlc) > acked),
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
        let previous = self.read_snapshot()?;
        let generation = previous.as_ref().map_or(1, |(g, _)| g + 1);
        let (mut state, mut cut) = match previous {
            Some((_, s)) => (s.state, s.cut),
            None => (StoreState::default(), None),
        };
        let acked = self.cursors()?.acked_local;
        let mut carry = Vec::new();
        let mut seen = HashSet::new();
        for path in &old {
            let bytes = read_segment(path)?;
            let (ops, bad) = parse_lines(&bytes);
            if bad > 0 {
                tracing::warn!(
                    "{}: {bad} op line(s) did not parse and are dropped by compaction",
                    path.display()
                );
            }
            for op in ops {
                if !seen.insert(op.id) {
                    continue;
                }
                report.folded_ops += 1;
                if cut.is_none_or(|c| op.hlc > c) {
                    cut = Some(op.hlc);
                }
                state.apply(&op);
                if self.opts.keep_unacked_local
                    && op.device() == self.device
                    && Some(op.hlc) > acked
                {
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
            write_closed(&mdir, &ops_to_bytes(&carry)?, &carry)?;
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
    /// is recreated with fresh ops (part of `unacked`), never dropped.
    ///
    /// Steps, each safe to crash after: the new snapshot is renamed into
    /// place (a later generation, so it wins), the kept ops are written as a
    /// new segment, the old memory segments and snapshots are deleted, and
    /// the pull cursor moves. Telemetry segments are not touched.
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
        let _g = self.lock()?;
        let snapshot = self.read_snapshot()?;
        let generation = snapshot.as_ref().map_or(1, |(g, _)| g + 1);
        let mut previous = snapshot.map(|(_, s)| s.state).unwrap_or_default();
        let memory_ops = self.read_family(Family::Memory)?.ops;
        previous.apply_all(&memory_ops);

        let acked = self.cursors()?.acked_local;
        let mut unacked: Vec<Op> = memory_ops
            .into_iter()
            .filter(|op| op.device() == self.device && Some(op.hlc) > acked)
            .collect();
        unacked.sort_by_key(|op| (op.hlc, op.id));

        let mut state = server.state.clone();
        state.apply_all(&unacked);

        let mut clock = self.load_clock_locked()?;
        if let Some(h) = server.state.max_hlc() {
            clock.observe(&h);
        }
        let mut recreated = Vec::new();
        for (id, m) in previous.live() {
            let known = state.memories.get(id).is_some_and(MemoryState::exists)
                || state.deleted.contains_key(id);
            if known {
                continue;
            }
            tracing::warn!(
                "memory {id} is in this device's log but not in the server's snapshot; \
                 pushing it again as new"
            );
            let ops = StoreState::recreate_ops(m, id, |body| {
                Op::new(clock.tick(wall_ms), self.store.clone(), body)
            });
            state.apply_all(&ops);
            unacked.extend(ops);
            recreated.push(id.clone());
        }
        self.save_clock_locked(&clock)?;

        let mdir = self.family_dir(Family::Memory);
        let old = list_family(&mdir)?;
        self.write_snapshot_locked(generation, &server)?;
        if !unacked.is_empty() {
            write_closed(&mdir, &ops_to_bytes(&unacked)?, &unacked)?;
        }
        for path in old.open.iter().chain(old.closed.iter().map(|c| &c.path)) {
            remove_file(path)?;
        }
        state_file::sync_dir(&mdir);
        self.remove_snapshots_before_locked(generation)?;
        let mut c = self.cursors()?;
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
        let (ops, _) = parse_lines(&bytes);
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

/// Parse JSON lines. Blank lines are skipped; lines that do not parse are
/// counted.
fn parse_lines(bytes: &[u8]) -> (Vec<Op>, usize) {
    let mut ops = Vec::new();
    let mut bad = 0;
    for line in bytes.split(|b| *b == b'\n') {
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        match serde_json::from_slice::<Op>(line) {
            Ok(op) => ops.push(op),
            Err(_) => bad += 1,
        }
    }
    (ops, bad)
}

fn ops_to_bytes(ops: &[Op]) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    for op in ops {
        serde_json::to_writer(&mut buf, op)?;
        buf.push(b'\n');
    }
    Ok(buf)
}

/// Write `bytes` (the lines of `ops`) as a new closed segment.
fn write_closed(dir: &Path, bytes: &[u8], ops: &[Op]) -> Result<PathBuf> {
    let min = ops.iter().map(|op| op.hlc).min();
    let max = ops.iter().map(|op| op.hlc).max();
    let (Some(min), Some(max)) = (min, max) else {
        return Err(StorageError::Validation(
            "a closed segment needs ops".into(),
        ));
    };
    write_closed_named(dir, bytes, min, max)
}

fn write_closed_named(dir: &Path, bytes: &[u8], min: Hlc, max: Hlc) -> Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let mut encoder = zstd::stream::Encoder::new(Vec::new(), ZSTD_LEVEL)?;
    encoder.write_all(bytes)?;
    let packed = encoder.finish()?;
    let tag = uuid::Uuid::now_v7().as_u128() as u32;
    let path = dir.join(format!(
        "{}_{}_{tag:08x}.jsonl.zst",
        min.file_key(),
        max.file_key()
    ));
    state_file::replace_state_file_if(&path, &packed, || true)?;
    Ok(path)
}

/// Close the open segment at `path`: compress it into place, then remove it.
fn rotate(path: &Path) -> Result<()> {
    let bytes = state_file::read_state_bytes(path)?.unwrap_or_default();
    let (ops, _) = parse_lines(&bytes);
    let dir = path.parent().unwrap_or(Path::new("."));
    if ops.is_empty() {
        // Nothing parses (it is all torn lines): keep the bytes anyway, named
        // by the open segment's own first HLC.
        let first = path
            .file_stem()
            .and_then(|s| s.to_str())
            .and_then(Hlc::from_file_key)
            .unwrap_or_default();
        write_closed_named(dir, &bytes, first, first)?;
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
