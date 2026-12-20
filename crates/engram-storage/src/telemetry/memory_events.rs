//! Per-memory usage: the `memory_events` LanceDB table and its derived
//! `memory_usage` rollup.
//!
//! Every time a memory is **returned** by a query, **injected** into an
//! agent's context by a hook, **fetched** by id, or written (created,
//! updated, challenged, …), one [`MemoryEvent`] is recorded. Events reach the
//! table two ways, exactly like hook calls ([`super::hook_events`]):
//! - **Daemon path.** Hooks the daemon serves buffer their `injected` events
//!   in memory and flush batches here (plain append: new by construction).
//! - **In-process path.** Every other writer (the CLI, the MCP server, hooks
//!   in their own process) appends a JSONL line under `.engramdb/state/`
//!   ([`super::usage`]), drained here later with `merge_insert` on `id`.
//!
//! **Where the rows live.** Each event is written to the log of the store
//! that *owns* the memory (`store_id`), not the store that asked: a group or
//! global memory surfacing in a project's query lands in the group's or the
//! global store's table. A group store's tables sit in its own
//! `groups/<id>/lancedb/`, the global store's in `global/lancedb/`, a
//! project's beside `stats_events`.
//!
//! **No schema bump.** Both tables are telemetry, created lazily on first
//! write like `hook_events`, never derived from the `.md` files and never
//! touched by the reindex that a schema migration runs. A store that predates
//! them simply has none until something is recorded; every reader treats a
//! missing table as empty.
//!
//! **Kinds and surfaces are strings on disk.** A line or row whose kind or
//! surface this binary does not know (a newer binary's) is kept and stored
//! verbatim ([`EventRow`]), and only left out of the counts. A prune folds such
//! rows into the rollup's `other_kinds` before deleting them (below). Parsing strictly
//! would make a drain delete a newer binary's events as "unreadable".
//!
//! **Three read signals, never summed.** `returned` means a memory survived
//! ranking in a query answer; `injected` that a hook rendered it into an
//! agent's context (only what fit the budget); `fetched` that someone asked
//! for it by id. They measure different things and are reported side by side.
//! Sorting by one breaks ties on the others; nothing adds them.
//!
//! **The rollup** (`memory_usage`, one row per memory) holds lifetime counts.
//! Raw events are pruned at `[stats].retention_days`; the counts survive
//! because a prune first *folds* the events it is about to delete into the
//! row's `base` and moves the row's `watermark` to the cutoff. A row's totals
//! are always `base + (raw events at or after the watermark)`, so a prune that
//! crashed between writing the rollup and deleting the raw rows counts
//! nothing twice: the leftover rows are older than the watermark and ignored.
//!
//! **Every write to either table holds one per-store lock**
//! (`memory_usage.lock`, beside the store's `lancedb/`): the insert plus the
//! refresh it triggers, the prune, and the reconcile. Each is a
//! read-modify-write of whole rollup rows, and two of them interleaving
//! (a refresh that read a row before a prune folded it, then wrote it back)
//! would put the pruned events' counts back to zero — permanently, since the
//! raw rows are gone. Under the lock a refresh copies `base` and `watermark`
//! through from a read made inside the same critical section, so it can
//! never overwrite a prune's. The drain takes its own claim lock first and
//! this one inside it; nothing takes them in the other order.
//!
//! **Bounded memory.** Every scan streams into per-memory accumulators
//! rather than collecting events: a prune scans only `ts < cutoff`, then the
//! recent window of the memories it folded, in `IN (…)` chunks; a refresh of
//! many ids runs in chunks of [`MAX_IN_LIST`]. The accumulators hold one
//! entry per memory and its distinct session ids.
//!
//! Declared approximations and losses of the rollup:
//! - **Distinct sessions across a prune are summed.** A session with events on
//!   both sides of a watermark is counted once in `base` and once in the raw
//!   window. For sessions shorter than the retention window this needs a
//!   session alive at the instant of a prune.
//! - **An event older than its own watermark when it arrives is not
//!   counted.** It is inserted, ignored by every read, and deleted by the next
//!   prune. Only a JSONL line left undrained for longer than the retention
//!   window can arrive that late.
//! - **A clock that jumps forward.** A prune never moves a watermark past the
//!   newest event it folded (plus 1 µs), so a prune run under a wrong clock
//!   cannot hide later events. Events *recorded* under a clock that was ahead
//!   still carry their future timestamps, and a later prune may fold them
//!   early.
//! - **A rollup row can lag its raw rows** when a refresh fails after its
//!   insert committed (the error is returned; the daemon only logs it). The
//!   next event for that memory, or the next maintenance pass's
//!   [`reconcile_rollup`], recomputes it. Exact reads never use the rollup's
//!   totals, only its `base` and `watermark`.
//! - **The daily series covers raw events only.** With `retention_days`
//!   shorter than the series, its oldest days read as zero.
//! - **Kinds and counters a newer binary added.** A prune folds old events of
//!   a kind this binary does not know into the row's `base` under
//!   [`OTHER_KINDS_KEY`] (`{"<kind>": n}`, counts only: no sessions, no
//!   timestamps) instead of deleting them uncounted, and every `base` key
//!   this binary's [`UsageCounts`] does not know is carried through each
//!   rewrite verbatim. A binary that learns a kind must adopt its
//!   `other_kinds` entry into its own counter; until then those counts are
//!   kept but read by nobody.
//! - **An unreadable rollup row.** A `base` that does not parse freezes its
//!   row (warned on every read): it reads as base zero (its lifetime counts
//!   are missing from reads), no refresh or prune rewrites it, and its raw
//!   events are never pruned, so nothing is destroyed and a fixed row picks
//!   up exactly where it was. Every other row works as before.
//! - Metrics do not travel with a clone and are lost with `lancedb/`. Accepted:
//!   counts are churn and never belong in the `.md` files.
//!
//! **Reads never create anything.** Every read connects through the
//! backend's `connect_existing` and opens tables without creating them, so a
//! read-only consumer leaves a store exactly as it found it. A missing
//! directory or table reads as empty; any other failure is an error, never a
//! silent zero.

use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::{Context, Result};
use chrono::{DateTime, NaiveDate, Utc};
use serde::{Deserialize, Serialize};

use super::hook_events::retention_cutoff;
use super::persistence::{is_in_memory_only, lancedb_root};
#[cfg(not(feature = "store-lmdb"))]
use crate::backend::lance::telemetry::memory_events as lance;
#[cfg(feature = "store-lmdb")]
use crate::backend::lmdb::telemetry_api::memory_events as lance;
use crate::write_lock::{acquire_lock_file, WriteLockGuard};

/// Raw event table, in the owning store's `lancedb/` directory.
pub const MEMORY_EVENTS_TABLE: &str = "memory_events";

/// Per-memory rollup table, beside [`MEMORY_EVENTS_TABLE`].
pub const MEMORY_USAGE_TABLE: &str = "memory_usage";

/// Days in the series [`load_daily_series`] returns by default.
pub const SERIES_DAYS: u32 = 30;

/// The most ids one `IN (…)` filter names; longer lists run in chunks.
pub const MAX_IN_LIST: usize = 512;

/// The per-store lock every write to the two tables holds (module docs).
const ROLLUP_LOCK_FILE: &str = "memory_usage.lock";

/// What happened to a memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UsageKind {
    /// Survived ranking in a query answer (MCP and CLI `query`).
    Returned,
    /// Rendered into an agent's context by a hook (what fit the budget).
    Injected,
    /// Opened explicitly by id (MCP and CLI `get`).
    Fetched,
    Created,
    Updated,
    Challenged,
    Resolved,
    Verified,
    Promoted,
    /// Folded into a new memory; `related_id` names it.
    Merged,
    Deleted,
    /// Reserved for typed edges (phase 3); nothing records it yet.
    Linked,
}

impl UsageKind {
    pub const ALL: [UsageKind; 12] = [
        Self::Returned,
        Self::Injected,
        Self::Fetched,
        Self::Created,
        Self::Updated,
        Self::Challenged,
        Self::Resolved,
        Self::Verified,
        Self::Promoted,
        Self::Merged,
        Self::Deleted,
        Self::Linked,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Returned => "returned",
            Self::Injected => "injected",
            Self::Fetched => "fetched",
            Self::Created => "created",
            Self::Updated => "updated",
            Self::Challenged => "challenged",
            Self::Resolved => "resolved",
            Self::Verified => "verified",
            Self::Promoted => "promoted",
            Self::Merged => "merged",
            Self::Deleted => "deleted",
            Self::Linked => "linked",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.as_str() == s)
    }

    /// One of the three read signals.
    pub fn is_read(&self) -> bool {
        matches!(self, Self::Returned | Self::Injected | Self::Fetched)
    }
}

/// Which front end recorded an event.
///
/// Hooks keep their hook surface whichever process ran them: *where* a hook
/// ran is a latency question `hook_events` already answers. `daemon` is
/// accepted for rows a future daemon-originated writer may add.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Surface {
    #[serde(rename = "mcp")]
    Mcp,
    #[serde(rename = "cli")]
    Cli,
    #[serde(rename = "hook:session_start")]
    HookSessionStart,
    #[serde(rename = "hook:prompt")]
    HookPrompt,
    #[serde(rename = "hook:pre_tool")]
    HookPreTool,
    #[serde(rename = "daemon")]
    Daemon,
    /// The throttled lifecycle pass (auto-promotion), and the automatic
    /// edge proposers that run after an embed (`ops::link_proposals`).
    #[serde(rename = "maintenance")]
    Maintenance,
    /// `engramdb dashboard`'s edge review (confirm / reject), behind
    /// `--allow-writes`. Its reads record nothing.
    #[serde(rename = "dashboard")]
    Dashboard,
}

impl Surface {
    pub const ALL: [Surface; 8] = [
        Self::Mcp,
        Self::Cli,
        Self::HookSessionStart,
        Self::HookPrompt,
        Self::HookPreTool,
        Self::Daemon,
        Self::Maintenance,
        Self::Dashboard,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Mcp => "mcp",
            Self::Cli => "cli",
            Self::HookSessionStart => "hook:session_start",
            Self::HookPrompt => "hook:prompt",
            Self::HookPreTool => "hook:pre_tool",
            Self::Daemon => "daemon",
            Self::Maintenance => "maintenance",
            Self::Dashboard => "dashboard",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.as_str() == s)
    }
}

/// One usage event: a row of `memory_events` and a line of the JSONL log.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryEvent {
    /// UUID v7, unique per event: the drain's dedupe key.
    pub id: String,
    pub ts: DateTime<Utc>,
    /// The memory's full id.
    pub memory_id: String,
    /// The store that owns the memory (and whose log holds this event).
    pub store_id: String,
    pub kind: UsageKind,
    pub surface: Surface,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// 1-based position in a query answer (`returned`, `injected`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank: Option<u32>,
    /// The memory's score in that answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
    /// `rank` or `filter`, for `returned`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query_mode: Option<String>,
    /// The other memory involved: the new memory for `merged`, the successor
    /// for an invalidating `resolved`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub related_id: Option<String>,
}

impl MemoryEvent {
    /// A new event stamped now, with a fresh id.
    pub fn new(memory_id: &str, store_id: &str, kind: UsageKind, surface: Surface) -> Self {
        Self {
            id: uuid::Uuid::now_v7().to_string(),
            ts: Utc::now(),
            memory_id: memory_id.to_string(),
            store_id: store_id.to_string(),
            kind,
            surface,
            session_id: None,
            rank: None,
            score: None,
            query_mode: None,
            related_id: None,
        }
    }

    /// Attach a session id; empty ids are dropped.
    pub fn with_session(mut self, session_id: Option<&str>) -> Self {
        self.session_id = session_id.filter(|s| !s.is_empty()).map(str::to_owned);
        self
    }

    /// Attach a 1-based rank and a score. A non-finite score is dropped: JSON
    /// has no NaN, and a line that does not parse costs the whole event.
    pub fn with_rank(mut self, rank: usize, score: f64) -> Self {
        self.rank = u32::try_from(rank).ok();
        self.score = score.is_finite().then_some(score);
        self
    }

    pub fn with_query_mode(mut self, mode: &str) -> Self {
        self.query_mode = Some(mode.to_string());
        self
    }

    pub fn with_related(mut self, related_id: Option<&str>) -> Self {
        self.related_id = related_id.map(str::to_owned);
        self
    }
}

/// An event as stored: a `memory_events` row, and what the drain reads off a
/// JSONL line. Kind and surface stay strings, so a line written by a newer
/// binary (a kind or surface this one does not know) is stored verbatim
/// instead of being dropped as unreadable. Unknown fields are ignored.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EventRow {
    pub id: String,
    pub ts: DateTime<Utc>,
    pub memory_id: String,
    pub store_id: String,
    pub kind: String,
    pub surface: String,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub rank: Option<u32>,
    #[serde(default)]
    pub score: Option<f64>,
    #[serde(default)]
    pub query_mode: Option<String>,
    #[serde(default)]
    pub related_id: Option<String>,
}

impl From<&MemoryEvent> for EventRow {
    fn from(e: &MemoryEvent) -> Self {
        Self {
            id: e.id.clone(),
            ts: e.ts,
            memory_id: e.memory_id.clone(),
            store_id: e.store_id.clone(),
            kind: e.kind.as_str().to_string(),
            surface: e.surface.as_str().to_string(),
            session_id: e.session_id.clone(),
            rank: e.rank,
            score: e.score,
            query_mode: e.query_mode.clone(),
            related_id: e.related_id.clone(),
        }
    }
}

impl EventRow {
    /// The kind, when this binary knows it. Rows of an unknown kind are kept
    /// in the table but left out of every count.
    pub fn known_kind(&self) -> Option<UsageKind> {
        UsageKind::parse(&self.kind)
    }

    /// The typed event, when both kind and surface are known.
    pub fn to_event(&self) -> Option<MemoryEvent> {
        Some(MemoryEvent {
            id: self.id.clone(),
            ts: self.ts,
            memory_id: self.memory_id.clone(),
            store_id: self.store_id.clone(),
            kind: self.known_kind()?,
            surface: Surface::parse(&self.surface)?,
            session_id: self.session_id.clone(),
            rank: self.rank,
            score: self.score,
            query_mode: self.query_mode.clone(),
            related_id: self.related_id.clone(),
        })
    }
}

// ---------------------------------------------------------------------------
// Counts
// ---------------------------------------------------------------------------

/// Lifetime usage of one memory. The read signals are kept apart.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct UsageCounts {
    pub returned: u64,
    pub injected: u64,
    pub fetched: u64,
    /// Distinct sessions with a `returned` event.
    pub returned_sessions: u64,
    /// Distinct sessions with an `injected` event.
    pub injected_sessions: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_returned_at: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_injected_at: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_fetched_at: Option<DateTime<Utc>>,
    /// `updated` events.
    pub updated: u64,
    /// `challenged` events.
    pub challenged: u64,
    /// Newest write of any kind (created, updated, challenged, …).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_written_at: Option<DateTime<Utc>>,
}

pub(crate) fn max_ts(a: Option<DateTime<Utc>>, b: Option<DateTime<Utc>>) -> Option<DateTime<Utc>> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (x, None) => x,
        (None, y) => y,
    }
}

impl UsageCounts {
    /// Add `other` (counts summed, timestamps maxed).
    pub fn merge(&mut self, other: &UsageCounts) {
        self.returned += other.returned;
        self.injected += other.injected;
        self.fetched += other.fetched;
        self.returned_sessions += other.returned_sessions;
        self.injected_sessions += other.injected_sessions;
        self.last_returned_at = max_ts(self.last_returned_at, other.last_returned_at);
        self.last_injected_at = max_ts(self.last_injected_at, other.last_injected_at);
        self.last_fetched_at = max_ts(self.last_fetched_at, other.last_fetched_at);
        self.updated += other.updated;
        self.challenged += other.challenged;
        self.last_written_at = max_ts(self.last_written_at, other.last_written_at);
    }

    pub fn is_empty(&self) -> bool {
        *self == UsageCounts::default()
    }
}

/// Counts for one memory with the session sets kept, so events from several
/// sources (raw table, JSONL) combine without counting a session twice.
#[derive(Debug, Clone, Default)]
pub struct UsageAccumulator {
    counts: UsageCounts,
    returned_sessions: HashSet<String>,
    injected_sessions: HashSet<String>,
}

impl UsageAccumulator {
    pub fn add(&mut self, kind: UsageKind, ts: DateTime<Utc>, session_id: Option<&str>) {
        let c = &mut self.counts;
        match kind {
            UsageKind::Returned => {
                c.returned += 1;
                c.last_returned_at = max_ts(c.last_returned_at, Some(ts));
                if let Some(s) = session_id {
                    self.returned_sessions.insert(s.to_string());
                }
            }
            UsageKind::Injected => {
                c.injected += 1;
                c.last_injected_at = max_ts(c.last_injected_at, Some(ts));
                if let Some(s) = session_id {
                    self.injected_sessions.insert(s.to_string());
                }
            }
            UsageKind::Fetched => {
                c.fetched += 1;
                c.last_fetched_at = max_ts(c.last_fetched_at, Some(ts));
            }
            write => {
                match write {
                    UsageKind::Updated => c.updated += 1,
                    UsageKind::Challenged => c.challenged += 1,
                    _ => {}
                }
                c.last_written_at = max_ts(c.last_written_at, Some(ts));
            }
        }
    }

    pub fn is_empty(&self) -> bool {
        self.counts.is_empty()
    }

    /// The counts, with the session sets turned into numbers.
    pub fn finish(&self) -> UsageCounts {
        let mut c = self.counts.clone();
        c.returned_sessions = self.returned_sessions.len() as u64;
        c.injected_sessions = self.injected_sessions.len() as u64;
        c
    }

    /// The distinct sessions with a `returned` event.
    pub fn returned_session_ids(&self) -> &HashSet<String> {
        &self.returned_sessions
    }
}

/// Usage of one memory, as the read API returns it.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct MemoryUsage {
    pub memory_id: String,
    pub store_id: String,
    #[serde(flatten)]
    pub counts: UsageCounts,
}

/// One day of usage for a memory or a store (UTC days).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct DailyUsage {
    pub day: NaiveDate,
    pub returned: u64,
    pub injected: u64,
    pub fetched: u64,
    /// Write events of every kind.
    pub writes: u64,
}

/// A dense daily series: one entry per day, oldest first, zeros included.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct DailySeries {
    pub days: Vec<DailyUsage>,
}

impl DailySeries {
    /// `days` zeroed entries ending at `today`.
    pub fn empty(days: u32, today: NaiveDate) -> Self {
        let days = (0..days.max(1))
            .rev()
            .map(|back| DailyUsage {
                day: today - chrono::Duration::days(back as i64),
                ..Default::default()
            })
            .collect();
        Self { days }
    }

    /// Count one event; events outside the series are ignored.
    pub fn add(&mut self, kind: UsageKind, ts: DateTime<Utc>) {
        let day = ts.date_naive();
        let Some(first) = self.days.first().map(|d| d.day) else {
            return;
        };
        let idx = (day - first).num_days();
        if idx < 0 {
            return;
        }
        let Some(slot) = self.days.get_mut(idx as usize) else {
            return;
        };
        match kind {
            UsageKind::Returned => slot.returned += 1,
            UsageKind::Injected => slot.injected += 1,
            UsageKind::Fetched => slot.fetched += 1,
            _ => slot.writes += 1,
        }
    }
}

// ---------------------------------------------------------------------------
// Rollup lock and rows
// ---------------------------------------------------------------------------

/// `ts` truncated to the column's precision. Every instant compared against
/// stored timestamps (cutoffs, watermarks) goes through this once, so the
/// Rust comparison and the SQL one (`ts_literal` prints microseconds) agree.
pub(crate) fn trunc_us(ts: DateTime<Utc>) -> DateTime<Utc> {
    DateTime::<Utc>::from_timestamp_micros(ts.timestamp_micros()).unwrap_or(ts)
}

/// Take the store's rollup lock. The store's data directory must exist (it
/// is created by `MemoryStore::init`); the lock never creates it.
pub(crate) async fn rollup_lock(store_id: &str) -> Result<WriteLockGuard> {
    let root = lancedb_root(store_id)?;
    let data = root
        .parent()
        .with_context(|| format!("{} has no parent", root.display()))?;
    if !data.is_dir() {
        anyhow::bail!(
            "usage stats: store {store_id} has no data directory at {}",
            data.display()
        );
    }
    Ok(acquire_lock_file(data.join(ROLLUP_LOCK_FILE)).await?)
}

/// The rollup lock, for a backup that reads `memory_events` and
/// `memory_usage` as one consistent pair (`crate::backup_tables`).
pub(crate) async fn rollup_lock_for_backup(store_id: &str) -> Result<WriteLockGuard> {
    rollup_lock(store_id).await
}

#[cfg(test)]
pub(crate) mod test_pause {
    //! A pause point inside a refresh, after it read the rollup rows and
    //! before it writes them: the one window the rollup lock exists to close.
    use std::collections::HashMap;
    use std::sync::{Arc, LazyLock, Mutex};
    use tokio::sync::Notify;

    type Pair = (Arc<Notify>, Arc<Notify>);
    static ARMED: LazyLock<Mutex<HashMap<String, Pair>>> = LazyLock::new(Default::default);

    /// Arm the pause for `store_id`: returns (reached, resume).
    #[cfg_attr(feature = "store-lmdb", allow(dead_code))]
    pub(crate) fn arm(store_id: &str) -> Pair {
        let pair = (Arc::new(Notify::new()), Arc::new(Notify::new()));
        ARMED
            .lock()
            .unwrap()
            .insert(store_id.to_string(), pair.clone());
        pair
    }

    pub(crate) async fn point(store_id: &str) {
        let pair = ARMED.lock().unwrap().remove(store_id);
        if let Some((reached, resume)) = pair {
            reached.notify_one();
            resume.notified().await;
        }
    }
}

/// A rollup row as stored.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct RollupRow {
    pub(crate) store_id: String,
    pub(crate) totals: UsageCounts,
    pub(crate) watermark: Option<DateTime<Utc>>,
    pub(crate) base: UsageCounts,
    /// The keys of the stored `base` JSON this binary's [`UsageCounts`] does
    /// not know (a newer binary's counters, and [`OTHER_KINDS_KEY`]), carried
    /// through every rewrite verbatim.
    pub(crate) base_extra: serde_json::Map<String, serde_json::Value>,
    /// The stored `base` did not parse. Its counts are unknown, so the row is
    /// read as base zero, never rewritten, and its raw events never pruned
    /// (module docs, "An unreadable rollup row").
    pub(crate) base_unreadable: bool,
}

/// Key, inside a rollup row's `base` JSON, of the lifetime counts of event
/// kinds this binary does not know, by kind string: `{"<kind>": n}`. A prune
/// folds such events here instead of deleting them uncounted; a binary that
/// learns a kind adopts its entry from here into its own counter.
pub const OTHER_KINDS_KEY: &str = "other_kinds";

/// The JSON keys [`UsageCounts`] reads and writes (all of them, including
/// the optional ones it omits when empty).
const USAGE_COUNTS_KEYS: &[&str] = &[
    "returned",
    "injected",
    "fetched",
    "returned_sessions",
    "injected_sessions",
    "last_returned_at",
    "last_injected_at",
    "last_fetched_at",
    "updated",
    "challenged",
    "last_written_at",
];

/// Parse a stored `base`: the counts this binary knows, and every other key
/// verbatim.
pub(crate) fn parse_base(
    text: &str,
) -> Result<(UsageCounts, serde_json::Map<String, serde_json::Value>)> {
    let value: serde_json::Value = serde_json::from_str(text)?;
    let counts: UsageCounts = serde_json::from_value(value.clone())?;
    let mut extra = match value {
        serde_json::Value::Object(map) => map,
        _ => anyhow::bail!("base is not an object"),
    };
    extra.retain(|k, _| !USAGE_COUNTS_KEYS.contains(&k.as_str()));
    Ok((counts, extra))
}

/// The `base` JSON to store for `row`, or `None` when there is nothing.
pub(crate) fn base_text(row: &RollupRow) -> Option<String> {
    if row.base.is_empty() && row.base_extra.is_empty() {
        return None;
    }
    let mut value = serde_json::to_value(&row.base).ok()?;
    if let serde_json::Value::Object(map) = &mut value {
        for (k, v) in &row.base_extra {
            map.entry(k.clone()).or_insert_with(|| v.clone());
        }
    }
    serde_json::to_string(&value).ok()
}

impl RollupRow {
    pub(crate) fn new(store_id: &str) -> Self {
        Self {
            store_id: store_id.to_string(),
            ..Default::default()
        }
    }
}

/// A raw event, as much of it as the reads need. Only known kinds.
#[derive(Debug, Clone)]
pub(crate) struct RawEvent {
    pub memory_id: String,
    pub kind: UsageKind,
    pub ts: DateTime<Utc>,
    pub session_id: Option<String>,
}

/// Add `e` to its memory's accumulator unless it is older than that
/// memory's watermark.
pub(crate) fn fold(
    accs: &mut HashMap<String, UsageAccumulator>,
    e: RawEvent,
    watermark: Option<DateTime<Utc>>,
) {
    if watermark.is_some_and(|w| e.ts < w) {
        return;
    }
    accs.entry(e.memory_id)
        .or_default()
        .add(e.kind, e.ts, e.session_id.as_deref());
}

/// Write `events` to the store's `memory_events` table, then refresh the
/// rollup rows of the memories they name.
///
/// `dedupe = false` is a plain append, for rows that are new by construction
/// (the daemon's own buffer). `dedupe = true` inserts only ids the table does
/// not hold yet, for re-ingestable sources (the JSONL drain). The rollup is
/// recomputed from the raw rows, never incremented, so ingesting the same
/// events twice cannot count them twice.
///
/// Errors (including "this store has no data directory") are returned;
/// telemetry callers log them and carry on.
pub async fn ingest_memory_events(
    store_id: &str,
    events: &[MemoryEvent],
    dedupe: bool,
) -> Result<()> {
    let rows: Vec<EventRow> = events.iter().map(EventRow::from).collect();
    ingest_rows(store_id, &rows, dedupe).await
}

/// [`ingest_memory_events`] for rows as stored, unknown kinds included.
pub async fn ingest_rows(store_id: &str, rows: &[EventRow], dedupe: bool) -> Result<()> {
    if rows.is_empty() || is_in_memory_only(store_id) {
        return Ok(());
    }
    lance::ingest_rows(store_id, rows, dedupe).await
}

/// Recompute rollup rows from `base + raw events at or after the
/// watermark`, for `ids`. Takes the rollup lock.
pub async fn refresh_rollup(store_id: &str, ids: &[String]) -> Result<()> {
    refresh_entry(store_id, Some(ids)).await
}

/// Recompute every rollup row of the store from its raw rows, writing only
/// rows whose totals disagree: the repair for a refresh that failed after
/// its insert committed. Streams the raw window into per-memory
/// accumulators. The maintenance pass runs it after the prune.
pub async fn reconcile_rollup(store_id: &str) -> Result<()> {
    refresh_entry(store_id, None).await
}

async fn refresh_entry(store_id: &str, ids: Option<&[String]>) -> Result<()> {
    if is_in_memory_only(store_id) {
        return Ok(());
    }
    lance::refresh(store_id, ids).await
}

/// Delete raw events older than `retention_days`, after folding them into
/// the rollup so lifetime counts survive (see the module docs for why the
/// fold-then-delete order counts nothing twice).
pub async fn prune_memory_events(store_id: &str, retention_days: u64) -> Result<()> {
    if is_in_memory_only(store_id) {
        return Ok(());
    }
    let Some(cutoff) = retention_cutoff(Some(retention_days), Utc::now()) else {
        return Ok(());
    };
    lance::prune_at(store_id, cutoff).await
}

/// Add `kinds` (unknown kind → count) into a base's [`OTHER_KINDS_KEY`]
/// object. An entry (or the whole key) that is not what this binary writes
/// belongs to another binary: it is left as it is, never overwritten.
pub(crate) fn fold_other_kinds(
    extra: &mut serde_json::Map<String, serde_json::Value>,
    kinds: &BTreeMap<String, u64>,
) {
    let slot = extra
        .entry(OTHER_KINDS_KEY.to_string())
        .or_insert_with(|| serde_json::Value::Object(Default::default()));
    let serde_json::Value::Object(map) = slot else {
        tracing::warn!("memory_usage: base.{OTHER_KINDS_KEY} is not an object; left as it is");
        return;
    };
    for (kind, n) in kinds {
        let entry = map
            .entry(kind.clone())
            .or_insert_with(|| serde_json::Value::from(0u64));
        if let Some(cur) = entry.as_u64() {
            *entry = serde_json::Value::from(cur.saturating_add(*n));
        }
    }
}

/// Compact both tables. Best-effort, like the other telemetry tables.
pub async fn optimize_memory_events(store_id: &str) -> Result<()> {
    if is_in_memory_only(store_id) {
        return Ok(());
    }
    lance::optimize(store_id).await
}

// ---------------------------------------------------------------------------
// Reads
// ---------------------------------------------------------------------------

/// Exact per-memory state read from the tables: the folded base, the
/// watermark, and the raw window as an accumulator (so a caller can add
/// events from another source without counting a session twice).
#[derive(Debug, Default)]
pub struct TableUsage {
    pub by_memory: HashMap<String, (UsageCounts, Option<DateTime<Utc>>, UsageAccumulator)>,
}

impl TableUsage {
    /// Add an event not yet in the table. Ignored when older than the
    /// memory's watermark, exactly as the table's own reads ignore it.
    pub fn add(
        &mut self,
        memory_id: &str,
        kind: UsageKind,
        ts: DateTime<Utc>,
        session_id: Option<&str>,
    ) {
        let entry = self.by_memory.entry(memory_id.to_string()).or_default();
        if entry.1.is_some_and(|w| ts < w) {
            return;
        }
        entry.2.add(kind, ts, session_id);
    }

    /// Final counts per memory.
    pub fn finish(&self, store_id: &str) -> BTreeMap<String, MemoryUsage> {
        self.by_memory
            .iter()
            .map(|(id, (base, _, acc))| {
                let mut counts = base.clone();
                counts.merge(&acc.finish());
                (
                    id.clone(),
                    MemoryUsage {
                        memory_id: id.clone(),
                        store_id: store_id.to_string(),
                        counts,
                    },
                )
            })
            .collect()
    }
}

/// Read usage from the tables: for `memory` alone, or for every memory with
/// a row or an event. Exact (sessions are counted from the raw window, not
/// taken from the rollup's totals). A store without the tables reads empty.
/// The whole-store form scans the whole raw window; prefer
/// [`load_rollup_entries`] for a view of every memory.
pub async fn load_table_usage(store_id: &str, memory: Option<&str>) -> Result<TableUsage> {
    if is_in_memory_only(store_id) {
        return Ok(TableUsage::default());
    }
    lance::load_table_usage(store_id, memory).await
}

/// One rollup row as a read sees it: the totals as of the last refresh,
/// and the watermark below which an event is already counted (or ignored).
#[derive(Debug, Clone, PartialEq)]
pub struct RollupEntry {
    pub usage: MemoryUsage,
    pub watermark: Option<DateTime<Utc>>,
}

/// Every rollup row of the store: one row per memory, no raw scan. The
/// cheap read for a view of every memory at once; current to the last
/// drain or flush.
pub async fn load_rollup_entries(store_id: &str) -> Result<BTreeMap<String, RollupEntry>> {
    if is_in_memory_only(store_id) {
        return Ok(BTreeMap::new());
    }
    lance::load_rollup_entries(store_id).await
}

/// The rollup's totals as of the last drain, without raw events or the JSONL.
pub async fn load_rollup(store_id: &str) -> Result<BTreeMap<String, MemoryUsage>> {
    Ok(load_rollup_entries(store_id)
        .await?
        .into_iter()
        .map(|(id, e)| (id, e.usage))
        .collect())
}

/// Raw events from the table for a daily series: for `memory`, or the whole
/// store, from the series' first day on.
pub async fn load_series_table(
    store_id: &str,
    memory: Option<&str>,
    series: &mut DailySeries,
) -> Result<()> {
    if is_in_memory_only(store_id) {
        return Ok(());
    }
    lance::load_series(store_id, memory, series).await
}

/// The distinct sessions per memory with a `returned` event at or after
/// `since`, from the table. Used by the §11.3 promotion pass.
pub async fn returned_sessions_table(
    store_id: &str,
    since: Option<DateTime<Utc>>,
) -> Result<HashMap<String, HashSet<String>>> {
    if is_in_memory_only(store_id) {
        return Ok(HashMap::new());
    }
    lance::returned_sessions(store_id, since).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_and_surfaces_round_trip_their_names() {
        for k in UsageKind::ALL {
            assert_eq!(UsageKind::parse(k.as_str()), Some(k));
            let json = serde_json::to_string(&k).unwrap();
            assert_eq!(json, format!("\"{}\"", k.as_str()));
        }
        for s in Surface::ALL {
            assert_eq!(Surface::parse(s.as_str()), Some(s));
            let json = serde_json::to_string(&s).unwrap();
            assert_eq!(json, format!("\"{}\"", s.as_str()));
        }
    }

    #[test]
    fn non_finite_scores_are_dropped_and_lines_stay_parseable() {
        let e = MemoryEvent::new("m", "s", UsageKind::Returned, Surface::Mcp)
            .with_rank(1, f64::NAN)
            .with_session(Some(""));
        assert_eq!(e.score, None);
        assert_eq!(e.session_id, None);
        let line = serde_json::to_string(&e).unwrap();
        assert_eq!(serde_json::from_str::<MemoryEvent>(&line).unwrap(), e);
    }

    #[test]
    fn accumulator_keeps_signals_apart_and_sessions_distinct() {
        let now = Utc::now();
        let mut acc = UsageAccumulator::default();
        acc.add(UsageKind::Returned, now, Some("a"));
        acc.add(UsageKind::Returned, now, Some("a"));
        acc.add(UsageKind::Returned, now, Some("b"));
        acc.add(UsageKind::Injected, now, Some("a"));
        acc.add(UsageKind::Fetched, now, None);
        acc.add(UsageKind::Updated, now, None);
        acc.add(UsageKind::Challenged, now, None);
        acc.add(UsageKind::Created, now, None);
        let c = acc.finish();
        assert_eq!((c.returned, c.injected, c.fetched), (3, 1, 1));
        assert_eq!((c.returned_sessions, c.injected_sessions), (2, 1));
        assert_eq!((c.updated, c.challenged), (1, 1));
        assert_eq!(c.last_written_at, Some(now));
    }

    #[test]
    fn daily_series_is_dense_and_ignores_out_of_range_events() {
        let today = Utc::now().date_naive();
        let mut s = DailySeries::empty(3, today);
        assert_eq!(s.days.len(), 3);
        assert_eq!(s.days[2].day, today);
        s.add(UsageKind::Fetched, Utc::now());
        s.add(UsageKind::Created, Utc::now() - chrono::Duration::days(2));
        s.add(UsageKind::Fetched, Utc::now() - chrono::Duration::days(5));
        s.add(UsageKind::Fetched, Utc::now() + chrono::Duration::days(2));
        assert_eq!(s.days[2].fetched, 1);
        assert_eq!(s.days[0].writes, 1);
        assert_eq!(s.days.iter().map(|d| d.fetched).sum::<u64>(), 1);
    }

    #[test]
    fn usage_counts_keys_list_every_field() {
        let now = Some(Utc::now());
        let full = UsageCounts {
            last_returned_at: now,
            last_injected_at: now,
            last_fetched_at: now,
            last_written_at: now,
            ..Default::default()
        };
        let serde_json::Value::Object(map) = serde_json::to_value(&full).unwrap() else {
            panic!("not an object");
        };
        let mut keys: Vec<&str> = map.keys().map(String::as_str).collect();
        keys.sort();
        let mut want = USAGE_COUNTS_KEYS.to_vec();
        want.sort();
        assert_eq!(keys, want);
    }
}
