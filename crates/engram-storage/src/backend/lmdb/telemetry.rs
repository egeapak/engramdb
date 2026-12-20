//! The telemetry tables on LMDB: what `backend::lance::telemetry` does for
//! `memory_events` + `memory_usage`, `hook_events`, `stats_events` and
//! `daemon_metrics`, over the databases of `db/telemetry/`. The rows, and the
//! rules they follow, are in [`crate::telemetry`].
//!
//! Every event table is keyed by time first: [`codec::event_key`], the
//! timestamp in microseconds (sign-flipped, big-endian) followed by the
//! event's id, so a retention prune, a recency read and a daily series are
//! one key range. A key is unique per event: the drains' dedupe (`id` in
//! Lance's `merge_insert`) is "is this key there". `stats_events` and
//! `daemon_metrics` rows have no id, so each gets 16 random bytes.
//!
//! `memory_event_ix` indexes the usage events by memory: the key is
//! [`tag_prefix`]`(memory_id)`, then the event's own key, and the value is
//! empty. A per-memory read is one prefix scan of it. The rollup
//! (`memory_usage`) is keyed by memory id.
//!
//! **One transaction per operation.** An ingest and the refresh of the
//! rollup rows it touches, a full refresh, and a prune (rollup rewrite and
//! raw delete) each run in one write transaction. LMDB runs one writer at a
//! time across processes, so a refresh can never read a rollup row before a
//! prune folds it and write it back after: the interleaving Lance needs the
//! `memory_usage.lock` for (`a_prune_cannot_interleave_with_a_refresh`) cannot
//! happen here. The lock is still the caller's to take, as on Lance, since
//! the rule for every backend is the same.
//!
//! Timestamps keep Lance's precision: microseconds, from the key. Declared
//! losses: an event whose id makes a key over LMDB's 511-byte limit is not
//! stored (warned; ids are UUIDs), nor is a usage event whose memory id
//! cannot key a rollup row (over 511 bytes or empty; warned), since its
//! counts would be lost at the next prune; and a prune leaves every frozen
//! memory's raw events (Lance prunes nothing at all past [`MAX_IN_LIST`]
//! frozen rows). Declared difference: the dedupe is on the key, time and id
//! together, where Lance's is on the id alone, so a re-sent event with the
//! same id at another time is stored twice. The drains re-send a line as it
//! was written, with its own time, so this does not happen there.
//! `optimize` is a no-op here: an environment is compacted by maintenance.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Bound;
use std::path::Path;

use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use heed::{RoTxn, RwTxn};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use super::codec::{self, event_key, time_key, time_of_key};
use super::env::{Db, LmdbEnv, Tables};
use super::export::{checked_line, parse_lines, IdJson, TableExport};
use super::memories::{get_id, key_str, MAX_KEY_BYTES};
use super::rows::tag_prefix;
use super::spec::TELEMETRY;
use crate::telemetry::collector::{EventRow as StatRow, EventType};
use crate::telemetry::daemon_metrics::{MetricsSnapshot, PersistedMetrics};
use crate::telemetry::hook_events::{retention_cutoff, Groups, HookEvent, HookPath};
use crate::telemetry::memory_events::{
    base_text, fold, fold_other_kinds, max_ts, parse_base, trunc_us, DailySeries, EventRow,
    MemoryUsage, RawEvent, RollupEntry, RollupRow, TableUsage, UsageAccumulator, UsageCounts,
    UsageKind, MAX_IN_LIST,
};

const MEMORY_EVENTS: &str = "memory_events";
const MEMORY_EVENT_IX: &str = "memory_event_ix";
const MEMORY_USAGE: &str = "memory_usage";
const HOOK_EVENTS: &str = "hook_events";
const STATS_EVENTS: &str = "stats_events";
const DAEMON_METRICS: &str = "daemon_metrics";

/// Snapshot rows older than this are deleted on every persist, as on Lance.
const SNAPSHOT_RETENTION_DAYS: i64 = 30;

#[derive(Clone, Copy)]
struct Dbs {
    memory_events: Db,
    memory_event_ix: Db,
    memory_usage: Db,
    hook_events: Db,
    stats_events: Db,
    daemon_metrics: Db,
}

impl Dbs {
    fn of(t: &Tables) -> Option<Dbs> {
        Some(Dbs {
            memory_events: t.get(MEMORY_EVENTS)?,
            memory_event_ix: t.get(MEMORY_EVENT_IX)?,
            memory_usage: t.get(MEMORY_USAGE)?,
            hook_events: t.get(HOOK_EVENTS)?,
            stats_events: t.get(STATS_EVENTS)?,
            daemon_metrics: t.get(DAEMON_METRICS)?,
        })
    }

    fn need(t: &Tables) -> heed::Result<Dbs> {
        Dbs::of(t)
            .ok_or_else(|| heed::Error::Decoding("the telemetry environment is not set up".into()))
    }
}

fn micros(ts: DateTime<Utc>) -> i64 {
    ts.timestamp_micros()
}

fn at_micros(m: i64) -> Option<DateTime<Utc>> {
    DateTime::<Utc>::from_timestamp_micros(m)
}

/// The key of an event with `id` at `ts`, or `None` (warned) when it would
/// pass LMDB's key limit or `id` is empty.
fn checked_event_key(table: &str, ts: DateTime<Utc>, id: &str) -> Option<Vec<u8>> {
    if id.is_empty() || 8 + id.len() > MAX_KEY_BYTES {
        tracing::warn!(
            "{table}: an event id of {} bytes cannot be an LMDB key; the event is not stored",
            id.len()
        );
        return None;
    }
    Some(event_key(micros(ts), id.as_bytes()))
}

fn ix_key(memory_id: &str, event_key: &[u8]) -> Vec<u8> {
    let mut key = tag_prefix(memory_id);
    key.extend_from_slice(event_key);
    key
}

/// Every key of `db` before `bound`.
fn keys_before(txn: &RoTxn<'_>, db: Db, bound: &[u8]) -> heed::Result<Vec<Vec<u8>>> {
    let range = (Bound::Unbounded, Bound::Excluded(bound));
    let mut out = Vec::new();
    for item in db.lazily_decode_data().range(txn, &range)? {
        let (key, _) = item?;
        out.push(key.to_vec());
    }
    Ok(out)
}

/// Whether `db` has a key before `bound`.
fn any_before(txn: &RoTxn<'_>, db: Db, bound: &[u8]) -> heed::Result<bool> {
    let range = (Bound::Unbounded, Bound::Excluded(bound));
    Ok(db
        .lazily_decode_data()
        .range(txn, &range)?
        .next()
        .transpose()?
        .is_some())
}

fn random_id() -> [u8; 16] {
    *uuid::Uuid::new_v4().as_bytes()
}

// ---------------------------------------------------------------------------
// Stored values
// ---------------------------------------------------------------------------

/// A `memory_events` value: an [`EventRow`] without its id and time (the key).
#[derive(Serialize, Deserialize)]
struct StoredEvent {
    memory_id: String,
    store_id: String,
    kind: String,
    surface: String,
    session_id: Option<String>,
    rank: Option<u32>,
    score: Option<f64>,
    query_mode: Option<String>,
    related_id: Option<String>,
}

/// [`UsageCounts`] with its times in microseconds, as Lance's columns hold
/// them.
#[derive(Serialize, Deserialize)]
struct StoredCounts {
    returned: u64,
    injected: u64,
    fetched: u64,
    returned_sessions: u64,
    injected_sessions: u64,
    last_returned_at: Option<i64>,
    last_injected_at: Option<i64>,
    last_fetched_at: Option<i64>,
    updated: u64,
    challenged: u64,
    last_written_at: Option<i64>,
}

impl From<&UsageCounts> for StoredCounts {
    fn from(c: &UsageCounts) -> Self {
        StoredCounts {
            returned: c.returned,
            injected: c.injected,
            fetched: c.fetched,
            returned_sessions: c.returned_sessions,
            injected_sessions: c.injected_sessions,
            last_returned_at: c.last_returned_at.map(micros),
            last_injected_at: c.last_injected_at.map(micros),
            last_fetched_at: c.last_fetched_at.map(micros),
            updated: c.updated,
            challenged: c.challenged,
            last_written_at: c.last_written_at.map(micros),
        }
    }
}

impl StoredCounts {
    fn counts(&self) -> UsageCounts {
        UsageCounts {
            returned: self.returned,
            injected: self.injected,
            fetched: self.fetched,
            returned_sessions: self.returned_sessions,
            injected_sessions: self.injected_sessions,
            last_returned_at: self.last_returned_at.and_then(at_micros),
            last_injected_at: self.last_injected_at.and_then(at_micros),
            last_fetched_at: self.last_fetched_at.and_then(at_micros),
            updated: self.updated,
            challenged: self.challenged,
            last_written_at: self.last_written_at.and_then(at_micros),
        }
    }
}

/// A `memory_usage` value. `base` stays the JSON text Lance stores, so an
/// unreadable base and a newer binary's keys are handled by the same code.
#[derive(Serialize, Deserialize)]
struct StoredRollup {
    store_id: String,
    totals: StoredCounts,
    watermark: Option<i64>,
    base: Option<String>,
    refreshed_at: i64,
}

#[derive(Serialize, Deserialize)]
struct StoredHook {
    hook: String,
    duration_ms: f64,
    ok: bool,
    path: String,
    session_id: Option<String>,
    device: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct StoredStat {
    event_type: String,
    tool: Option<String>,
    stage: Option<String>,
    duration_ms: Option<f64>,
    success: Option<bool>,
    hit: Option<bool>,
    retrieval_quality: Option<String>,
    session_id: Option<String>,
    memory_ids: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct StoredMetrics {
    pid: String,
    uptime_secs: u64,
    embed: u64,
    classify: u64,
    rerank: u64,
    meta: u64,
    status: u64,
    title: u64,
    total: u64,
}

// ---------------------------------------------------------------------------
// Usage events: reads inside a transaction
// ---------------------------------------------------------------------------

/// Which events a scan visits.
#[derive(Clone, Copy)]
enum EventScope<'a> {
    All,
    /// At or after this time.
    Since(DateTime<Utc>),
    /// Before this time.
    Before(DateTime<Utc>),
    /// These memories, at or after the time when one is given.
    Memories(&'a [String], Option<DateTime<Utc>>),
}

/// Visit the events in `scope`: known kinds to `visit`, others to `other`
/// as `(memory_id, kind, ts)`.
fn for_each_event(
    txn: &RoTxn<'_>,
    dbs: Dbs,
    scope: EventScope<'_>,
    mut visit: impl FnMut(RawEvent),
    mut other: impl FnMut(&str, &str, DateTime<Utc>),
) -> heed::Result<()> {
    let mut one = |key: &[u8], value: &[u8]| -> heed::Result<()> {
        let Some(ts) = time_of_key(key).and_then(at_micros) else {
            return Ok(());
        };
        let e: StoredEvent = codec::decode(value)?;
        match UsageKind::parse(&e.kind) {
            Some(kind) => visit(RawEvent {
                memory_id: e.memory_id,
                kind,
                ts,
                session_id: e.session_id,
            }),
            None => other(&e.memory_id, &e.kind, ts),
        }
        Ok(())
    };
    match scope {
        EventScope::All => {
            for item in dbs.memory_events.iter(txn)? {
                let (k, v) = item?;
                one(k, v)?;
            }
        }
        EventScope::Since(since) => {
            let start = time_key(micros(since));
            let range = (Bound::Included(&start[..]), Bound::Unbounded);
            for item in dbs.memory_events.range(txn, &range)? {
                let (k, v) = item?;
                one(k, v)?;
            }
        }
        EventScope::Before(before) => {
            let end = time_key(micros(before));
            let range = (Bound::Unbounded, Bound::Excluded(&end[..]));
            for item in dbs.memory_events.range(txn, &range)? {
                let (k, v) = item?;
                one(k, v)?;
            }
        }
        EventScope::Memories(ids, since) => {
            for id in ids {
                let prefix = tag_prefix(id);
                // With a time, the scan starts at it: the index key is the
                // memory's prefix, then the event key, which starts with
                // the time.
                let mut start = prefix.clone();
                if let Some(s) = since {
                    start.extend_from_slice(&time_key(micros(s)));
                }
                let range = (Bound::Included(&start[..]), Bound::Unbounded);
                for item in dbs
                    .memory_event_ix
                    .lazily_decode_data()
                    .range(txn, &range)?
                {
                    let (k, _) = item?;
                    let Some(ev_key) = k.strip_prefix(&prefix[..]) else {
                        break;
                    };
                    let Some(v) = dbs.memory_events.get(txn, ev_key)? else {
                        continue;
                    };
                    // A stale index entry (the event now names another
                    // memory) is not this memory's.
                    let e: StoredEvent = codec::decode(v)?;
                    if e.memory_id == *id {
                        one(ev_key, v)?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn decode_rollup(id: &str, value: &[u8]) -> heed::Result<RollupRow> {
    let stored: StoredRollup = codec::decode(value)?;
    // As on Lance: a base that does not parse freezes its row.
    let (base, base_extra, base_unreadable) = match stored.base.as_deref() {
        None => (UsageCounts::default(), Default::default(), false),
        Some(b) => match parse_base(b) {
            Ok((counts, extra)) => (counts, extra, false),
            Err(e) => {
                tracing::warn!(
                    "memory_usage: unreadable base for memory {id} ({e}); its usage is left \
                     as it is and its raw events are kept"
                );
                (UsageCounts::default(), Default::default(), true)
            }
        },
    };
    Ok(RollupRow {
        store_id: stored.store_id,
        totals: stored.totals.counts(),
        watermark: stored.watermark.and_then(at_micros),
        base,
        base_extra,
        base_unreadable,
    })
}

/// Rollup rows for `ids`, or every row.
fn load_rollup_rows(
    txn: &RoTxn<'_>,
    dbs: Dbs,
    ids: Option<&[String]>,
) -> heed::Result<HashMap<String, RollupRow>> {
    let mut out = HashMap::new();
    match ids {
        Some(ids) => {
            for id in ids {
                if let Some(v) = get_id(dbs.memory_usage, txn, id)? {
                    out.insert(id.clone(), decode_rollup(id, v)?);
                }
            }
        }
        None => {
            for item in dbs.memory_usage.iter(txn)? {
                let (k, v) = item?;
                let id = key_str(k)?;
                out.insert(id.to_owned(), decode_rollup(id, v)?);
            }
        }
    }
    Ok(out)
}

fn write_rollup(txn: &mut RwTxn<'_>, dbs: Dbs, rows: &[(String, RollupRow)]) -> heed::Result<()> {
    let now = micros(Utc::now());
    for (id, row) in rows {
        let Some(key) = super::memories::id_key(id) else {
            tracing::warn!(
                "memory_usage: a memory id of {} bytes cannot be an LMDB key; its rollup \
                 row is not stored",
                id.len()
            );
            continue;
        };
        let value = codec::encode(&StoredRollup {
            store_id: row.store_id.clone(),
            totals: StoredCounts::from(&row.totals),
            watermark: row.watermark.map(micros),
            base: base_text(row),
            refreshed_at: now,
        })?;
        dbs.memory_usage.put(txn, key, &value)?;
    }
    Ok(())
}

/// Lance's `refresh_chunk`, for `ids` or every memory, inside `txn`.
fn refresh_in(
    txn: &mut RwTxn<'_>,
    dbs: Dbs,
    store_id: &str,
    ids: Option<&[String]>,
) -> heed::Result<()> {
    let existing = load_rollup_rows(txn, dbs, ids)?;
    let mut accs: HashMap<String, UsageAccumulator> = HashMap::new();
    let scope = match ids {
        Some(ids) => EventScope::Memories(ids, None),
        None => EventScope::All,
    };
    for_each_event(
        txn,
        dbs,
        scope,
        |e| {
            let wm = existing.get(&e.memory_id).and_then(|r| r.watermark);
            fold(&mut accs, e, wm);
        },
        |_, _, _| {},
    )?;
    let mut rows = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();
    for (id, acc) in &accs {
        seen.insert(id.as_str());
        let current = existing.get(id);
        if current.is_some_and(|c| c.base_unreadable) {
            continue;
        }
        let mut row = current.cloned().unwrap_or_else(|| RollupRow::new(store_id));
        let mut totals = row.base.clone();
        totals.merge(&acc.finish());
        if current.is_some_and(|c| c.totals == totals) {
            continue;
        }
        row.totals = totals;
        rows.push((id.clone(), row));
    }
    for (id, row) in &existing {
        if !seen.contains(id.as_str()) && !row.base_unreadable && row.totals != row.base {
            let mut row = row.clone();
            row.totals = row.base.clone();
            rows.push((id.clone(), row));
        }
    }
    write_rollup(txn, dbs, &rows)
}

// ---------------------------------------------------------------------------
// The handle
// ---------------------------------------------------------------------------

/// The telemetry environment of one store.
#[derive(Clone)]
pub(crate) struct LmdbTelemetry {
    env: LmdbEnv,
}

/// Each event's key, `memory_event_ix` key and value; an event whose id or
/// memory id cannot be a key is left out (warned).
/// An event's key, its `memory_event_ix` key and its value.
type PreparedEvent = (Vec<u8>, Vec<u8>, Vec<u8>);

fn prepare_events(rows: &[EventRow]) -> Result<Vec<PreparedEvent>> {
    let mut prepared = Vec::with_capacity(rows.len());
    for row in rows {
        let Some(key) = checked_event_key(MEMORY_EVENTS, row.ts, &row.id) else {
            continue;
        };
        let ix = ix_key(&row.memory_id, &key);
        // A memory id that cannot key its rollup row would lose its
        // counts at the next prune, so its events are refused here.
        if super::memories::id_key(&row.memory_id).is_none() || ix.len() > MAX_KEY_BYTES {
            tracing::warn!(
                "memory_events: event {} names a memory id of {} bytes, which cannot be \
                 an LMDB key; the event is not stored",
                row.id,
                row.memory_id.len()
            );
            continue;
        }
        let value = codec::encode(&StoredEvent {
            memory_id: row.memory_id.clone(),
            store_id: row.store_id.clone(),
            kind: row.kind.clone(),
            surface: row.surface.clone(),
            session_id: row.session_id.clone(),
            rank: row.rank,
            score: row.score.filter(|v| v.is_finite()),
            query_mode: row.query_mode.clone(),
            related_id: row.related_id.clone(),
        })?;
        prepared.push((key, ix, value));
    }
    Ok(prepared)
}

/// A key for a row that has no id of its own (`stats_events`,
/// `daemon_metrics`) from its time and value, so importing the same row
/// again finds it.
fn content_key(ts_micros: i64, value: &[u8]) -> Vec<u8> {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(value);
    event_key(ts_micros, &digest[..16])
}

/// An upgraded store's LanceDB telemetry, read for the import into LMDB
/// (plan phase 3).
#[derive(Default)]
pub(crate) struct LegacyTelemetry {
    pub(crate) events: Vec<EventRow>,
    pub(crate) rollup: HashMap<String, RollupRow>,
    pub(crate) hooks: Vec<HookEvent>,
    pub(crate) stats: Vec<StatRow>,
    pub(crate) metrics: Option<PersistedMetrics>,
}

/// How many rows of each table an import wrote.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LegacyCounts {
    pub(crate) events: usize,
    pub(crate) rollup: usize,
    pub(crate) hooks: usize,
    pub(crate) stats: usize,
    pub(crate) metrics: usize,
}

impl LegacyCounts {
    pub(crate) fn add(&mut self, other: LegacyCounts) {
        self.events += other.events;
        self.rollup += other.rollup;
        self.hooks += other.hooks;
        self.stats += other.stats;
        self.metrics += other.metrics;
    }

    pub(crate) fn total(&self) -> usize {
        self.events + self.rollup + self.hooks + self.stats + self.metrics
    }
}

impl LmdbTelemetry {
    /// Opens (creating if absent) the environment under `db_dir`, the
    /// store's `db/` folder.
    pub(crate) async fn open_at(db_dir: &Path) -> Result<Self> {
        let db_dir = db_dir.to_path_buf();
        tokio::task::spawn_blocking(move || {
            let (env, _) = LmdbEnv::open_writable(&db_dir, &TELEMETRY)?;
            Ok(LmdbTelemetry { env })
        })
        .await
        .context("LMDB open task failed")?
    }

    /// Whether the environment's folder was deleted or replaced since it was
    /// opened ([`LmdbEnv::is_replaced`]).
    pub(crate) fn is_replaced(&self) -> bool {
        self.env.is_replaced()
    }

    /// Opens an existing environment for reading, or `None` when there is
    /// none. Creates nothing: the reads the dashboard drives must leave a
    /// store as they found it.
    pub(crate) async fn open_existing_at(db_dir: &Path) -> Result<Option<Self>> {
        let db_dir = db_dir.to_path_buf();
        tokio::task::spawn_blocking(move || {
            Ok(LmdbEnv::open_read_only(&db_dir, &TELEMETRY)?.map(|env| LmdbTelemetry { env }))
        })
        .await
        .context("LMDB open task failed")?
    }

    async fn blocking<R: Send + 'static>(
        &self,
        f: impl FnOnce(&Self) -> Result<R> + Send + 'static,
    ) -> Result<R> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || f(&this))
            .await
            .context("LMDB task failed")?
    }

    fn read<R>(
        &self,
        op: &'static str,
        empty: impl FnOnce() -> R,
        f: impl FnOnce(&RoTxn<'_>, Dbs) -> heed::Result<R>,
    ) -> Result<R> {
        Ok(self.env.read(op, |txn, t| match Dbs::of(t) {
            Some(dbs) => f(txn, dbs),
            None => Ok(empty()),
        })?)
    }

    fn write<R>(
        &self,
        op: &'static str,
        mut f: impl FnMut(&mut RwTxn<'_>, Dbs) -> heed::Result<R>,
    ) -> Result<R> {
        Ok(self.env.write(op, |txn, t| f(txn, Dbs::need(t)?))?)
    }

    #[cfg(test)]
    pub(super) fn generation(&self) -> Result<u64> {
        Ok(self.env.generation()?)
    }

    /// Gives `memory`'s rollup row a base that does not parse, which
    /// freezes it.
    #[cfg(test)]
    pub(super) fn freeze_row(&self, store_id: &str, memory: &str) -> Result<()> {
        let value = codec::encode(&StoredRollup {
            store_id: store_id.to_owned(),
            totals: StoredCounts::from(&UsageCounts::default()),
            watermark: None,
            base: Some("{not json".to_owned()),
            refreshed_at: 0,
        })?;
        self.write("lmdb test freeze", |txn, dbs| {
            dbs.memory_usage
                .put(txn, super::memories::id_key(memory).unwrap(), &value)
        })
    }

    // ---- memory_events + memory_usage --------------------------------------

    /// Writes `rows` (with `dedupe`, only those whose key is new) and
    /// refreshes the rollup rows of the memories they name, in one
    /// transaction.
    pub(crate) async fn ingest_rows(
        &self,
        store_id: &str,
        rows: &[EventRow],
        dedupe: bool,
    ) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let prepared = prepare_events(rows)?;
        let mut ids: Vec<String> = rows.iter().map(|e| e.memory_id.clone()).collect();
        ids.sort();
        ids.dedup();
        let store_id = store_id.to_owned();
        self.blocking(move |this| {
            this.write("lmdb ingest memory_events", |txn, dbs| {
                let mut moved = Vec::new();
                for (key, ix, value) in &prepared {
                    if let Some(old) = dbs.memory_events.get(txn, key)? {
                        if dedupe {
                            continue;
                        }
                        // An overwrite: drop the old event's index entry,
                        // which may name another memory.
                        let old: StoredEvent = codec::decode(old)?;
                        dbs.memory_event_ix
                            .delete(txn, &ix_key(&old.memory_id, key))?;
                        if !ids.contains(&old.memory_id) {
                            moved.push(old.memory_id);
                        }
                    }
                    dbs.memory_events.put(txn, key, value)?;
                    dbs.memory_event_ix.put(txn, ix, &[])?;
                }
                // The memories an overwrite took an event from are
                // refreshed too.
                let mut all = ids.clone();
                all.append(&mut moved);
                all.sort();
                all.dedup();
                refresh_in(txn, dbs, &store_id, Some(&all))
            })
        })
        .await
    }

    /// Recomputes the rollup rows of `ids`, or of every memory.
    pub(crate) async fn refresh(&self, store_id: &str, ids: Option<&[String]>) -> Result<()> {
        let store_id = store_id.to_owned();
        let ids = ids.map(<[String]>::to_vec);
        self.blocking(move |this| {
            this.write("lmdb refresh memory_usage", |txn, dbs| {
                refresh_in(txn, dbs, &store_id, ids.as_deref())
            })
        })
        .await
    }

    /// Folds the events before `cutoff` into each memory's base and deletes
    /// them, in one transaction. Lance's `prune_at`.
    pub(crate) async fn prune_at(&self, store_id: &str, cutoff: DateTime<Utc>) -> Result<()> {
        let cutoff = trunc_us(cutoff);
        let store_id = store_id.to_owned();
        self.blocking(move |this| {
            let needed = this.read(
                "lmdb memory_events prune check",
                || false,
                |txn, dbs| prune_needed(txn, dbs, cutoff),
            )?;
            if !needed {
                return Ok(());
            }
            this.write("lmdb prune memory_events", |txn, dbs| {
                prune_in(txn, dbs, &store_id, cutoff)
            })
        })
        .await
    }

    /// Lance's `load_table_usage`: the rollup's bases and watermarks, plus
    /// every raw event, for one memory or all.
    pub(crate) async fn load_table_usage(&self, memory: Option<&str>) -> Result<TableUsage> {
        let ids = memory.map(|m| vec![m.to_string()]);
        self.blocking(move |this| {
            this.read("lmdb load table usage", TableUsage::default, |txn, dbs| {
                let mut out = TableUsage::default();
                for (id, row) in load_rollup_rows(txn, dbs, ids.as_deref())? {
                    out.by_memory
                        .insert(id, (row.base, row.watermark, Default::default()));
                }
                let scope = match ids.as_deref() {
                    Some(ids) => EventScope::Memories(ids, None),
                    None => EventScope::All,
                };
                for_each_event(
                    txn,
                    dbs,
                    scope,
                    |e| out.add(&e.memory_id, e.kind, e.ts, e.session_id.as_deref()),
                    |_, _, _| {},
                )?;
                Ok(out)
            })
        })
        .await
    }

    pub(crate) async fn load_rollup_entries(&self) -> Result<BTreeMap<String, RollupEntry>> {
        self.blocking(|this| {
            this.read("lmdb load rollup", BTreeMap::new, |txn, dbs| {
                Ok(load_rollup_rows(txn, dbs, None)?
                    .into_iter()
                    .map(|(id, row)| {
                        (
                            id.clone(),
                            RollupEntry {
                                usage: MemoryUsage {
                                    memory_id: id,
                                    store_id: row.store_id,
                                    counts: row.totals,
                                },
                                watermark: row.watermark,
                            },
                        )
                    })
                    .collect())
            })
        })
        .await
    }

    pub(crate) async fn load_series(
        &self,
        memory: Option<&str>,
        series: &mut DailySeries,
    ) -> Result<()> {
        let Some(first) = series.days.first().map(|d| d.day) else {
            return Ok(());
        };
        let since = first.and_hms_opt(0, 0, 0).map(|t| t.and_utc());
        let memory = memory.map(|m| vec![m.to_owned()]);
        let mut filled = series.clone();
        let done = self
            .blocking(move |this| {
                this.read(
                    "lmdb load series",
                    || None,
                    |txn, dbs| {
                        let scope = match (memory.as_deref(), since) {
                            (Some(ids), since) => EventScope::Memories(ids, since),
                            (None, Some(since)) => EventScope::Since(since),
                            (None, None) => EventScope::All,
                        };
                        for_each_event(
                            txn,
                            dbs,
                            scope,
                            |e| filled.add(e.kind, e.ts),
                            |_, _, _| {},
                        )?;
                        Ok(Some(filled))
                    },
                )
            })
            .await?;
        if let Some(done) = done {
            *series = done;
        }
        Ok(())
    }

    pub(crate) async fn returned_sessions(
        &self,
        since: Option<DateTime<Utc>>,
    ) -> Result<HashMap<String, HashSet<String>>> {
        self.blocking(move |this| {
            this.read("lmdb returned sessions", HashMap::new, |txn, dbs| {
                let mut out: HashMap<String, HashSet<String>> = HashMap::new();
                let scope = since.map_or(EventScope::All, EventScope::Since);
                for_each_event(
                    txn,
                    dbs,
                    scope,
                    |e| {
                        if e.kind == UsageKind::Returned {
                            if let Some(s) = e.session_id {
                                out.entry(e.memory_id).or_default().insert(s);
                            }
                        }
                    },
                    |_, _, _| {},
                )?;
                Ok(out)
            })
        })
        .await
    }

    /// Writes every row of `legacy` this environment does not hold, in one
    /// transaction, and refreshes the rollup rows of the memories it gave
    /// events or rollup rows to. A rollup row is copied only where none is
    /// here, as it was (its base and watermark: the events a LanceDB prune
    /// folded into it are gone), and the newest daemon snapshot only into an
    /// empty table. A rollup row LanceDB could not read is left out (warned:
    /// its raw events still count). The import of an upgraded store's
    /// telemetry (plan phase 3); running it again writes nothing twice.
    pub(crate) async fn fill_missing(
        &self,
        store_id: &str,
        legacy: LegacyTelemetry,
    ) -> Result<LegacyCounts> {
        let events = prepare_events(&legacy.events)?;
        let mut rollup = Vec::new();
        for (id, row) in legacy.rollup {
            if row.base_unreadable {
                tracing::warn!(
                    "memory_usage: memory {id}'s LanceDB rollup row has an unreadable base; \
                     it is not imported (its raw events still count)"
                );
                continue;
            }
            rollup.push((id, row));
        }
        rollup.sort_by(|a, b| a.0.cmp(&b.0));
        let mut hooks = Vec::with_capacity(legacy.hooks.len());
        for e in &legacy.hooks {
            let Some(key) = checked_event_key(HOOK_EVENTS, e.ts, &e.id) else {
                continue;
            };
            let value = codec::encode(&StoredHook {
                hook: e.hook.clone(),
                duration_ms: e.duration_ms,
                ok: e.ok,
                path: e.path.as_str().to_owned(),
                session_id: e.session_id.clone(),
                device: e.device.clone(),
            })?;
            hooks.push((key, value));
        }
        let mut stats = Vec::with_capacity(legacy.stats.len());
        for e in &legacy.stats {
            let value = codec::encode(&StoredStat {
                event_type: e.event_type.as_str().to_owned(),
                tool: e.tool.clone(),
                stage: e.stage.clone(),
                duration_ms: e.duration_ms,
                success: e.success,
                hit: e.hit,
                retrieval_quality: e.retrieval_quality.clone(),
                session_id: e.session_id.clone(),
                memory_ids: e.memory_ids.clone(),
            })?;
            stats.push((content_key(micros(e.ts), &value), value));
        }
        let metrics = legacy
            .metrics
            .map(|m| -> Result<_> {
                let snap = m.snapshot;
                let value = codec::encode(&StoredMetrics {
                    pid: String::new(),
                    uptime_secs: m.uptime_secs,
                    embed: snap.embed,
                    classify: snap.classify,
                    rerank: snap.rerank,
                    meta: snap.meta,
                    status: snap.status,
                    title: snap.title,
                    total: snap.total(),
                })?;
                Ok((content_key(m.ts_micros, &value), value))
            })
            .transpose()?;
        let store_id = store_id.to_owned();
        self.blocking(move |this| {
            this.write("lmdb import lancedb telemetry", |txn, dbs| {
                let mut counts = LegacyCounts::default();
                let mut touched: Vec<String> = Vec::new();
                for (id, row) in &rollup {
                    if super::memories::id_key(id).is_none() {
                        continue;
                    }
                    // A row here that folded nothing yet (made by a drain
                    // of the usage log before this import: another
                    // project's maintenance drains a shared store's log
                    // without opening it) takes the folded counts; any
                    // other row here is kept, and it already holds them.
                    let folded_nothing = |r: &RollupRow| {
                        r.watermark.is_none()
                            && r.base == UsageCounts::default()
                            && r.base_extra.is_empty()
                            && !r.base_unreadable
                    };
                    if let Some(here) = get_id(dbs.memory_usage, txn, id)? {
                        if !folded_nothing(&decode_rollup(id, here)?) || folded_nothing(row) {
                            continue;
                        }
                    }
                    write_rollup(txn, dbs, std::slice::from_ref(&(id.clone(), row.clone())))?;
                    touched.push(id.clone());
                    counts.rollup += 1;
                }
                for (key, ix, value) in &events {
                    if dbs.memory_events.get(txn, key)?.is_some() {
                        continue;
                    }
                    dbs.memory_events.put(txn, key, value)?;
                    dbs.memory_event_ix.put(txn, ix, &[])?;
                    let e: StoredEvent = codec::decode(value)?;
                    touched.push(e.memory_id);
                    counts.events += 1;
                }
                for (key, value) in &hooks {
                    if dbs.hook_events.get(txn, key)?.is_none() {
                        dbs.hook_events.put(txn, key, value)?;
                        counts.hooks += 1;
                    }
                }
                for (key, value) in &stats {
                    if dbs.stats_events.get(txn, key)?.is_none() {
                        dbs.stats_events.put(txn, key, value)?;
                        counts.stats += 1;
                    }
                }
                if let Some((key, value)) = &metrics {
                    if dbs.daemon_metrics.is_empty(txn)? {
                        dbs.daemon_metrics.put(txn, key, value)?;
                        counts.metrics += 1;
                    }
                }
                if !touched.is_empty() {
                    touched.sort();
                    touched.dedup();
                    refresh_in(txn, dbs, &store_id, Some(&touched))?;
                }
                Ok(counts)
            })
        })
        .await
    }

    // ---- hook_events -------------------------------------------------------

    /// Writes hook events; with `dedupe`, only those whose key is new.
    pub(crate) async fn append_hook_events(
        &self,
        events: &[HookEvent],
        dedupe: bool,
    ) -> Result<()> {
        let mut prepared = Vec::with_capacity(events.len());
        for e in events {
            let Some(key) = checked_event_key(HOOK_EVENTS, e.ts, &e.id) else {
                continue;
            };
            let value = codec::encode(&StoredHook {
                hook: e.hook.clone(),
                duration_ms: e.duration_ms,
                ok: e.ok,
                path: e.path.as_str().to_owned(),
                session_id: e.session_id.clone(),
                device: e.device.clone(),
            })?;
            prepared.push((key, value));
        }
        if prepared.is_empty() {
            return Ok(());
        }
        self.blocking(move |this| {
            this.write("lmdb append hook_events", |txn, dbs| {
                for (key, value) in &prepared {
                    if dedupe && dbs.hook_events.get(txn, key)?.is_some() {
                        continue;
                    }
                    dbs.hook_events.put(txn, key, value)?;
                }
                Ok(())
            })
        })
        .await
    }

    /// Counts over the retention window, plus the newest `sample_cap`
    /// samples per group: one scan from the newest event back.
    pub(crate) async fn load_hook_groups(
        &self,
        retention_days: Option<u64>,
        sample_cap: usize,
    ) -> Result<Groups> {
        let window = retention_cutoff(retention_days, Utc::now());
        self.blocking(move |this| {
            this.read("lmdb load hook groups", Groups::new, |txn, dbs| {
                let mut groups = Groups::new();
                let start = window.map(|w| time_key(micros(w)));
                let range = (
                    start
                        .as_ref()
                        .map_or(Bound::Unbounded, |s| Bound::Included(&s[..])),
                    Bound::Unbounded,
                );
                for item in dbs.hook_events.rev_range(txn, &range)? {
                    let (k, v) = item?;
                    let Some(ts) = time_of_key(k).and_then(at_micros) else {
                        continue;
                    };
                    let e: StoredHook = codec::decode(v)?;
                    let Some(path) = HookPath::parse(&e.path) else {
                        continue;
                    };
                    let g = groups.entry((e.hook, path)).or_default();
                    g.calls += 1;
                    if !e.ok {
                        g.errors += 1;
                    }
                    g.sum_ms += e.duration_ms;
                    g.oldest = Some(g.oldest.map_or(ts, |o| o.min(ts)));
                    if g.samples.len() < sample_cap {
                        g.samples.push((ts, e.duration_ms));
                    }
                }
                Ok(groups)
            })
        })
        .await
    }

    /// Deletes hook events older than `retention_days`.
    pub(crate) async fn prune_hook_events(&self, retention_days: u64) -> Result<()> {
        let Some(cutoff) = retention_cutoff(Some(retention_days), Utc::now()) else {
            return Ok(());
        };
        self.delete_before(HOOK_EVENTS, cutoff).await
    }

    // ---- stats_events ------------------------------------------------------

    pub(crate) async fn append_stats_events(&self, events: &[StatRow]) -> Result<()> {
        let mut prepared = Vec::with_capacity(events.len());
        for e in events {
            let value = codec::encode(&StoredStat {
                event_type: e.event_type.as_str().to_owned(),
                tool: e.tool.clone(),
                stage: e.stage.clone(),
                duration_ms: e.duration_ms,
                success: e.success,
                hit: e.hit,
                retrieval_quality: e.retrieval_quality.clone(),
                session_id: e.session_id.clone(),
                memory_ids: e.memory_ids.clone(),
            })?;
            prepared.push((event_key(micros(e.ts), &random_id()), value));
        }
        if prepared.is_empty() {
            return Ok(());
        }
        self.blocking(move |this| {
            this.write("lmdb append stats_events", |txn, dbs| {
                for (key, value) in &prepared {
                    dbs.stats_events.put(txn, key, value)?;
                }
                Ok(())
            })
        })
        .await
    }

    /// The newest `cap` rows, oldest first.
    pub(crate) async fn load_recent_stats(&self, cap: usize) -> Result<Vec<StatRow>> {
        self.blocking(move |this| {
            this.read("lmdb load stats_events", Vec::new, |txn, dbs| {
                let mut out = Vec::new();
                for item in dbs.stats_events.rev_iter(txn)?.take(cap) {
                    let (k, v) = item?;
                    let Some(ts) = time_of_key(k).and_then(at_micros) else {
                        continue;
                    };
                    let s: StoredStat = codec::decode(v)?;
                    out.push(StatRow {
                        ts,
                        event_type: EventType::parse_label(&s.event_type)
                            .unwrap_or(EventType::ToolCall),
                        tool: s.tool,
                        stage: s.stage,
                        duration_ms: s.duration_ms,
                        success: s.success,
                        hit: s.hit,
                        retrieval_quality: s.retrieval_quality,
                        session_id: s.session_id,
                        memory_ids: s.memory_ids,
                    });
                }
                out.reverse();
                Ok(out)
            })
        })
        .await
    }

    pub(crate) async fn prune_stats_events(&self, retention_days: u64) -> Result<()> {
        let cutoff = Utc::now() - chrono::Duration::days(retention_days as i64);
        self.delete_before(STATS_EVENTS, cutoff).await
    }

    // ---- daemon_metrics ----------------------------------------------------

    /// Appends one snapshot at `now`, then deletes snapshots older than
    /// [`SNAPSHOT_RETENTION_DAYS`].
    pub(crate) async fn persist_metrics(
        &self,
        pid: u32,
        uptime_secs: u64,
        snap: MetricsSnapshot,
    ) -> Result<()> {
        let now = Utc::now();
        self.put_metrics(now, pid, uptime_secs, snap).await?;
        // The snapshot is stored; a failed prune of old ones is retried on
        // the next persist and never fails this one.
        if let Err(e) = self
            .delete_before(
                DAEMON_METRICS,
                now - chrono::Duration::days(SNAPSHOT_RETENTION_DAYS),
            )
            .await
        {
            tracing::debug!("daemon_metrics: pruning old snapshots failed: {e}");
        }
        Ok(())
    }

    pub(super) async fn put_metrics(
        &self,
        ts: DateTime<Utc>,
        pid: u32,
        uptime_secs: u64,
        snap: MetricsSnapshot,
    ) -> Result<()> {
        let key = event_key(micros(ts), &random_id());
        let value = codec::encode(&StoredMetrics {
            pid: pid.to_string(),
            uptime_secs,
            embed: snap.embed,
            classify: snap.classify,
            rerank: snap.rerank,
            meta: snap.meta,
            status: snap.status,
            title: snap.title,
            total: snap.total(),
        })?;
        self.blocking(move |this| {
            this.write("lmdb persist daemon_metrics", |txn, dbs| {
                dbs.daemon_metrics.put(txn, &key, &value)
            })
        })
        .await
    }

    /// The newest snapshot.
    pub(crate) async fn load_latest_metrics(&self) -> Result<Option<PersistedMetrics>> {
        self.blocking(|this| {
            this.read(
                "lmdb load daemon_metrics",
                || None,
                |txn, dbs| {
                    let Some((k, v)) = dbs.daemon_metrics.last(txn)? else {
                        return Ok(None);
                    };
                    let Some(ts_micros) = time_of_key(k) else {
                        return Ok(None);
                    };
                    let m: StoredMetrics = codec::decode(v)?;
                    Ok(Some(PersistedMetrics {
                        ts_micros,
                        uptime_secs: m.uptime_secs,
                        snapshot: MetricsSnapshot {
                            embed: m.embed,
                            classify: m.classify,
                            rerank: m.rerank,
                            meta: m.meta,
                            status: m.status,
                            title: m.title,
                        },
                    }))
                },
            )
        })
        .await
    }

    #[cfg(test)]
    pub(super) async fn count_metrics(&self) -> Result<u64> {
        self.blocking(|this| {
            this.read(
                "lmdb count daemon_metrics",
                || 0,
                |txn, dbs| dbs.daemon_metrics.len(txn),
            )
        })
        .await
    }

    // ---- shared ------------------------------------------------------------

    /// Deletes every row of `table` before `cutoff`; commits nothing when
    /// there is none.
    async fn delete_before(&self, table: &'static str, cutoff: DateTime<Utc>) -> Result<()> {
        let bound = time_key(micros(cutoff));
        let pick = move |dbs: Dbs| match table {
            HOOK_EVENTS => dbs.hook_events,
            STATS_EVENTS => dbs.stats_events,
            _ => dbs.daemon_metrics,
        };
        self.blocking(move |this| {
            let any = this.read(
                "lmdb prune check",
                || false,
                |txn, dbs| any_before(txn, pick(dbs), &bound),
            )?;
            if !any {
                return Ok(());
            }
            this.write("lmdb prune", |txn, dbs| {
                let db = pick(dbs);
                for key in keys_before(txn, db, &bound)? {
                    db.delete(txn, &key)?;
                }
                Ok(())
            })
        })
        .await
    }
}

/// Whether a prune at `cutoff` has an event to fold: one before it whose
/// memory's rollup row is not frozen. Without one the prune commits nothing.
fn prune_needed(txn: &RoTxn<'_>, dbs: Dbs, cutoff: DateTime<Utc>) -> heed::Result<bool> {
    let bound = time_key(micros(cutoff));
    if !any_before(txn, dbs.memory_events, &bound)? {
        return Ok(false);
    }
    let rows = load_rollup_rows(txn, dbs, None)?;
    let range = (Bound::Unbounded, Bound::Excluded(&bound[..]));
    for item in dbs.memory_events.range(txn, &range)? {
        let (_, v) = item?;
        let e: StoredEvent = codec::decode(v)?;
        if !rows.get(&e.memory_id).is_some_and(|r| r.base_unreadable) {
            return Ok(true);
        }
    }
    Ok(false)
}

// ---------------------------------------------------------------------------
// Logical export (backups)
// ---------------------------------------------------------------------------

/// An event table's record: the key's time and id, then the value's fields.
#[derive(Serialize, Deserialize)]
struct EventRecord<T> {
    ts_micros: i64,
    id: IdJson,
    #[serde(flatten)]
    value: T,
}

/// A `memory_usage` record: the memory id (the key), then the value's fields.
#[derive(Serialize, Deserialize)]
struct UsageRecord {
    memory_id: String,
    #[serde(flatten)]
    value: StoredRollup,
}

/// The exported tables, in this order. `memory_event_ix` is left out: a
/// restore rebuilds it from `memory_events`.
pub(crate) const EXPORTED_TABLES: &[&str] = &[
    DAEMON_METRICS,
    HOOK_EVENTS,
    MEMORY_EVENTS,
    MEMORY_USAGE,
    STATS_EVENTS,
];

fn export_events<T: Serialize + DeserializeOwned>(
    txn: &RoTxn<'_>,
    db: Db,
    table: &str,
) -> Result<Vec<String>> {
    let mut lines = Vec::new();
    let mut skipped = 0usize;
    for item in db.iter(txn)? {
        let (k, v) = item?;
        let ts_micros = time_of_key(k).with_context(|| format!("{table}: a key is too short"))?;
        let record = EventRecord {
            ts_micros,
            id: IdJson::of(&k[8..]),
            value: codec::decode::<T>(v)?,
        };
        // A measured duration that is not a number cannot be written as
        // JSON. One telemetry row must not fail the whole backup: it is
        // left out, and said so (a declared loss).
        match checked_line(table, &record) {
            Ok(line) => lines.push(line),
            Err(e) => {
                if skipped == 0 {
                    tracing::warn!("backup leaves out a {table} row: {e:#}");
                }
                skipped += 1;
            }
        }
    }
    if skipped > 0 {
        tracing::warn!("backup left out {skipped} {table} row(s) that JSON cannot hold");
    }
    Ok(lines)
}

/// Parsed and checked telemetry tables, not written yet.
pub(crate) struct TelemetryImport {
    events: Vec<KeyedRecord<StoredEvent>>,
    hooks: Vec<KeyedRecord<StoredHook>>,
    stats: Vec<KeyedRecord<StoredStat>>,
    metrics: Vec<KeyedRecord<StoredMetrics>>,
    usage: Vec<(String, Vec<u8>)>,
    names: Vec<String>,
}

/// An imported event: its key, its encoded value, and the value.
type KeyedRecord<T> = (Vec<u8>, Vec<u8>, T);

fn import_events<T: Serialize + DeserializeOwned>(
    table: &str,
    lines: &[String],
) -> Result<Vec<KeyedRecord<T>>> {
    parse_lines::<EventRecord<T>>(table, lines)?
        .into_iter()
        .map(|r| {
            let id = r.id.bytes().with_context(|| format!("{table}: an id"))?;
            if 8 + id.len() > MAX_KEY_BYTES {
                anyhow::bail!("{table}: an id of {} bytes cannot be a key", id.len());
            }
            let value = codec::encode(&r.value)?;
            Ok((event_key(r.ts_micros, &id), value, r.value))
        })
        .collect()
}

impl LmdbTelemetry {
    /// Every exported table ([`EXPORTED_TABLES`]), read in one transaction,
    /// so the usage events and their rollup come from one moment.
    pub(crate) async fn export(&self) -> Result<Vec<TableExport>> {
        self.blocking(|this| {
            Ok(this.env.read("lmdb telemetry export", |txn, t| {
                let Some(dbs) = Dbs::of(t) else {
                    return Ok(Vec::new());
                };
                let run = || -> Result<Vec<TableExport>> {
                    let mut out = Vec::new();
                    for &table in EXPORTED_TABLES {
                        let lines = match table {
                            MEMORY_EVENTS => {
                                export_events::<StoredEvent>(txn, dbs.memory_events, table)?
                            }
                            HOOK_EVENTS => {
                                export_events::<StoredHook>(txn, dbs.hook_events, table)?
                            }
                            STATS_EVENTS => {
                                export_events::<StoredStat>(txn, dbs.stats_events, table)?
                            }
                            DAEMON_METRICS => {
                                export_events::<StoredMetrics>(txn, dbs.daemon_metrics, table)?
                            }
                            _ => {
                                let mut lines = Vec::new();
                                for item in dbs.memory_usage.iter(txn)? {
                                    let (k, v) = item?;
                                    let record = UsageRecord {
                                        memory_id: key_str(k)?.to_owned(),
                                        value: codec::decode(v)?,
                                    };
                                    lines.push(checked_line(table, &record)?);
                                }
                                lines
                            }
                        };
                        out.push(TableExport::new(table, TELEMETRY.layout, lines));
                    }
                    Ok(out)
                };
                run().map_err(|e| heed::Error::Decoding(format!("{e:#}").into()))
            })?)
        })
        .await
    }

    #[cfg(test)]
    /// Writes exported tables back, refusing any table that already holds a
    /// row. Every line is parsed before anything is written; the write is
    /// one transaction, which also rebuilds `memory_event_ix`.
    pub(crate) async fn import(&self, tables: Vec<TableExport>) -> Result<Vec<String>> {
        let prepared = Self::prepare_import(tables)?;
        self.import_prepared(prepared).await
    }

    /// The parse and every check of [`Self::import`], writing nothing.
    pub(crate) fn prepare_import(tables: Vec<TableExport>) -> Result<TelemetryImport> {
        let mut events = Vec::new();
        let mut hooks = Vec::new();
        let mut stats = Vec::new();
        let mut metrics = Vec::new();
        let mut usage = Vec::new();
        let mut names = Vec::new();
        for t in &tables {
            let table = t.header.table.as_str();
            if t.header.layout != TELEMETRY.layout {
                anyhow::bail!(
                    "{table}: written at layout {}, this binary reads {}",
                    t.header.layout,
                    TELEMETRY.layout
                );
            }
            match table {
                MEMORY_EVENTS => events = import_events::<StoredEvent>(table, &t.lines)?,
                HOOK_EVENTS => hooks = import_events::<StoredHook>(table, &t.lines)?,
                STATS_EVENTS => stats = import_events::<StoredStat>(table, &t.lines)?,
                DAEMON_METRICS => metrics = import_events::<StoredMetrics>(table, &t.lines)?,
                MEMORY_USAGE => {
                    usage = parse_lines::<UsageRecord>(table, &t.lines)?
                        .into_iter()
                        .map(|r| {
                            if super::memories::id_key(&r.memory_id).is_none() {
                                anyhow::bail!(
                                    "{table}: memory id {:?} cannot be a key",
                                    r.memory_id
                                );
                            }
                            Ok((r.memory_id.clone(), codec::encode(&r.value)?))
                        })
                        .collect::<Result<Vec<_>>>()?;
                }
                other => anyhow::bail!("{other} is not a telemetry table"),
            }
            names.push(table.to_owned());
        }
        names.sort();
        Ok(TelemetryImport {
            events,
            hooks,
            stats,
            metrics,
            usage,
            names,
        })
    }

    /// Writes a prepared import in one transaction (with `memory_event_ix`),
    /// refused when a table it holds already holds a row.
    pub(crate) async fn import_prepared(&self, prepared: TelemetryImport) -> Result<Vec<String>> {
        let TelemetryImport {
            events,
            hooks,
            stats,
            metrics,
            usage,
            names,
        } = prepared;
        let names_out = names.clone();
        self.blocking(move |this| {
            this.write("lmdb telemetry import", |txn, dbs| {
                for (table, db) in [
                    (MEMORY_EVENTS, dbs.memory_events),
                    (HOOK_EVENTS, dbs.hook_events),
                    (STATS_EVENTS, dbs.stats_events),
                    (DAEMON_METRICS, dbs.daemon_metrics),
                    (MEMORY_USAGE, dbs.memory_usage),
                ] {
                    if names.iter().any(|n| n == table) && !db.is_empty(txn)? {
                        return Err(heed::Error::Decoding(
                            format!("the {table} table already holds rows; restore into an empty data directory")
                                .into(),
                        ));
                    }
                }
                for (key, value, e) in &events {
                    dbs.memory_events.put(txn, key, value)?;
                    dbs.memory_event_ix.put(txn, &ix_key(&e.memory_id, key), &[])?;
                }
                for (key, value, _) in &hooks {
                    dbs.hook_events.put(txn, key, value)?;
                }
                for (key, value, _) in &stats {
                    dbs.stats_events.put(txn, key, value)?;
                }
                for (key, value, _) in &metrics {
                    dbs.daemon_metrics.put(txn, key, value)?;
                }
                for (id, value) in &usage {
                    dbs.memory_usage.put(txn, super::memories::put_key(id)?, value)?;
                }
                Ok(())
            })
        })
        .await?;
        Ok(names_out)
    }
}

/// Lance's `prune_at` inside one write transaction.
fn prune_in(
    txn: &mut RwTxn<'_>,
    dbs: Dbs,
    store_id: &str,
    cutoff: DateTime<Utc>,
) -> heed::Result<()> {
    let rows = load_rollup_rows(txn, dbs, None)?;
    let frozen: HashSet<&str> = rows
        .iter()
        .filter(|(_, r)| r.base_unreadable)
        .map(|(id, _)| id.as_str())
        .collect();
    let mut old: HashMap<String, UsageAccumulator> = HashMap::new();
    let mut other: HashMap<String, BTreeMap<String, u64>> = HashMap::new();
    let mut newest_known: Option<DateTime<Utc>> = None;
    let mut newest_other: Option<DateTime<Utc>> = None;
    for_each_event(
        txn,
        dbs,
        EventScope::Before(cutoff),
        |e| {
            if frozen.contains(e.memory_id.as_str()) {
                return;
            }
            newest_known = max_ts(newest_known, Some(e.ts));
            let wm = rows.get(&e.memory_id).and_then(|r| r.watermark);
            fold(&mut old, e, wm);
        },
        |mid, kind, ts| {
            if frozen.contains(mid) {
                return;
            }
            newest_other = max_ts(newest_other, Some(ts));
            if rows
                .get(mid)
                .and_then(|r| r.watermark)
                .is_some_and(|w| ts < w)
            {
                return;
            }
            *other
                .entry(mid.to_string())
                .or_default()
                .entry(kind.to_string())
                .or_default() += 1;
        },
    )?;
    // Never past the newest event folded (Lance's rule).
    let cut = match max_ts(newest_known, newest_other) {
        Some(n) => cutoff.min(n + chrono::Duration::microseconds(1)),
        None => cutoff,
    };

    let mut affected: Vec<String> = old.keys().chain(other.keys()).cloned().collect();
    affected.sort();
    affected.dedup();
    let mut out = Vec::with_capacity(affected.len());
    for chunk in affected.chunks(MAX_IN_LIST) {
        let mut recent: HashMap<String, UsageAccumulator> = HashMap::new();
        for_each_event(
            txn,
            dbs,
            EventScope::Memories(chunk, Some(cut)),
            |e| {
                let prev = rows.get(&e.memory_id).and_then(|r| r.watermark);
                fold(&mut recent, e, max_ts(prev, Some(cut)));
            },
            |_, _, _| {},
        )?;
        for id in chunk {
            let mut row = rows
                .get(id)
                .cloned()
                .unwrap_or_else(|| RollupRow::new(store_id));
            if let Some(acc) = old.get(id) {
                row.base.merge(&acc.finish());
            }
            if let Some(kinds) = other.get(id) {
                fold_other_kinds(&mut row.base_extra, kinds);
            }
            row.watermark = max_ts(row.watermark, Some(cut));
            let mut totals = row.base.clone();
            if let Some(acc) = recent.get(id) {
                totals.merge(&acc.finish());
            }
            row.totals = totals;
            out.push((id.clone(), row));
        }
    }
    write_rollup(txn, dbs, &out)?;

    // The raw rows before the cut, but a frozen memory's.
    let bound = time_key(micros(cut));
    let mut doomed = Vec::new();
    {
        let range = (Bound::Unbounded, Bound::Excluded(&bound[..]));
        for item in dbs.memory_events.range(txn, &range)? {
            let (k, v) = item?;
            let e: StoredEvent = codec::decode(v)?;
            if frozen.contains(e.memory_id.as_str()) {
                continue;
            }
            doomed.push((k.to_vec(), e.memory_id));
        }
    }
    for (key, memory_id) in doomed {
        dbs.memory_events.delete(txn, &key)?;
        dbs.memory_event_ix.delete(txn, &ix_key(&memory_id, &key))?;
    }
    Ok(())
}
