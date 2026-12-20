//! The `memory_events` and `memory_usage` tables (see
//! [`crate::telemetry::memory_events`]): the raw usage events and their
//! per-memory rollup, and the refresh and prune that keep the two in step.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use anyhow::{Context, Result};
use arrow_array::{
    Array, ArrayRef, Float64Array, RecordBatch, RecordBatchIterator, RecordBatchReader,
    StringArray, TimestampMicrosecondArray, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use chrono::{DateTime, Utc};
use futures_util::stream::StreamExt;
use lancedb::query::{ExecutableQuery, QueryBase};
use lancedb::{Connection, Table};

use super::hook_events::{str_literal, ts_literal};
use super::{connect_existing, connect_for};
#[cfg(test)]
use crate::telemetry::memory_events::test_pause;
use crate::telemetry::memory_events::{
    base_text, fold, fold_other_kinds, max_ts, parse_base, rollup_lock, trunc_us, DailySeries,
    EventRow, MemoryUsage, RawEvent, RollupEntry, RollupRow, TableUsage, UsageAccumulator,
    UsageCounts, UsageKind, MAX_IN_LIST, MEMORY_EVENTS_TABLE, MEMORY_USAGE_TABLE,
};

fn ts_type() -> DataType {
    DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()))
}

fn events_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("ts", ts_type(), false),
        Field::new("memory_id", DataType::Utf8, false),
        Field::new("store_id", DataType::Utf8, false),
        Field::new("kind", DataType::Utf8, false),
        Field::new("surface", DataType::Utf8, false),
        Field::new("session_id", DataType::Utf8, true),
        Field::new("rank", DataType::UInt32, true),
        Field::new("score", DataType::Float64, true),
        Field::new("query_mode", DataType::Utf8, true),
        Field::new("related_id", DataType::Utf8, true),
    ]))
}

fn usage_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("memory_id", DataType::Utf8, false),
        Field::new("store_id", DataType::Utf8, false),
        Field::new("returned_n", DataType::UInt64, false),
        Field::new("injected_n", DataType::UInt64, false),
        Field::new("fetched_n", DataType::UInt64, false),
        Field::new("returned_sessions", DataType::UInt64, false),
        Field::new("injected_sessions", DataType::UInt64, false),
        Field::new("last_returned_at", ts_type(), true),
        Field::new("last_injected_at", ts_type(), true),
        Field::new("last_fetched_at", ts_type(), true),
        Field::new("updated_n", DataType::UInt64, false),
        Field::new("challenged_n", DataType::UInt64, false),
        Field::new("last_written_at", ts_type(), true),
        // Raw events before this instant are folded into `base`.
        Field::new("watermark", ts_type(), true),
        // `UsageCounts` as JSON: what the pruned events contributed.
        Field::new("base", DataType::Utf8, true),
        Field::new("refreshed_at", ts_type(), false),
    ]))
}

/// Open `name`, or `None` when the table does not exist. Any other failure
/// is an error: a read that cannot open a table must not report zeros.
async fn open_existing(conn: &Connection, name: &str) -> Result<Option<Table>> {
    match conn.open_table(name).execute().await {
        Ok(t) => Ok(Some(t)),
        Err(lancedb::Error::TableNotFound { .. }) => Ok(None),
        Err(e) => Err(e).with_context(|| format!("opening {name}")),
    }
}

async fn open_or_create_named(
    conn: &Connection,
    name: &str,
    schema: Arc<Schema>,
    indexed: &[&str],
) -> Result<Table> {
    if let Some(t) = open_existing(conn, name).await? {
        return Ok(t);
    }
    let table = match conn.create_empty_table(name, schema).execute().await {
        Ok(t) => t,
        // Another writer created it between our open and our create.
        Err(e) => match open_existing(conn, name).await? {
            Some(t) => return Ok(t),
            None => return Err(e).with_context(|| format!("creating {name} table")),
        },
    };
    ensure_indices(&table, name, indexed).await;
    Ok(table)
}

/// Create a BTree index on each of `columns` that has none. Best-effort: a
/// failure is a warning, and the reads work (as scans) without the index.
///
/// Called at table creation and again from [`optimize`]. The
/// second call is what makes the index reliable: creation happens once, on an
/// empty table, and its failure was only ever a warning — so a table could
/// live its whole life without one, and so could a table created by a binary
/// older than the index list. Without the `memory_id` index every rollup
/// refresh scans the raw table.
async fn ensure_indices(table: &Table, name: &str, columns: &[&str]) {
    let existing = match table.list_indices().await {
        Ok(existing) => existing,
        Err(e) => {
            tracing::warn!("{name}: could not list indices ({e}); not creating any");
            return;
        }
    };
    for column in columns {
        if existing
            .iter()
            .any(|idx| idx.columns.len() == 1 && idx.columns[0] == *column)
        {
            continue;
        }
        if let Err(e) = table
            .create_index(&[*column], lancedb::index::Index::BTree(Default::default()))
            .execute()
            .await
        {
            tracing::warn!("{name}: failed to create BTree index on {column}: {e}");
        }
    }
}

/// `ts` serves the prune and the series; `id` the drain's merge; `memory_id`
/// the per-memory reads and every rollup refresh.
const EVENTS_INDEXED: &[&str] = &["ts", "id", "memory_id"];
const USAGE_INDEXED: &[&str] = &["memory_id"];

async fn events_table(conn: &Connection) -> Result<Table> {
    open_or_create_named(conn, MEMORY_EVENTS_TABLE, events_schema(), EVENTS_INDEXED).await
}

async fn usage_table(conn: &Connection) -> Result<Table> {
    open_or_create_named(conn, MEMORY_USAGE_TABLE, usage_schema(), USAGE_INDEXED).await
}

fn ts_array(values: Vec<Option<i64>>) -> TimestampMicrosecondArray {
    TimestampMicrosecondArray::from(values).with_timezone(Arc::<str>::from("UTC"))
}

fn events_batch(rows: &[EventRow]) -> Result<RecordBatch> {
    let s = |f: fn(&EventRow) -> Option<&str>| -> ArrayRef {
        Arc::new(StringArray::from(rows.iter().map(f).collect::<Vec<_>>()))
    };
    let arrays: Vec<ArrayRef> = vec![
        s(|e| Some(e.id.as_str())),
        Arc::new(ts_array(
            rows.iter().map(|e| Some(e.ts.timestamp_micros())).collect(),
        )),
        s(|e| Some(e.memory_id.as_str())),
        s(|e| Some(e.store_id.as_str())),
        s(|e| Some(e.kind.as_str())),
        s(|e| Some(e.surface.as_str())),
        s(|e| e.session_id.as_deref()),
        Arc::new(UInt32Array::from(
            rows.iter().map(|e| e.rank).collect::<Vec<_>>(),
        )),
        Arc::new(Float64Array::from(
            rows.iter()
                .map(|e| e.score.filter(|v| v.is_finite()))
                .collect::<Vec<_>>(),
        )),
        s(|e| e.query_mode.as_deref()),
        s(|e| e.related_id.as_deref()),
    ];
    RecordBatch::try_new(events_schema(), arrays).context("building memory_events RecordBatch")
}

fn usage_batch(rows: &[(String, RollupRow)]) -> Result<RecordBatch> {
    let now = Utc::now().timestamp_micros();
    let u = |f: fn(&UsageCounts) -> u64| -> ArrayRef {
        Arc::new(UInt64Array::from(
            rows.iter().map(|(_, r)| f(&r.totals)).collect::<Vec<_>>(),
        ))
    };
    let t = |f: fn(&RollupRow) -> Option<DateTime<Utc>>| -> ArrayRef {
        Arc::new(ts_array(
            rows.iter()
                .map(|(_, r)| f(r).map(|v| v.timestamp_micros()))
                .collect(),
        ))
    };
    let base: Vec<Option<String>> = rows.iter().map(|(_, r)| base_text(r)).collect();
    let arrays: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(
            rows.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            rows.iter()
                .map(|(_, r)| r.store_id.as_str())
                .collect::<Vec<_>>(),
        )),
        u(|c| c.returned),
        u(|c| c.injected),
        u(|c| c.fetched),
        u(|c| c.returned_sessions),
        u(|c| c.injected_sessions),
        t(|r| r.totals.last_returned_at),
        t(|r| r.totals.last_injected_at),
        t(|r| r.totals.last_fetched_at),
        u(|c| c.updated),
        u(|c| c.challenged),
        t(|r| r.totals.last_written_at),
        t(|r| r.watermark),
        Arc::new(StringArray::from(base)),
        Arc::new(ts_array(vec![Some(now); rows.len()])),
    ];
    RecordBatch::try_new(usage_schema(), arrays).context("building memory_usage RecordBatch")
}

fn reader(batch: RecordBatch) -> Box<dyn RecordBatchReader + Send> {
    let schema = batch.schema();
    Box::new(RecordBatchIterator::new(
        vec![Ok(batch)].into_iter(),
        schema,
    ))
}

fn col<'a, T: 'static>(batch: &'a RecordBatch, name: &str) -> Result<&'a T> {
    batch
        .column_by_name(name)
        .with_context(|| format!("memory usage: missing {name} column"))?
        .as_any()
        .downcast_ref::<T>()
        .with_context(|| format!("memory usage: {name} has an unexpected type"))
}

fn opt_ts(a: &TimestampMicrosecondArray, i: usize) -> Option<DateTime<Utc>> {
    (!a.is_null(i))
        .then(|| DateTime::<Utc>::from_timestamp_micros(a.value(i)))
        .flatten()
}

fn opt_str(a: &StringArray, i: usize) -> Option<&str> {
    (!a.is_null(i)).then(|| a.value(i))
}

/// `column IN (…)` for at most [`MAX_IN_LIST`] ids (callers chunk).
fn id_filter(column: &str, ids: &[String]) -> String {
    debug_assert!(!ids.is_empty() && ids.len() <= MAX_IN_LIST);
    format!("{column} IN ({})", crate::sql::sql_in_list(ids))
}

fn and(a: Option<String>, b: Option<String>) -> Option<String> {
    match (a, b) {
        (Some(a), Some(b)) => Some(format!("({a}) AND ({b})")),
        (a, None) => a,
        (None, b) => b,
    }
}

/// Stream every row matching `filter` into `visit`, without collecting.
/// Rows of an unknown kind are skipped.
async fn for_each_event(
    table: &Table,
    filter: Option<String>,
    visit: impl FnMut(RawEvent),
) -> Result<()> {
    for_each_event_and_other(table, filter, visit, |_, _, _| {}).await
}

/// [`for_each_event`], handing rows of a kind this binary does not know to
/// `other` as `(memory_id, kind, ts)` instead of skipping them.
async fn for_each_event_and_other(
    table: &Table,
    filter: Option<String>,
    mut visit: impl FnMut(RawEvent),
    mut other: impl FnMut(&str, &str, DateTime<Utc>),
) -> Result<()> {
    let mut query = table
        .query()
        .select(crate::backend::lance::memories::project_columns(vec![
            "memory_id".into(),
            "kind".into(),
            "ts".into(),
            "session_id".into(),
        ]));
    if let Some(f) = filter {
        query = query.only_if(f);
    }
    let mut stream = query.execute().await.context("scanning memory_events")?;
    while let Some(batch) = stream.next().await {
        let batch = batch.context("reading memory_events batch")?;
        let mid = col::<StringArray>(&batch, "memory_id")?;
        let kind = col::<StringArray>(&batch, "kind")?;
        let ts = col::<TimestampMicrosecondArray>(&batch, "ts")?;
        let sid = col::<StringArray>(&batch, "session_id")?;
        for i in 0..batch.num_rows() {
            let Some(t) = DateTime::<Utc>::from_timestamp_micros(ts.value(i)) else {
                continue;
            };
            let Some(k) = UsageKind::parse(kind.value(i)) else {
                other(mid.value(i), kind.value(i), t);
                continue;
            };
            visit(RawEvent {
                memory_id: mid.value(i).to_string(),
                kind: k,
                ts: t,
                session_id: opt_str(sid, i).map(str::to_owned),
            });
        }
    }
    Ok(())
}

/// Rollup rows for `ids` (at most [`MAX_IN_LIST`]), or every row.
async fn load_rollup_rows(
    table: &Table,
    ids: Option<&[String]>,
) -> Result<HashMap<String, RollupRow>> {
    let mut query = table.query();
    if let Some(ids) = ids {
        if ids.is_empty() {
            return Ok(HashMap::new());
        }
        query = query.only_if(id_filter("memory_id", ids));
    }
    let mut stream = query.execute().await.context("scanning memory_usage")?;
    let mut out = HashMap::new();
    while let Some(batch) = stream.next().await {
        let batch = batch.context("reading memory_usage batch")?;
        let mid = col::<StringArray>(&batch, "memory_id")?;
        let sid = col::<StringArray>(&batch, "store_id")?;
        let n = |name: &str| col::<UInt64Array>(&batch, name);
        let t = |name: &str| col::<TimestampMicrosecondArray>(&batch, name);
        let (ret, inj, fet, rs, is, upd, chl) = (
            n("returned_n")?,
            n("injected_n")?,
            n("fetched_n")?,
            n("returned_sessions")?,
            n("injected_sessions")?,
            n("updated_n")?,
            n("challenged_n")?,
        );
        let (lr, li, lf, lw, wm) = (
            t("last_returned_at")?,
            t("last_injected_at")?,
            t("last_fetched_at")?,
            t("last_written_at")?,
            t("watermark")?,
        );
        let base = col::<StringArray>(&batch, "base")?;
        for i in 0..batch.num_rows() {
            // A base that does not parse would silently zero lifetime counts
            // on the next write, so its row is frozen instead: read as base
            // zero, never rewritten, its raw events never pruned. Per row:
            // one bad row must not take the whole store's usage down.
            let (base, base_extra, base_unreadable) = match opt_str(base, i) {
                None => (UsageCounts::default(), Default::default(), false),
                Some(b) => match parse_base(b) {
                    Ok((counts, extra)) => (counts, extra, false),
                    Err(e) => {
                        tracing::warn!(
                            "memory_usage: unreadable base for memory {} ({e}); its usage \
                             is left as it is and its raw events are kept",
                            mid.value(i)
                        );
                        (UsageCounts::default(), Default::default(), true)
                    }
                },
            };
            let row = RollupRow {
                store_id: sid.value(i).to_string(),
                totals: UsageCounts {
                    returned: ret.value(i),
                    injected: inj.value(i),
                    fetched: fet.value(i),
                    returned_sessions: rs.value(i),
                    injected_sessions: is.value(i),
                    last_returned_at: opt_ts(lr, i),
                    last_injected_at: opt_ts(li, i),
                    last_fetched_at: opt_ts(lf, i),
                    updated: upd.value(i),
                    challenged: chl.value(i),
                    last_written_at: opt_ts(lw, i),
                },
                watermark: opt_ts(wm, i),
                base,
                base_extra,
                base_unreadable,
            };
            out.insert(mid.value(i).to_string(), row);
        }
    }
    Ok(out)
}

/// Every event and every rollup row of the tables in the LanceDB folder
/// `conn` opened (none for a table that does not exist): the one-time
/// import into LMDB (plan phase 3). An event whose time does not parse is
/// left out.
#[cfg(feature = "store-lmdb")]
pub(crate) async fn read_all(
    conn: &Connection,
) -> Result<(Vec<EventRow>, HashMap<String, RollupRow>)> {
    let mut events = Vec::new();
    if let Some(table) = open_existing(conn, MEMORY_EVENTS_TABLE).await? {
        let mut stream = table
            .query()
            .execute()
            .await
            .context("scanning memory_events")?;
        while let Some(batch) = stream.next().await {
            let batch = batch.context("reading memory_events batch")?;
            let id = col::<StringArray>(&batch, "id")?;
            let ts = col::<TimestampMicrosecondArray>(&batch, "ts")?;
            let mid = col::<StringArray>(&batch, "memory_id")?;
            let sid = col::<StringArray>(&batch, "store_id")?;
            let kind = col::<StringArray>(&batch, "kind")?;
            let surface = col::<StringArray>(&batch, "surface")?;
            let session = col::<StringArray>(&batch, "session_id")?;
            let rank = col::<UInt32Array>(&batch, "rank")?;
            let score = col::<Float64Array>(&batch, "score")?;
            let mode = col::<StringArray>(&batch, "query_mode")?;
            let related = col::<StringArray>(&batch, "related_id")?;
            for i in 0..batch.num_rows() {
                let Some(t) = DateTime::<Utc>::from_timestamp_micros(ts.value(i)) else {
                    continue;
                };
                events.push(EventRow {
                    id: id.value(i).to_owned(),
                    ts: t,
                    memory_id: mid.value(i).to_owned(),
                    store_id: sid.value(i).to_owned(),
                    kind: kind.value(i).to_owned(),
                    surface: surface.value(i).to_owned(),
                    session_id: opt_str(session, i).map(str::to_owned),
                    rank: (!rank.is_null(i)).then(|| rank.value(i)),
                    score: (!score.is_null(i)).then(|| score.value(i)),
                    query_mode: opt_str(mode, i).map(str::to_owned),
                    related_id: opt_str(related, i).map(str::to_owned),
                });
            }
        }
    }
    let rollup = match open_existing(conn, MEMORY_USAGE_TABLE).await? {
        Some(table) => load_rollup_rows(&table, None).await?,
        None => HashMap::new(),
    };
    Ok((events, rollup))
}

async fn write_rollup(table: &Table, rows: Vec<(String, RollupRow)>) -> Result<()> {
    if rows.is_empty() {
        return Ok(());
    }
    let mut op = table.merge_insert(&["memory_id"]);
    op.when_matched_update_all(None);
    op.when_not_matched_insert_all();
    op.execute(reader(usage_batch(&rows)?))
        .await
        .context("merging memory_usage rows")?;
    Ok(())
}

pub(crate) async fn ingest_rows(store_id: &str, rows: &[EventRow], dedupe: bool) -> Result<()> {
    let conn = connect_for(store_id).await?;
    let table = events_table(&conn).await?;
    let usage = usage_table(&conn).await?;
    // The insert is under the lock too: a prune between our insert and our
    // refresh could otherwise delete an old row it never folded.
    let _lock = rollup_lock(store_id).await?;
    let batch = reader(events_batch(rows)?);
    if dedupe {
        let mut op = table.merge_insert(&["id"]);
        op.when_not_matched_insert_all();
        op.execute(batch).await.context("merging memory_events")?;
    } else {
        table
            .add(batch)
            .execute()
            .await
            .context("appending memory_events")?;
    }
    let mut ids: Vec<String> = rows.iter().map(|e| e.memory_id.clone()).collect();
    ids.sort();
    ids.dedup();
    refresh_locked(&table, &usage, store_id, Some(&ids)).await
}

pub(crate) async fn refresh(store_id: &str, ids: Option<&[String]>) -> Result<()> {
    let Some(conn) = connect_existing(store_id).await? else {
        return Ok(());
    };
    let Some(events) = open_existing(&conn, MEMORY_EVENTS_TABLE).await? else {
        return Ok(());
    };
    let usage = usage_table(&conn).await?;
    let _lock = rollup_lock(store_id).await?;
    refresh_locked(&events, &usage, store_id, ids).await
}

/// The refresh body. The caller holds the rollup lock.
async fn refresh_locked(
    events: &Table,
    usage: &Table,
    store_id: &str,
    ids: Option<&[String]>,
) -> Result<()> {
    match ids {
        Some(ids) => {
            for chunk in ids.chunks(MAX_IN_LIST) {
                refresh_chunk(events, usage, store_id, Some(chunk)).await?;
            }
            Ok(())
        }
        None => refresh_chunk(events, usage, store_id, None).await,
    }
}

async fn refresh_chunk(
    events: &Table,
    usage: &Table,
    store_id: &str,
    ids: Option<&[String]>,
) -> Result<()> {
    let existing = load_rollup_rows(usage, ids).await?;
    #[cfg(test)]
    test_pause::point(store_id).await;
    let mut accs: HashMap<String, UsageAccumulator> = HashMap::new();
    let filter = ids.map(|ids| id_filter("memory_id", ids));
    for_each_event(events, filter, |e| {
        let wm = existing.get(&e.memory_id).and_then(|r| r.watermark);
        fold(&mut accs, e, wm);
    })
    .await?;
    let mut rows = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();
    for (id, acc) in &accs {
        seen.insert(id.as_str());
        let current = existing.get(id);
        if current.is_some_and(|c| c.base_unreadable) {
            continue;
        }
        // `base` and `watermark` are copied through from the read above,
        // made under the same lock: a refresh never moves them.
        let mut row = current.cloned().unwrap_or_else(|| RollupRow::new(store_id));
        let mut totals = row.base.clone();
        totals.merge(&acc.finish());
        if current.is_some_and(|c| c.totals == totals) {
            continue;
        }
        row.totals = totals;
        rows.push((id.clone(), row));
    }
    // A row whose raw window is empty (every event pruned) totals its base.
    for (id, row) in &existing {
        if !seen.contains(id.as_str()) && !row.base_unreadable && row.totals != row.base {
            let mut row = row.clone();
            row.totals = row.base.clone();
            rows.push((id.clone(), row));
        }
    }
    write_rollup(usage, rows).await
}

pub(crate) async fn prune_at(store_id: &str, cutoff: DateTime<Utc>) -> Result<()> {
    let Some(conn) = connect_existing(store_id).await? else {
        return Ok(());
    };
    let Some(events) = open_existing(&conn, MEMORY_EVENTS_TABLE).await? else {
        return Ok(());
    };
    let cutoff = trunc_us(cutoff);
    let _lock = rollup_lock(store_id).await?;
    let old_filter = format!("ts < {}", ts_literal(cutoff));
    if events.count_rows(Some(old_filter.clone())).await? == 0 {
        return Ok(());
    }
    let usage = usage_table(&conn).await?;
    // One row per memory: bounded by the store's size, not its traffic.
    let rows = load_rollup_rows(&usage, None).await?;

    // Fold the old events (those not already folded by an earlier prune).
    // A frozen row (unreadable base) is not folded and its raw events are
    // not deleted: folding into a base we cannot read would lose it.
    let frozen: Vec<String> = {
        let mut f: Vec<String> = rows
            .iter()
            .filter(|(_, r)| r.base_unreadable)
            .map(|(id, _)| id.clone())
            .collect();
        f.sort();
        f
    };
    let mut old: HashMap<String, UsageAccumulator> = HashMap::new();
    // Old events of a kind this binary does not know, counted by kind into
    // the base's `other_kinds` rather than deleted uncounted.
    let mut other: HashMap<String, BTreeMap<String, u64>> = HashMap::new();
    // One per closure (each visitor owns its own); combined below.
    let mut newest_known: Option<DateTime<Utc>> = None;
    let mut newest_other: Option<DateTime<Utc>> = None;
    let is_frozen = |id: &str| frozen.binary_search_by(|f| f.as_str().cmp(id)).is_ok();
    for_each_event_and_other(
        &events,
        Some(old_filter),
        |e| {
            if is_frozen(&e.memory_id) {
                return;
            }
            newest_known = max_ts(newest_known, Some(e.ts));
            let wm = rows.get(&e.memory_id).and_then(|r| r.watermark);
            fold(&mut old, e, wm);
        },
        |mid, kind, ts| {
            if is_frozen(mid) {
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
    )
    .await?;
    // Never past the newest event folded: a prune under a clock that jumped
    // ahead must not hide events recorded after the clock came back.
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
        let filter = and(
            Some(format!("ts >= {}", ts_literal(cut))),
            Some(id_filter("memory_id", chunk)),
        );
        for_each_event(&events, filter, |e| {
            let prev = rows.get(&e.memory_id).and_then(|r| r.watermark);
            fold(&mut recent, e, max_ts(prev, Some(cut)));
        })
        .await?;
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
            // Never move a watermark backwards.
            row.watermark = max_ts(row.watermark, Some(cut));
            let mut totals = row.base.clone();
            if let Some(acc) = recent.get(id) {
                totals.merge(&acc.finish());
            }
            row.totals = totals;
            out.push((id.clone(), row));
        }
    }
    // The rollup commits first. A crash before the delete leaves raw rows
    // that are older than every watermark, which every read ignores. Nothing
    // can insert in between: inserts hold the same lock.
    write_rollup(&usage, out).await?;
    let mut delete = format!("ts < {}", ts_literal(cut));
    if !frozen.is_empty() {
        if frozen.len() > MAX_IN_LIST {
            tracing::warn!(
                "memory_events: {} memories of store {store_id} have an unreadable rollup \
                 row; pruning nothing",
                frozen.len()
            );
            return Ok(());
        }
        delete = format!(
            "({delete}) AND memory_id NOT IN ({})",
            crate::sql::sql_in_list(&frozen)
        );
    }
    events
        .delete(&delete)
        .await
        .with_context(|| format!("pruning memory_events for store {store_id}"))?;
    Ok(())
}

pub(crate) async fn optimize(store_id: &str) -> Result<()> {
    let Some(conn) = connect_existing(store_id).await? else {
        return Ok(());
    };
    for (name, indexed) in [
        (MEMORY_EVENTS_TABLE, EVENTS_INDEXED),
        (MEMORY_USAGE_TABLE, USAGE_INDEXED),
    ] {
        if let Some(t) = open_existing(&conn, name).await? {
            // Before the optimize, so a just-created index is folded with
            // the rest. See `ensure_indices` for why creation is not enough.
            ensure_indices(&t, name, indexed).await;
            t.optimize(lancedb::table::OptimizeAction::All)
                .await
                .with_context(|| format!("optimizing {name} for store {store_id}"))?;
        }
    }
    Ok(())
}

pub(crate) async fn load_table_usage(store_id: &str, memory: Option<&str>) -> Result<TableUsage> {
    let mut out = TableUsage::default();
    let Some(conn) = connect_existing(store_id).await? else {
        return Ok(out);
    };
    let ids = memory.map(|m| vec![m.to_string()]);
    let rows = match open_existing(&conn, MEMORY_USAGE_TABLE).await? {
        Some(t) => load_rollup_rows(&t, ids.as_deref()).await?,
        None => HashMap::new(),
    };
    for (id, row) in &rows {
        out.by_memory.insert(
            id.clone(),
            (row.base.clone(), row.watermark, Default::default()),
        );
    }
    if let Some(events) = open_existing(&conn, MEMORY_EVENTS_TABLE).await? {
        let filter = ids.as_deref().map(|ids| id_filter("memory_id", ids));
        for_each_event(&events, filter, |e| {
            out.add(&e.memory_id, e.kind, e.ts, e.session_id.as_deref());
        })
        .await?;
    }
    Ok(out)
}

pub(crate) async fn load_rollup_entries(store_id: &str) -> Result<BTreeMap<String, RollupEntry>> {
    let Some(conn) = connect_existing(store_id).await? else {
        return Ok(BTreeMap::new());
    };
    let Some(table) = open_existing(&conn, MEMORY_USAGE_TABLE).await? else {
        return Ok(BTreeMap::new());
    };
    Ok(load_rollup_rows(&table, None)
        .await?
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
}

pub(crate) async fn load_series(
    store_id: &str,
    memory: Option<&str>,
    series: &mut DailySeries,
) -> Result<()> {
    let Some(conn) = connect_existing(store_id).await? else {
        return Ok(());
    };
    let Some(events) = open_existing(&conn, MEMORY_EVENTS_TABLE).await? else {
        return Ok(());
    };
    let Some(first) = series.days.first().map(|d| d.day) else {
        return Ok(());
    };
    let since = first.and_hms_opt(0, 0, 0).map(|t| t.and_utc());
    let filter = and(
        since.map(|s| format!("ts >= {}", ts_literal(s))),
        memory.map(|m| format!("memory_id = {}", str_literal(m))),
    );
    for_each_event(&events, filter, |e| series.add(e.kind, e.ts)).await
}

pub(crate) async fn returned_sessions(
    store_id: &str,
    since: Option<DateTime<Utc>>,
) -> Result<HashMap<String, HashSet<String>>> {
    let mut out: HashMap<String, HashSet<String>> = HashMap::new();
    let Some(conn) = connect_existing(store_id).await? else {
        return Ok(out);
    };
    let Some(events) = open_existing(&conn, MEMORY_EVENTS_TABLE).await? else {
        return Ok(out);
    };
    let filter = and(
        Some(format!(
            "kind = {}",
            str_literal(UsageKind::Returned.as_str())
        )),
        since.map(|s| format!("ts >= {}", ts_literal(s))),
    );
    for_each_event(&events, filter, |e| {
        if let Some(s) = e.session_id {
            out.entry(e.memory_id).or_default().insert(s);
        }
    })
    .await?;
    Ok(out)
}

// These drive `crate::telemetry`, which reaches LMDB when it is the active
// backend; the LMDB side is held to them by `telemetry_parity_tests`.
#[cfg(all(test, not(feature = "store-lmdb")))]
mod tests {
    use std::collections::HashMap;

    use arrow_array::StringArray;
    use chrono::{DateTime, Utc};
    use futures_util::stream::StreamExt;
    use lancedb::query::{ExecutableQuery, QueryBase};

    use super::{
        col, connect_existing, connect_for, events_batch, events_table, load_rollup_rows,
        open_existing, opt_str, prune_at, reader, usage_table, write_rollup,
    };
    use crate::telemetry::memory_events::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn unique_sid() -> String {
        static N: AtomicU64 = AtomicU64::new(0);
        format!("test-memev-{:016x}", N.fetch_add(1, Ordering::Relaxed))
    }

    async fn store() -> String {
        let sid = unique_sid();
        let parent = crate::telemetry::persistence::lancedb_root(&sid)
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        tokio::fs::create_dir_all(&parent).await.unwrap();
        sid
    }

    fn ev(
        store: &str,
        mid: &str,
        kind: UsageKind,
        ts: DateTime<Utc>,
        session: Option<&str>,
    ) -> MemoryEvent {
        let mut e = MemoryEvent::new(mid, store, kind, Surface::Cli).with_session(session);
        e.ts = ts;
        e
    }

    #[tokio::test]
    async fn ingest_builds_the_rollup_and_a_reingest_adds_nothing() {
        let sid = store().await;
        let now = Utc::now();
        let events = vec![
            ev(&sid, "m1", UsageKind::Returned, now, Some("s1")),
            ev(&sid, "m1", UsageKind::Returned, now, Some("s2")),
            ev(&sid, "m1", UsageKind::Fetched, now, None),
            ev(&sid, "m2", UsageKind::Injected, now, Some("s1")),
        ];
        ingest_memory_events(&sid, &events, true).await.unwrap();
        ingest_memory_events(&sid, &events, true).await.unwrap();
        let rollup = load_rollup(&sid).await.unwrap();
        let m1 = &rollup["m1"].counts;
        assert_eq!((m1.returned, m1.returned_sessions, m1.fetched), (2, 2, 1));
        assert_eq!(rollup["m2"].counts.injected, 1);
        let table = load_table_usage(&sid, Some("m1"))
            .await
            .unwrap()
            .finish(&sid);
        assert_eq!(table["m1"].counts, *m1);
        assert!(!table.contains_key("m2"), "filtered to one memory");
    }

    #[tokio::test]
    async fn prune_folds_old_events_into_the_base_and_survives_a_crash() {
        let sid = store().await;
        let now = Utc::now();
        let old = now - chrono::Duration::days(200);
        let events = vec![
            ev(&sid, "m1", UsageKind::Injected, old, Some("old-sess")),
            ev(&sid, "m1", UsageKind::Updated, old, None),
            ev(&sid, "m1", UsageKind::Injected, now, Some("new-sess")),
            ev(&sid, "m3", UsageKind::Fetched, old, None),
        ];
        ingest_memory_events(&sid, &events, false).await.unwrap();
        prune_memory_events(&sid, 90).await.unwrap();

        assert_eq!(raw_rows(&sid).await, 1, "old rows deleted");
        let rollup = load_rollup(&sid).await.unwrap();
        let m1 = &rollup["m1"].counts;
        assert_eq!((m1.injected, m1.injected_sessions, m1.updated), (2, 2, 1));
        assert_eq!(
            rollup["m3"].counts.fetched, 1,
            "a fully pruned memory keeps its count"
        );

        // A crash between the rollup write and the delete leaves old raw
        // rows behind: re-insert them, and nothing is counted twice.
        let leftovers = vec![ev(&sid, "m1", UsageKind::Injected, old, Some("old-sess"))];
        ingest_memory_events(&sid, &leftovers, false).await.unwrap();
        let after = load_table_usage(&sid, None).await.unwrap().finish(&sid);
        assert_eq!(after["m1"].counts.injected, 2);
        assert_eq!(load_rollup(&sid).await.unwrap()["m1"].counts.injected, 2);
        // And the next prune deletes them without folding them again.
        prune_memory_events(&sid, 90).await.unwrap();
        assert_eq!(load_rollup(&sid).await.unwrap()["m1"].counts.injected, 2);
        optimize_memory_events(&sid).await.unwrap();
    }

    /// An older binary's prune must not destroy what a newer binary wrote:
    /// old events of a kind it does not know are counted into the base's
    /// `other_kinds` (not deleted uncounted), and base keys it does not know
    /// survive the rewrite verbatim.
    #[tokio::test]
    async fn prune_carries_unknown_kinds_and_unknown_base_keys() {
        let sid = store().await;
        let now = Utc::now();
        let old = now - chrono::Duration::days(200);
        let unknown = |mid: &str| {
            let mut r = EventRow::from(&ev(&sid, mid, UsageKind::Fetched, old, None));
            r.kind = "cited".to_string();
            r
        };
        let mut rows = vec![
            EventRow::from(&ev(&sid, "m1", UsageKind::Fetched, old, None)),
            unknown("m1"),
            unknown("m1"),
            unknown("m2"),
        ];
        rows.push(EventRow::from(&ev(
            &sid,
            "m1",
            UsageKind::Fetched,
            now,
            None,
        )));
        ingest_rows(&sid, &rows, false).await.unwrap();
        // A newer binary's base key on m1.
        let conn = connect_for(&sid).await.unwrap();
        let usage = usage_table(&conn).await.unwrap();
        let mut m1 = rollup_rows(&sid).await["m1"].clone();
        m1.base_extra
            .insert("future_count".to_string(), serde_json::json!(7));
        write_rollup(&usage, vec![("m1".to_string(), m1)])
            .await
            .unwrap();

        prune_memory_events(&sid, 90).await.unwrap();
        assert_eq!(raw_rows(&sid).await, 1, "only the recent event is left");
        let after = rollup_rows(&sid).await;
        let m1 = &after["m1"];
        assert_eq!(m1.base.fetched, 1);
        assert_eq!(m1.totals.fetched, 2);
        assert_eq!(m1.base_extra["future_count"], serde_json::json!(7));
        assert_eq!(
            m1.base_extra[OTHER_KINDS_KEY],
            serde_json::json!({"cited": 2})
        );
        assert_eq!(
            after["m2"].base_extra[OTHER_KINDS_KEY],
            serde_json::json!({"cited": 1})
        );
        // A refresh keeps them too.
        ingest_memory_events(
            &sid,
            &[ev(&sid, "m1", UsageKind::Fetched, now, None)],
            false,
        )
        .await
        .unwrap();
        let again = rollup_rows(&sid).await;
        assert_eq!(again["m1"].base_extra, m1.base_extra);
        assert_eq!(again["m1"].totals.fetched, 3);
    }

    /// One unreadable rollup row must not take the store's usage down: reads,
    /// drains and prunes keep working, and that row is frozen — never
    /// rewritten, its raw events never pruned.
    #[tokio::test]
    async fn an_unreadable_base_freezes_its_row_only() {
        let sid = store().await;
        let now = Utc::now();
        let old = now - chrono::Duration::days(200);
        let events = vec![
            ev(&sid, "m1", UsageKind::Fetched, old, None),
            ev(&sid, "m2", UsageKind::Fetched, old, None),
        ];
        ingest_memory_events(&sid, &events, false).await.unwrap();
        prune_memory_events(&sid, 90).await.unwrap();
        // Both folded; now corrupt m1's base.
        let conn = connect_for(&sid).await.unwrap();
        let usage = usage_table(&conn).await.unwrap();
        usage
            .update()
            .only_if("memory_id = 'm1'")
            .column("base", "'{not json'")
            .execute()
            .await
            .unwrap();
        let old2 = now - chrono::Duration::days(150);
        let more = vec![
            ev(&sid, "m1", UsageKind::Fetched, old2, None),
            ev(&sid, "m2", UsageKind::Fetched, old2, None),
        ];
        ingest_memory_events(&sid, &more, false)
            .await
            .expect("a refresh skips the frozen row instead of failing");
        load_rollup(&sid).await.expect("reads still work");
        prune_memory_events(&sid, 90)
            .await
            .expect("a prune skips the frozen row instead of failing");
        assert_eq!(raw_rows(&sid).await, 1, "m1's raw event is kept");
        let rows = rollup_rows(&sid).await;
        assert!(rows["m1"].base_unreadable);
        assert_eq!(
            rows["m2"].base.fetched, 2,
            "the healthy row folds as before"
        );
        let base: Option<String> = {
            let conn = connect_for(&sid).await.unwrap();
            let mut stream = usage_table(&conn)
                .await
                .unwrap()
                .query()
                .only_if("memory_id = 'm1'")
                .execute()
                .await
                .unwrap();
            let batch = stream.next().await.unwrap().unwrap();
            let col = col::<StringArray>(&batch, "base").unwrap();
            opt_str(col, 0).map(str::to_owned)
        };
        assert_eq!(base.as_deref(), Some("{not json"), "never rewritten");
    }

    #[tokio::test]
    async fn series_and_promotion_sessions_read_the_raw_window() {
        let sid = store().await;
        let now = Utc::now();
        let events = vec![
            ev(&sid, "m1", UsageKind::Returned, now, Some("s1")),
            ev(&sid, "m1", UsageKind::Returned, now, Some("s1")),
            ev(
                &sid,
                "m1",
                UsageKind::Returned,
                now - chrono::Duration::days(1),
                Some("s2"),
            ),
            ev(&sid, "m2", UsageKind::Created, now, None),
            ev(&sid, "m2", UsageKind::Injected, now, Some("s3")),
        ];
        ingest_memory_events(&sid, &events, false).await.unwrap();
        let mut series = DailySeries::empty(SERIES_DAYS, now.date_naive());
        load_series_table(&sid, Some("m1"), &mut series)
            .await
            .unwrap();
        assert_eq!(series.days.last().unwrap().returned, 2);
        assert_eq!(series.days[series.days.len() - 2].returned, 1);
        let mut store_series = DailySeries::empty(SERIES_DAYS, now.date_naive());
        load_series_table(&sid, None, &mut store_series)
            .await
            .unwrap();
        let last = store_series.days.last().unwrap();
        assert_eq!((last.returned, last.injected, last.writes), (2, 1, 1));

        let sessions = returned_sessions_table(&sid, None).await.unwrap();
        assert_eq!(sessions["m1"].len(), 2);
        assert!(!sessions.contains_key("m2"), "injected does not count");
    }

    #[tokio::test]
    async fn missing_tables_or_store_read_as_empty() {
        let sid = store().await;
        assert!(load_rollup(&sid).await.unwrap().is_empty());
        assert!(load_table_usage(&sid, None)
            .await
            .unwrap()
            .by_memory
            .is_empty());
        prune_memory_events(&sid, 90).await.unwrap();
        let ghost = unique_sid();
        assert!(load_rollup(&ghost).await.unwrap().is_empty());
        let e = ev(&ghost, "m", UsageKind::Fetched, Utc::now(), None);
        assert!(ingest_memory_events(&ghost, &[e], false).await.is_err());
    }

    /// The rollup rows, through a fresh table handle (a handle opened earlier
    /// can serve an older version).
    async fn rollup_rows(sid: &str) -> HashMap<String, RollupRow> {
        let conn = connect_for(sid).await.unwrap();
        load_rollup_rows(&usage_table(&conn).await.unwrap(), None)
            .await
            .unwrap()
    }

    async fn raw_rows(sid: &str) -> usize {
        let conn = connect_for(sid).await.unwrap();
        let table = open_existing(&conn, MEMORY_EVENTS_TABLE)
            .await
            .unwrap()
            .unwrap();
        table.count_rows(None).await.unwrap()
    }

    /// The race the rollup lock closes: a refresh that read a row, then a
    /// prune that folds that memory's old events and deletes them, then the
    /// refresh writing its stale row back. Without the lock the prune's base
    /// is overwritten and the pruned counts are gone for good.
    #[tokio::test]
    async fn a_prune_cannot_interleave_with_a_refresh() {
        let sid = store().await;
        let now = Utc::now();
        let old = now - chrono::Duration::days(200);
        let events = vec![
            ev(&sid, "m1", UsageKind::Fetched, old, None),
            ev(&sid, "m1", UsageKind::Fetched, old, None),
            ev(&sid, "m1", UsageKind::Fetched, now, None),
        ];
        ingest_memory_events(&sid, &events, false).await.unwrap();

        let (reached, resume) = test_pause::arm(&sid);
        let s1 = sid.clone();
        let refresh = tokio::spawn(async move { refresh_rollup(&s1, &["m1".to_string()]).await });
        reached.notified().await;
        let s2 = sid.clone();
        let prune = tokio::spawn(async move { prune_memory_events(&s2, 90).await });
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        assert!(!prune.is_finished(), "the prune waits for the refresh");
        resume.notify_one();
        refresh.await.unwrap().unwrap();
        prune.await.unwrap().unwrap();

        assert_eq!(raw_rows(&sid).await, 1);
        assert_eq!(load_rollup(&sid).await.unwrap()["m1"].counts.fetched, 3);
        let exact = load_table_usage(&sid, Some("m1"))
            .await
            .unwrap()
            .finish(&sid);
        assert_eq!(exact["m1"].counts.fetched, 3);
    }

    #[tokio::test]
    async fn concurrent_prunes_fold_once() {
        let sid = store().await;
        let old = Utc::now() - chrono::Duration::days(200);
        let events: Vec<_> = (0..5)
            .map(|_| ev(&sid, "m1", UsageKind::Injected, old, Some("s")))
            .collect();
        ingest_memory_events(&sid, &events, false).await.unwrap();
        let (a, b) = tokio::join!(prune_memory_events(&sid, 90), prune_memory_events(&sid, 90));
        a.unwrap();
        b.unwrap();
        let c = &load_rollup(&sid).await.unwrap()["m1"].counts;
        assert_eq!((c.injected, c.injected_sessions), (5, 1));
        assert_eq!(raw_rows(&sid).await, 0);
    }

    /// A cutoff with sub-microsecond digits: the event at the truncated
    /// instant must be either folded and deleted, or neither.
    #[tokio::test]
    async fn prune_cutoff_is_truncated_to_the_column_precision() {
        let sid = store().await;
        let at = trunc_us(Utc::now() - chrono::Duration::days(100));
        ingest_memory_events(&sid, &[ev(&sid, "m1", UsageKind::Fetched, at, None)], false)
            .await
            .unwrap();
        prune_at(&sid, at + chrono::Duration::nanoseconds(500))
            .await
            .unwrap();
        let exact = load_table_usage(&sid, Some("m1"))
            .await
            .unwrap()
            .finish(&sid);
        assert_eq!(exact["m1"].counts.fetched, 1, "counted exactly once");
        assert_eq!(load_rollup(&sid).await.unwrap()["m1"].counts.fetched, 1);
    }

    /// A prune run with a clock far ahead stops its watermark just past the
    /// newest event it folded, so events recorded once the clock is right
    /// again still count.
    #[tokio::test]
    async fn a_future_cutoff_does_not_hide_later_events() {
        let sid = store().await;
        let now = Utc::now();
        ingest_memory_events(
            &sid,
            &[ev(&sid, "m1", UsageKind::Fetched, now, None)],
            false,
        )
        .await
        .unwrap();
        prune_at(&sid, now + chrono::Duration::days(365))
            .await
            .unwrap();
        let later = now + chrono::Duration::seconds(1);
        ingest_memory_events(
            &sid,
            &[ev(&sid, "m1", UsageKind::Fetched, later, None)],
            false,
        )
        .await
        .unwrap();
        let exact = load_table_usage(&sid, Some("m1"))
            .await
            .unwrap()
            .finish(&sid);
        assert_eq!(exact["m1"].counts.fetched, 2);
        assert_eq!(load_rollup(&sid).await.unwrap()["m1"].counts.fetched, 2);
    }

    #[tokio::test]
    async fn unknown_kinds_are_stored_but_not_counted() {
        let sid = store().await;
        let known = EventRow::from(&ev(&sid, "m1", UsageKind::Fetched, Utc::now(), None));
        let mut unknown = known.clone();
        unknown.id = uuid::Uuid::now_v7().to_string();
        unknown.kind = "linked_v9".to_string();
        unknown.surface = "dashboard".to_string();
        assert!(unknown.to_event().is_none());
        ingest_rows(&sid, &[known, unknown], true).await.unwrap();
        assert_eq!(raw_rows(&sid).await, 2, "the newer binary's row is kept");
        assert_eq!(load_rollup(&sid).await.unwrap()["m1"].counts.fetched, 1);
    }

    #[tokio::test]
    async fn reconcile_repairs_a_row_a_failed_refresh_left_behind() {
        let sid = store().await;
        let now = Utc::now();
        ingest_memory_events(
            &sid,
            &[ev(&sid, "m1", UsageKind::Fetched, now, None)],
            false,
        )
        .await
        .unwrap();
        // Rows inserted without their refresh (as if it had failed).
        let conn = connect_for(&sid).await.unwrap();
        let table = events_table(&conn).await.unwrap();
        let more: Vec<EventRow> = (0..2)
            .map(|_| EventRow::from(&ev(&sid, "m1", UsageKind::Fetched, now, None)))
            .collect();
        table
            .add(reader(events_batch(&more).unwrap()))
            .execute()
            .await
            .unwrap();
        assert_eq!(load_rollup(&sid).await.unwrap()["m1"].counts.fetched, 1);
        reconcile_rollup(&sid).await.unwrap();
        assert_eq!(load_rollup(&sid).await.unwrap()["m1"].counts.fetched, 3);
    }

    #[tokio::test]
    async fn refresh_of_more_ids_than_one_filter_holds_runs_in_chunks() {
        let sid = store().await;
        let now = Utc::now();
        let events: Vec<_> = (0..MAX_IN_LIST + 3)
            .map(|i| ev(&sid, &format!("m{i:04}"), UsageKind::Fetched, now, None))
            .collect();
        ingest_memory_events(&sid, &events, false).await.unwrap();
        let rollup = load_rollup(&sid).await.unwrap();
        assert_eq!(rollup.len(), MAX_IN_LIST + 3);
        assert!(rollup.values().all(|u| u.counts.fetched == 1));
    }

    #[tokio::test]
    async fn reads_create_nothing() {
        let ghost = unique_sid();
        let parent = crate::telemetry::persistence::lancedb_root(&ghost)
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        std::fs::create_dir_all(&parent).unwrap();
        assert!(load_rollup_entries(&ghost).await.unwrap().is_empty());
        assert!(load_table_usage(&ghost, None)
            .await
            .unwrap()
            .by_memory
            .is_empty());
        let mut series = DailySeries::empty(3, Utc::now().date_naive());
        load_series_table(&ghost, None, &mut series).await.unwrap();
        assert!(returned_sessions_table(&ghost, None)
            .await
            .unwrap()
            .is_empty());
        reconcile_rollup(&ghost).await.unwrap();
        prune_memory_events(&ghost, 1).await.unwrap();
        optimize_memory_events(&ghost).await.unwrap();
        assert!(
            std::fs::read_dir(&parent).unwrap().next().is_none(),
            "no lancedb/, no lock file"
        );
    }

    async fn indexed_columns(sid: &str, name: &str) -> Vec<String> {
        let conn = connect_existing(sid).await.unwrap().unwrap();
        let table = open_existing(&conn, name).await.unwrap().unwrap();
        let mut cols: Vec<String> = table
            .list_indices()
            .await
            .unwrap()
            .into_iter()
            .flat_map(|idx| idx.columns)
            .collect();
        cols.sort();
        cols
    }

    /// The index is created once, on an empty table, and a failure there was
    /// only a warning; a table from an older binary never had one. Optimize
    /// is the pass that runs again, so it is what restores it.
    #[tokio::test]
    async fn optimize_creates_a_missing_memory_id_index() {
        let sid = store().await;
        let now = Utc::now();
        let events: Vec<MemoryEvent> = (0..40)
            .map(|i| ev(&sid, &format!("m{}", i % 5), UsageKind::Fetched, now, None))
            .collect();
        ingest_memory_events(&sid, &events, true).await.unwrap();

        // As a table whose index creation failed, or that predates the list.
        let conn = connect_existing(&sid).await.unwrap().unwrap();
        let table = open_existing(&conn, MEMORY_EVENTS_TABLE)
            .await
            .unwrap()
            .unwrap();
        for idx in table.list_indices().await.unwrap() {
            if idx.columns == ["memory_id"] {
                table.drop_index(&idx.name).await.unwrap();
            }
        }
        assert!(
            !indexed_columns(&sid, MEMORY_EVENTS_TABLE)
                .await
                .contains(&"memory_id".to_string()),
            "the fixture still has the index"
        );

        optimize_memory_events(&sid).await.unwrap();
        assert_eq!(
            indexed_columns(&sid, MEMORY_EVENTS_TABLE).await,
            vec!["id", "memory_id", "ts"]
        );
        assert_eq!(
            indexed_columns(&sid, MEMORY_USAGE_TABLE).await,
            vec!["memory_id"]
        );
        // The data is untouched and a second pass creates nothing new.
        optimize_memory_events(&sid).await.unwrap();
        assert_eq!(
            indexed_columns(&sid, MEMORY_EVENTS_TABLE).await,
            vec!["id", "memory_id", "ts"]
        );
        let rollup = load_rollup(&sid).await.unwrap();
        assert_eq!(rollup["m0"].counts.fetched, 8);
    }
}
