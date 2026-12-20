//! The `stats_events` table: the per-store log of tool calls, stage
//! timings and query outcomes (see [`crate::telemetry::persistence`]).

use std::sync::Arc;

use anyhow::{Context, Result};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, RecordBatch, RecordBatchIterator,
    RecordBatchReader, StringArray, TimestampMicrosecondArray,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use chrono::{DateTime, Utc};
use futures_util::stream::StreamExt;
use lancedb::query::{ColumnOrdering, ExecutableQuery, QueryBase};
use lancedb::{Connection, Table};

use super::connect_for;
use crate::telemetry::collector::{EventRow, EventType};
use crate::telemetry::persistence::STARTUP_REPLAY_CAP;

const TABLE_NAME: &str = "stats_events";

fn events_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        // `ts` is a real timestamp column so that `prune_older_than` can use
        // a typed comparison and so a BTree scalar index makes both pruning
        // and recency reads cheap. Stored as microseconds-since-epoch in
        // UTC (chrono::DateTime<Utc> serializes losslessly within
        // microsecond precision).
        Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            false,
        ),
        Field::new("event_type", DataType::Utf8, false),
        Field::new("tool", DataType::Utf8, true),
        Field::new("stage", DataType::Utf8, true),
        Field::new("duration_ms", DataType::Float64, true),
        Field::new("success", DataType::Boolean, true),
        Field::new("hit", DataType::Boolean, true),
        Field::new("retrieval_quality", DataType::Utf8, true),
        Field::new("session_id", DataType::Utf8, true),
        // Added for §11.3 promotion: JSON-encoded Vec<String> of memory ids
        // on `retrieval` rows; null elsewhere. Nullable so pre-existing rows
        // rebuilt into the new table stay valid.
        Field::new("memory_ids", DataType::Utf8, true),
    ]))
}

async fn ensure_table(conn: &Connection) -> Result<Table> {
    match conn.open_table(TABLE_NAME).execute().await {
        Ok(t) => {
            // One-shot rebuild for tables created before the `memory_ids`
            // column existed (`stats_events` is deliberately outside the
            // manifest schema-version bump, which governs the memories
            // table only). Recent rows are preserved through the tolerant
            // reader; append then proceeds against the new schema.
            let has_memory_ids = t
                .schema()
                .await
                .map(|s| s.column_with_name("memory_ids").is_some())
                .unwrap_or(true);
            if has_memory_ids {
                return Ok(t);
            }
            tracing::info!("stats: rebuilding stats_events with the memory_ids column");
            let mut preserved = Vec::new();
            // ORDER BY ts DESC before the cap: an unordered Lance scan returns
            // insertion order (oldest first), which would preserve the oldest
            // rows and silently discard the recent history the rebuild exists
            // to keep.
            let mut stream = t
                .query()
                .order_by(Some(vec![ColumnOrdering::desc_nulls_last(
                    "ts".to_string(),
                )]))
                .limit(STARTUP_REPLAY_CAP)
                .execute()
                .await
                .context("reading stats_events for rebuild")?;
            while let Some(batch_result) = stream.next().await {
                let batch = batch_result.context("reading stats_events batch")?;
                preserved.extend(batch_to_events(&batch)?);
            }
            drop(stream);
            // Restore ascending order for the re-append so the rebuilt table
            // keeps chronological insertion order.
            preserved.reverse();
            conn.drop_table(TABLE_NAME, &[])
                .await
                .context("dropping pre-memory_ids stats_events table")?;
            let table = conn
                .create_empty_table(TABLE_NAME, events_schema())
                .execute()
                .await
                .context("recreating stats_events table")?;
            if let Err(e) = table
                .create_index(&["ts"], lancedb::index::Index::BTree(Default::default()))
                .execute()
                .await
            {
                tracing::warn!("stats: failed to create BTree index on ts: {e}");
            }
            if !preserved.is_empty() {
                let batch = events_to_batch(&preserved)?;
                let schema = batch.schema();
                let batches = RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema);
                let reader: Box<dyn RecordBatchReader + Send> = Box::new(batches);
                table
                    .add(reader)
                    .execute()
                    .await
                    .context("re-appending preserved stats_events rows")?;
            }
            Ok(table)
        }
        Err(_) => {
            let table = conn
                .create_empty_table(TABLE_NAME, events_schema())
                .execute()
                .await
                .context("creating stats_events table")?;
            // BTree on `ts` makes pruning and recency reads cheap; without
            // it both operations require a full table scan.
            if let Err(e) = table
                .create_index(&["ts"], lancedb::index::Index::BTree(Default::default()))
                .execute()
                .await
            {
                tracing::warn!("stats: failed to create BTree index on ts: {e}");
            }
            Ok(table)
        }
    }
}

pub(crate) async fn append(project_id: &str, events: &[EventRow]) -> Result<()> {
    let conn = connect_for(project_id).await?;
    let table = ensure_table(&conn).await?;
    let batch = events_to_batch(events)?;
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema);
    // lancedb 0.30's `add<T: Scannable>` no longer infers through the concrete
    // iterator type; coerce to the trait object it implements `Scannable` for.
    let reader: Box<dyn RecordBatchReader + Send> = Box::new(batches);
    table
        .add(reader)
        .execute()
        .await
        .context("appending stats_events rows")?;
    Ok(())
}

fn events_to_batch(events: &[EventRow]) -> Result<RecordBatch> {
    let schema = events_schema();
    let mut ts: Vec<i64> = Vec::with_capacity(events.len());
    let mut event_type: Vec<String> = Vec::with_capacity(events.len());
    let mut tool: Vec<Option<String>> = Vec::with_capacity(events.len());
    let mut stage: Vec<Option<String>> = Vec::with_capacity(events.len());
    let mut duration_ms: Vec<Option<f64>> = Vec::with_capacity(events.len());
    let mut success: Vec<Option<bool>> = Vec::with_capacity(events.len());
    let mut hit: Vec<Option<bool>> = Vec::with_capacity(events.len());
    let mut retrieval_quality: Vec<Option<String>> = Vec::with_capacity(events.len());
    let mut session_id: Vec<Option<String>> = Vec::with_capacity(events.len());
    let mut memory_ids: Vec<Option<String>> = Vec::with_capacity(events.len());

    for ev in events {
        ts.push(ev.ts.timestamp_micros());
        event_type.push(ev.event_type.as_str().to_string());
        tool.push(ev.tool.clone());
        stage.push(ev.stage.clone());
        duration_ms.push(ev.duration_ms);
        success.push(ev.success);
        hit.push(ev.hit);
        retrieval_quality.push(ev.retrieval_quality.clone());
        session_id.push(ev.session_id.clone());
        memory_ids.push(ev.memory_ids.clone());
    }

    let ts_array = TimestampMicrosecondArray::from(ts).with_timezone(Arc::<str>::from("UTC"));
    let arrays: Vec<ArrayRef> = vec![
        Arc::new(ts_array),
        Arc::new(StringArray::from(event_type)),
        Arc::new(StringArray::from(tool)),
        Arc::new(StringArray::from(stage)),
        Arc::new(Float64Array::from(duration_ms)),
        Arc::new(BooleanArray::from(success)),
        Arc::new(BooleanArray::from(hit)),
        Arc::new(StringArray::from(retrieval_quality)),
        Arc::new(StringArray::from(session_id)),
        Arc::new(StringArray::from(memory_ids)),
    ];

    RecordBatch::try_new(schema, arrays).context("building stats_events RecordBatch")
}

/// Read up to `cap` most-recent rows for the given project, returned in
/// chronological order (oldest first) for safe replay.
///
/// Uses LanceDB's `ORDER BY ts DESC LIMIT cap` pushdown (via `order_by`, added
/// in lancedb 0.30) so only the newest `cap` rows are read, then reverses them
/// into chronological order — rather than scanning the whole table and sorting
/// in memory.
///
/// Returns `Ok(empty)` when no data exists for the project, including the
/// case where the project's parent directory hasn't been initialized.
pub(crate) async fn load_recent(project_id: &str, cap: usize) -> Result<Vec<EventRow>> {
    let conn = match connect_for(project_id).await {
        Ok(c) => c,
        // Parent dir doesn't exist (uninitialized project) or other open
        // failure — treat as "no data yet" rather than propagating.
        Err(_) => return Ok(Vec::new()),
    };
    let table = match conn.open_table(TABLE_NAME).execute().await {
        Ok(t) => t,
        Err(_) => return Ok(Vec::new()),
    };

    // Push `ORDER BY ts DESC LIMIT cap` into LanceDB so only the most-recent
    // `cap` rows are scanned/returned, instead of reading the whole table and
    // sorting in memory. `order_by` (via `ColumnOrdering`) was added in
    // lancedb 0.30 — before that the query builder had no ordering, which is
    // why this used to be a full scan + in-memory sort (finding #16).
    let mut stream = table
        .query()
        .order_by(Some(vec![ColumnOrdering::desc_nulls_last(
            "ts".to_string(),
        )]))
        .limit(cap)
        .execute()
        .await
        .context("querying stats_events table")?;

    let mut events = Vec::new();
    while let Some(batch_result) = stream.next().await {
        let batch = batch_result.context("reading stats_events batch")?;
        events.extend(batch_to_events(&batch)?);
    }
    // The query returns newest-first; the caller's contract is ascending
    // chronological order.
    events.reverse();
    Ok(events)
}

/// Every row of the table in the LanceDB folder `conn` opened, or none when
/// there is no table: the one-time import into LMDB (plan phase 3).
#[cfg(feature = "store-lmdb")]
pub(crate) async fn read_all(conn: &Connection) -> Result<Vec<EventRow>> {
    let table = match conn.open_table(TABLE_NAME).execute().await {
        Ok(t) => t,
        Err(lancedb::Error::TableNotFound { .. }) => return Ok(Vec::new()),
        Err(e) => return Err(e).context("opening stats_events"),
    };
    let mut stream = table
        .query()
        .execute()
        .await
        .context("scanning stats_events")?;
    let mut out = Vec::new();
    while let Some(batch) = stream.next().await {
        out.extend(batch_to_events(
            &batch.context("reading stats_events batch")?,
        )?);
    }
    Ok(out)
}

fn batch_to_events(batch: &RecordBatch) -> Result<Vec<EventRow>> {
    let ts = batch
        .column_by_name("ts")
        .context("missing ts column")?
        .as_any()
        .downcast_ref::<TimestampMicrosecondArray>()
        .context("ts column is not Timestamp(Microsecond)")?;
    let event_type = batch
        .column_by_name("event_type")
        .context("missing event_type column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("event_type column is not Utf8")?;
    let tool = batch
        .column_by_name("tool")
        .context("missing tool column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("tool column is not Utf8")?;
    let stage = batch
        .column_by_name("stage")
        .context("missing stage column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("stage column is not Utf8")?;
    let duration_ms = batch
        .column_by_name("duration_ms")
        .context("missing duration_ms column")?
        .as_any()
        .downcast_ref::<Float64Array>()
        .context("duration_ms column is not Float64")?;
    let success = batch
        .column_by_name("success")
        .context("missing success column")?
        .as_any()
        .downcast_ref::<BooleanArray>()
        .context("success column is not Boolean")?;
    let hit = batch
        .column_by_name("hit")
        .context("missing hit column")?
        .as_any()
        .downcast_ref::<BooleanArray>()
        .context("hit column is not Boolean")?;
    let retrieval_quality = batch
        .column_by_name("retrieval_quality")
        .context("missing retrieval_quality column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("retrieval_quality column is not Utf8")?;
    let session_id = batch
        .column_by_name("session_id")
        .context("missing session_id column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("session_id column is not Utf8")?;

    // Tolerant read: rows written before the column existed have no
    // `memory_ids` — treat as null rather than failing the whole batch.
    let memory_ids = batch
        .column_by_name("memory_ids")
        .and_then(|c| c.as_any().downcast_ref::<StringArray>());

    let mut rows = Vec::with_capacity(batch.num_rows());
    for i in 0..batch.num_rows() {
        let micros = ts.value(i);
        let parsed_ts = DateTime::<Utc>::from_timestamp_micros(micros)
            .with_context(|| format!("invalid ts microseconds: {micros}"))?;
        let event_type = EventType::parse_label(event_type.value(i)).unwrap_or(EventType::ToolCall);
        rows.push(EventRow {
            ts: parsed_ts,
            event_type,
            tool: nullable_str(tool, i),
            stage: nullable_str(stage, i),
            duration_ms: nullable_f64(duration_ms, i),
            success: nullable_bool(success, i),
            hit: nullable_bool(hit, i),
            retrieval_quality: nullable_str(retrieval_quality, i),
            session_id: nullable_str(session_id, i),
            memory_ids: memory_ids.and_then(|arr| nullable_str(arr, i)),
        });
    }
    Ok(rows)
}

fn nullable_str(arr: &StringArray, i: usize) -> Option<String> {
    if arr.is_null(i) {
        None
    } else {
        Some(arr.value(i).to_string())
    }
}

fn nullable_f64(arr: &Float64Array, i: usize) -> Option<f64> {
    if arr.is_null(i) {
        None
    } else {
        Some(arr.value(i))
    }
}

fn nullable_bool(arr: &BooleanArray, i: usize) -> Option<bool> {
    if arr.is_null(i) {
        None
    } else {
        Some(arr.value(i))
    }
}

/// Delete events older than `retention_days`. Callers skip this entirely
/// when `[stats].retention_days` is `None` (explicit unlimited retention —
/// the config default is `Some(90)`); validation rejects 0, so the cutoff
/// is always strictly in the past. Invoked periodically by the flush task
/// and opportunistically by `gc`.
pub(crate) async fn prune_older_than(project_id: &str, retention_days: u64) -> Result<()> {
    let conn = connect_for(project_id).await?;
    let table = match conn.open_table(TABLE_NAME).execute().await {
        Ok(t) => t,
        Err(_) => return Ok(()),
    };
    let cutoff = Utc::now() - chrono::Duration::days(retention_days as i64);
    // Use a typed timestamp comparison so the BTree index can serve the
    // predicate. DataFusion accepts `TIMESTAMP '<rfc3339>'` literals.
    let predicate = format!(
        "ts < TIMESTAMP '{}'",
        cutoff.format("%Y-%m-%d %H:%M:%S%.6f%:z")
    );
    table
        .delete(&predicate)
        .await
        .with_context(|| format!("pruning stats_events for project {project_id}"))?;
    Ok(())
}

/// Run `Table::optimize()` to compact small Lance fragments and prune old
/// dataset versions of the `stats_events` table. Idempotent and safe to call
/// concurrently with appends — Lance handles concurrent versioning, and
/// version pruning keeps the lancedb-default 7 days of versions. Callers
/// (the flush task, `gc`) treat failures as non-fatal: compaction is an
/// optimization, not a correctness requirement.
pub(crate) async fn optimize_table(project_id: &str) -> Result<()> {
    let conn = connect_for(project_id).await?;
    let table = match conn.open_table(TABLE_NAME).execute().await {
        Ok(t) => t,
        Err(_) => return Ok(()),
    };
    table
        .optimize(lancedb::table::OptimizeAction::All)
        .await
        .with_context(|| format!("optimizing stats_events for project {project_id}"))?;
    Ok(())
}
