//! The `hook_events` table (see [`crate::telemetry::hook_events`]).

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
use crate::telemetry::hook_events::{
    retention_cutoff, Groups, HookEvent, HookPath, HOOK_EVENTS_TABLE,
};

/// The nullable column a received row fills. A table gets it only when the
/// first such row is written, so a machine without sync keeps the schema
/// older binaries write.
const DEVICE_COLUMN: &str = "device";

fn device_field() -> Field {
    Field::new(DEVICE_COLUMN, DataType::Utf8, true)
}

/// The base schema, plus the device column when `with_device`.
fn schema_with(with_device: bool) -> Arc<Schema> {
    let mut fields: Vec<Field> = schema()
        .fields()
        .iter()
        .map(|f| f.as_ref().clone())
        .collect();
    if with_device {
        fields.push(device_field());
    }
    Arc::new(Schema::new(fields))
}

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            false,
        ),
        Field::new("hook", DataType::Utf8, false),
        Field::new("duration_ms", DataType::Float64, false),
        Field::new("ok", DataType::Boolean, false),
        Field::new("path", DataType::Utf8, false),
        Field::new("session_id", DataType::Utf8, true),
    ]))
}

async fn open_table(conn: &Connection) -> Option<Table> {
    conn.open_table(HOOK_EVENTS_TABLE).execute().await.ok()
}

async fn open_or_create(conn: &Connection) -> Result<Table> {
    if let Some(t) = open_table(conn).await {
        return Ok(t);
    }
    let table = match conn
        .create_empty_table(HOOK_EVENTS_TABLE, schema())
        .execute()
        .await
    {
        Ok(t) => t,
        // Another writer created it between our open and our create.
        Err(e) => match open_table(conn).await {
            Some(t) => return Ok(t),
            None => return Err(e).context("creating hook_events table"),
        },
    };
    // `ts` serves the retention prune and the newest-first sample reads;
    // `id` lets the drain's `merge_insert` find matches without a full scan.
    for column in ["ts", "id"] {
        if let Err(e) = table
            .create_index(&[column], lancedb::index::Index::BTree(Default::default()))
            .execute()
            .await
        {
            tracing::warn!("hook_events: failed to create BTree index on {column}: {e}");
        }
    }
    Ok(table)
}

/// Whether the table has the device column, adding it first when `need`.
/// A batch without the column still writes to a table that has it (Lance
/// fills a missing nullable column with nulls), so an older binary's writes
/// and a write racing the `add_columns` keep working; the test
/// `a_received_row_adds_the_device_column_once_and_old_rows_stay` pins it.
async fn device_column(table: &Table, need: bool) -> Result<bool> {
    use lancedb::table::NewColumnTransform;
    let has = |s: &Schema| s.field_with_name(DEVICE_COLUMN).is_ok();
    let live = table.schema().await.context("reading hook_events schema")?;
    if has(&live) || !need {
        return Ok(has(&live));
    }
    let added = table
        .add_columns()
        .transform(NewColumnTransform::AllNulls(Arc::new(Schema::new(vec![
            device_field(),
        ]))))
        .execute()
        .await;
    if let Err(e) = added {
        // Another writer may have added it meanwhile.
        let live = table.schema().await.context("reading hook_events schema")?;
        if !has(&live) {
            return Err(e).context("adding the device column to hook_events");
        }
    }
    Ok(true)
}

fn to_batch(events: &[HookEvent], with_device: bool) -> Result<RecordBatch> {
    let ts = TimestampMicrosecondArray::from(
        events
            .iter()
            .map(|e| e.ts.timestamp_micros())
            .collect::<Vec<_>>(),
    )
    .with_timezone(Arc::<str>::from("UTC"));
    let arrays: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(
            events.iter().map(|e| e.id.as_str()).collect::<Vec<_>>(),
        )),
        Arc::new(ts),
        Arc::new(StringArray::from(
            events.iter().map(|e| e.hook.as_str()).collect::<Vec<_>>(),
        )),
        Arc::new(Float64Array::from(
            events.iter().map(|e| e.duration_ms).collect::<Vec<_>>(),
        )),
        Arc::new(BooleanArray::from(
            events.iter().map(|e| e.ok).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            events.iter().map(|e| e.path.as_str()).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            events
                .iter()
                .map(|e| e.session_id.as_deref())
                .collect::<Vec<_>>(),
        )),
    ];
    let mut arrays = arrays;
    if with_device {
        arrays.push(Arc::new(StringArray::from(
            events
                .iter()
                .map(|e| e.device.as_deref())
                .collect::<Vec<_>>(),
        )));
    }
    RecordBatch::try_new(schema_with(with_device), arrays)
        .context("building hook_events RecordBatch")
}

pub(crate) async fn append(project_id: &str, events: &[HookEvent], dedupe: bool) -> Result<()> {
    let conn = connect_for(project_id).await?;
    let table = open_or_create(&conn).await?;
    let with_device = device_column(&table, events.iter().any(|e| e.device.is_some())).await?;
    let batch = to_batch(events, with_device)?;
    let schema = batch.schema();
    let reader: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(
        vec![Ok(batch)].into_iter(),
        schema,
    ));
    if dedupe {
        let mut op = table.merge_insert(&["id"]);
        op.when_not_matched_insert_all();
        op.execute(reader)
            .await
            .context("merging hook_events rows")?;
    } else {
        table
            .add(reader)
            .execute()
            .await
            .context("appending hook_events rows")?;
    }
    Ok(())
}

pub(crate) fn ts_literal(ts: DateTime<Utc>) -> String {
    format!("TIMESTAMP '{}'", ts.format("%Y-%m-%d %H:%M:%S%.6f%:z"))
}

/// SQL string literal ([`crate::sql::sql_str`]). Hook names come from our
/// own writers, but a drained JSONL file is a file on disk, so quote
/// defensively.
pub(crate) use crate::sql::sql_str as str_literal;

pub(crate) async fn load_groups(
    project_id: &str,
    retention_days: Option<u64>,
    sample_cap: usize,
) -> Result<Groups> {
    let mut groups = Groups::new();
    let Ok(conn) = connect_for(project_id).await else {
        return Ok(groups);
    };
    let Some(table) = open_table(&conn).await else {
        return Ok(groups);
    };
    let window =
        retention_cutoff(retention_days, Utc::now()).map(|c| format!("ts >= {}", ts_literal(c)));

    // Pass 1: counts over the whole window. Samples are not kept here; the
    // window can hold far more rows than the percentile cap.
    let mut query = table
        .query()
        .select(crate::backend::lance::memories::project_columns(vec![
            "hook".into(),
            "path".into(),
            "ok".into(),
            "duration_ms".into(),
            "ts".into(),
        ]));
    if let Some(w) = &window {
        query = query.only_if(w.clone());
    }
    let mut stream = query.execute().await.context("scanning hook_events")?;
    while let Some(batch) = stream.next().await {
        let batch = batch.context("reading hook_events batch")?;
        let hook = str_col(&batch, "hook")?;
        let path = str_col(&batch, "path")?;
        let ok = bool_col(&batch, "ok")?;
        let ms = f64_col(&batch, "duration_ms")?;
        let ts = ts_col(&batch)?;
        for i in 0..batch.num_rows() {
            let Some(p) = HookPath::parse(path.value(i)) else {
                continue;
            };
            let Some(t) = DateTime::<Utc>::from_timestamp_micros(ts.value(i)) else {
                continue;
            };
            let g = groups.entry((hook.value(i).to_string(), p)).or_default();
            g.calls += 1;
            if !ok.value(i) {
                g.errors += 1;
            }
            g.sum_ms += ms.value(i);
            g.oldest = Some(g.oldest.map_or(t, |o| o.min(t)));
        }
    }
    drop(stream);

    // Pass 2: newest samples per group, pushed down as ORDER BY .. LIMIT.
    for ((hook, path), g) in groups.iter_mut() {
        let mut filter = format!(
            "hook = {} AND path = {}",
            str_literal(hook),
            str_literal(path.as_str())
        );
        if let Some(w) = &window {
            filter.push_str(" AND ");
            filter.push_str(w);
        }
        let mut stream = table
            .query()
            .select(crate::backend::lance::memories::project_columns(vec![
                "ts".into(),
                "duration_ms".into(),
            ]))
            .only_if(filter)
            .order_by(Some(vec![ColumnOrdering::desc_nulls_last(
                "ts".to_string(),
            )]))
            .limit(sample_cap)
            .execute()
            .await
            .context("reading hook_events samples")?;
        while let Some(batch) = stream.next().await {
            let batch = batch.context("reading hook_events sample batch")?;
            let ts = ts_col(&batch)?;
            let ms = f64_col(&batch, "duration_ms")?;
            for i in 0..batch.num_rows() {
                if let Some(t) = DateTime::<Utc>::from_timestamp_micros(ts.value(i)) {
                    g.samples.push((t, ms.value(i)));
                }
            }
        }
    }
    Ok(groups)
}

/// Every row of the table in the LanceDB folder `conn` opened, or none when
/// there is no table: the one-time import into LMDB (plan phase 3). A row
/// whose path or time does not parse is left out, as the reads leave it.
#[cfg(feature = "store-lmdb")]
pub(crate) async fn read_all(conn: &Connection) -> Result<Vec<HookEvent>> {
    let table = match conn.open_table(HOOK_EVENTS_TABLE).execute().await {
        Ok(t) => t,
        Err(lancedb::Error::TableNotFound { .. }) => return Ok(Vec::new()),
        Err(e) => return Err(e).context("opening hook_events"),
    };
    let mut stream = table
        .query()
        .execute()
        .await
        .context("scanning hook_events")?;
    let mut out = Vec::new();
    while let Some(batch) = stream.next().await {
        let batch = batch.context("reading hook_events batch")?;
        let id = str_col(&batch, "id")?;
        let hook = str_col(&batch, "hook")?;
        let path = str_col(&batch, "path")?;
        let ok = bool_col(&batch, "ok")?;
        let ms = f64_col(&batch, "duration_ms")?;
        let ts = ts_col(&batch)?;
        let session = str_col(&batch, "session_id")?;
        // Only a table that received another device's row has the column.
        let device = batch
            .column_by_name(DEVICE_COLUMN)
            .and_then(|c| c.as_any().downcast_ref::<StringArray>());
        for i in 0..batch.num_rows() {
            let (Some(p), Some(t)) = (
                HookPath::parse(path.value(i)),
                DateTime::<Utc>::from_timestamp_micros(ts.value(i)),
            ) else {
                continue;
            };
            out.push(HookEvent {
                id: id.value(i).to_owned(),
                ts: t,
                hook: hook.value(i).to_owned(),
                duration_ms: ms.value(i),
                ok: ok.value(i),
                path: p,
                session_id: (!session.is_null(i)).then(|| session.value(i).to_owned()),
                device: device
                    .filter(|d| !d.is_null(i))
                    .map(|d| d.value(i).to_owned()),
            });
        }
    }
    Ok(out)
}

fn str_col<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a StringArray> {
    batch
        .column_by_name(name)
        .with_context(|| format!("hook_events: missing {name} column"))?
        .as_any()
        .downcast_ref::<StringArray>()
        .with_context(|| format!("hook_events: {name} is not Utf8"))
}

fn bool_col<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a BooleanArray> {
    batch
        .column_by_name(name)
        .with_context(|| format!("hook_events: missing {name} column"))?
        .as_any()
        .downcast_ref::<BooleanArray>()
        .with_context(|| format!("hook_events: {name} is not Boolean"))
}

fn f64_col<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a Float64Array> {
    batch
        .column_by_name(name)
        .with_context(|| format!("hook_events: missing {name} column"))?
        .as_any()
        .downcast_ref::<Float64Array>()
        .with_context(|| format!("hook_events: {name} is not Float64"))
}

fn ts_col(batch: &RecordBatch) -> Result<&TimestampMicrosecondArray> {
    batch
        .column_by_name("ts")
        .context("hook_events: missing ts column")?
        .as_any()
        .downcast_ref::<TimestampMicrosecondArray>()
        .context("hook_events: ts is not Timestamp(Microsecond)")
}

pub(crate) async fn prune(project_id: &str, retention_days: u64) -> Result<()> {
    let conn = connect_for(project_id).await?;
    let Some(table) = open_table(&conn).await else {
        return Ok(());
    };
    let Some(cutoff) = retention_cutoff(Some(retention_days), Utc::now()) else {
        return Ok(());
    };
    table
        .delete(&format!("ts < {}", ts_literal(cutoff)))
        .await
        .with_context(|| format!("pruning hook_events for project {project_id}"))?;
    Ok(())
}

pub(crate) async fn optimize(project_id: &str) -> Result<()> {
    let conn = connect_for(project_id).await?;
    let Some(table) = open_table(&conn).await else {
        return Ok(());
    };
    table
        .optimize(lancedb::table::OptimizeAction::All)
        .await
        .with_context(|| format!("optimizing hook_events for project {project_id}"))?;
    Ok(())
}

// These drive `crate::telemetry`, which reaches LMDB when it is the active
// backend; the LMDB side is held to them by `telemetry_parity_tests`.
#[cfg(all(test, not(feature = "store-lmdb")))]
mod tests {
    use super::*;
    use crate::telemetry::hook_events::{append_hook_events, PERCENTILE_SAMPLES};

    async fn project() -> String {
        use std::sync::atomic::{AtomicU64, Ordering};
        static N: AtomicU64 = AtomicU64::new(0);
        let pid = format!(
            "test-hookev-lance-{:016x}",
            N.fetch_add(1, Ordering::Relaxed)
        );
        let parent = crate::telemetry::persistence::lancedb_root(&pid)
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        tokio::fs::create_dir_all(&parent).await.unwrap();
        pid
    }

    fn ev(id: &str, ts: DateTime<Utc>, hook: &str, ms: f64, ok: bool, path: HookPath) -> HookEvent {
        HookEvent {
            id: id.to_string(),
            ts,
            hook: hook.to_string(),
            duration_ms: ms,
            ok,
            path,
            session_id: Some("s".to_string()),
            device: None,
        }
    }

    #[tokio::test]
    async fn a_received_row_adds_the_device_column_once_and_old_rows_stay() {
        let pid = project().await;
        let now = Utc::now();
        append_hook_events(
            &pid,
            &[ev("l1", now, "pre-tool-use", 1.0, true, HookPath::Daemon)],
            false,
        )
        .await
        .unwrap();
        let conn = connect_for(&pid).await.unwrap();
        let has = |t: &Table| {
            let t = t.clone();
            async move {
                t.schema()
                    .await
                    .unwrap()
                    .field_with_name(DEVICE_COLUMN)
                    .is_ok()
            }
        };
        let table = open_table(&conn).await.unwrap();
        assert!(!has(&table).await, "a local row does not change the schema");
        let mut remote = ev("r1", now, "pre-tool-use", 3.0, true, HookPath::InProcess);
        remote.device = Some("00000000000000aa".into());
        append_hook_events(&pid, std::slice::from_ref(&remote), true)
            .await
            .unwrap();
        let table = open_table(&conn).await.unwrap();
        assert!(has(&table).await);
        // Local rows keep going in (null device), and the dedupe still holds.
        append_hook_events(
            &pid,
            &[ev("l2", now, "pre-tool-use", 2.0, true, HookPath::Daemon)],
            false,
        )
        .await
        .unwrap();
        append_hook_events(&pid, &[remote], true).await.unwrap();
        // A batch without the column (an older binary's) still writes.
        let old_shape = to_batch(
            &[ev("l3", now, "pre-tool-use", 2.0, true, HookPath::Daemon)],
            false,
        )
        .unwrap();
        let schema = old_shape.schema();
        open_table(&conn)
            .await
            .unwrap()
            .add(Box::new(RecordBatchIterator::new(
                vec![Ok(old_shape)].into_iter(),
                schema,
            )) as Box<dyn RecordBatchReader + Send>)
            .execute()
            .await
            .unwrap();
        let groups = load_groups(&pid, None, PERCENTILE_SAMPLES).await.unwrap();
        let calls: u64 = groups.values().map(|g| g.calls).sum();
        assert_eq!(calls, 4);
    }
}
