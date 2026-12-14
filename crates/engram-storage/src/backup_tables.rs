//! Dump and load the LanceDB tables of a store that cannot be rebuilt from
//! its files, for `engramdb sync backup` / `sync restore`
//! (`engramdb::ops::backup` holds the policy).
//!
//! A store's `memories`, `chunks` and `edges` tables are derived: `reindex`
//! rebuilds them from the `.md` files ([`DERIVED_TABLES`]). Every other
//! table holds data that exists nowhere else: usage events and their rollup
//! (`memory_events`, `memory_usage`), hook calls (`hook_events`), tool
//! statistics (`stats_events`), daemon metrics, and the conversation index
//! (`conversations`, whose rows keep a first prompt and a curated summary
//! after the transcript copy behind them aged out). Those are written to one
//! Arrow IPC file per table, which keeps the exact schema and every value,
//! and created again from it on restore.
//!
//! A dump reads one table version (Lance reads are snapshots). Two tables
//! that are written together, the usage events and their rollup, are read
//! under the store's rollup lock, so a prune cannot fall between the two
//! reads.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use arrow_array::{RecordBatch, RecordBatchIterator};
use futures_util::stream::StreamExt;
use lancedb::query::ExecutableQuery;

use crate::telemetry::persistence::lancedb_root;

/// The tables `reindex` rebuilds from a store's files. A backup leaves them
/// out.
pub const DERIVED_TABLES: &[&str] = &["memories", "chunks", "edges"];

/// The file extension of a dumped table.
pub const DUMP_EXTENSION: &str = "arrow";

/// The LanceDB directory of a store (`global`, a group id, a project id).
pub fn store_lancedb_dir(store_id: &str) -> Result<PathBuf> {
    lancedb_root(store_id)
}

async fn connect(dir: &Path) -> Result<lancedb::Connection> {
    let path = dir
        .to_str()
        .with_context(|| format!("{} is not valid UTF-8", dir.display()))?;
    lancedb::connect(path)
        .execute()
        .await
        .with_context(|| format!("opening LanceDB at {}", dir.display()))
}

/// Write every table of `store_id` that is not derived into `out_dir`, one
/// `<table>.arrow` file each. Returns the names written, sorted. A store with
/// no LanceDB directory has nothing to dump.
pub async fn dump_tables(store_id: &str, out_dir: &Path) -> Result<Vec<String>> {
    let dir = lancedb_root(store_id)?;
    if !tokio::fs::metadata(&dir)
        .await
        .map(|m| m.is_dir())
        .unwrap_or(false)
    {
        return Ok(Vec::new());
    }
    // The usage events and their rollup must come from one consistent
    // moment: a prune writes the rollup first and deletes the raw events
    // after, so reading the rollup before a prune and the events after it
    // would lose the pruned counts.
    let _rollup = crate::telemetry::memory_events::rollup_lock_for_backup(store_id).await?;
    let conn = connect(&dir).await?;
    let mut names = conn
        .table_names()
        .execute()
        .await
        .context("listing LanceDB tables")?;
    names.retain(|n| !DERIVED_TABLES.contains(&n.as_str()));
    names.sort();
    if names.is_empty() {
        return Ok(names);
    }
    create_private_dir(out_dir)?;
    for name in &names {
        let table = conn
            .open_table(name)
            .execute()
            .await
            .with_context(|| format!("opening table {name}"))?;
        let schema = table.schema().await?;
        let mut batches = Vec::new();
        let mut stream = table
            .query()
            .execute()
            .await
            .with_context(|| format!("reading table {name}"))?;
        while let Some(batch) = stream.next().await {
            batches.push(batch.with_context(|| format!("reading table {name}"))?);
        }
        let path = out_dir.join(format!("{name}.{DUMP_EXTENSION}"));
        tokio::task::spawn_blocking(move || write_ipc(&path, &schema, &batches)).await??;
    }
    Ok(names)
}

fn write_ipc(path: &Path, schema: &arrow_schema::SchemaRef, batches: &[RecordBatch]) -> Result<()> {
    // The dump holds usage events and conversation summaries: owner-only.
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let file = options
        .open(path)
        .with_context(|| format!("creating {}", path.display()))?;
    let mut writer = arrow_ipc::writer::FileWriter::try_new(std::io::BufWriter::new(file), schema)?;
    for b in batches {
        // A scan can return batches whose schema differs in metadata only;
        // the file takes the table's schema.
        let b = RecordBatch::try_new(schema.clone(), b.columns().to_vec())?;
        writer.write(&b)?;
    }
    writer.finish()?;
    let mut inner = writer.into_inner()?;
    std::io::Write::flush(&mut inner)?;
    inner.into_inner().map_err(|e| e.into_error())?.sync_all()?;
    Ok(())
}

/// Create `dir` and its missing parents, owner-only on Unix.
fn create_private_dir(dir: &Path) -> Result<()> {
    let mut b = std::fs::DirBuilder::new();
    b.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        b.mode(0o700);
    }
    b.create(dir)
        .with_context(|| format!("creating {}", dir.display()))
}

fn read_ipc(path: &Path) -> Result<(arrow_schema::SchemaRef, Vec<RecordBatch>)> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let reader = arrow_ipc::reader::FileReader::try_new(std::io::BufReader::new(file), None)
        .with_context(|| format!("reading {}", path.display()))?;
    let schema = reader.schema();
    let batches = reader.collect::<std::result::Result<Vec<_>, _>>()?;
    Ok((schema, batches))
}

/// Create the tables dumped in `dump_dir` in `store_id`'s LanceDB directory.
/// A table that already exists there is refused: a restore goes into an
/// empty data directory. Returns the names created, sorted.
pub async fn load_tables(store_id: &str, dump_dir: &Path) -> Result<Vec<String>> {
    let mut files = Vec::new();
    let mut entries = match tokio::fs::read_dir(dump_dir).await {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e.into()),
    };
    while let Some(e) = entries.next_entry().await? {
        let path = e.path();
        if path.extension().and_then(|x| x.to_str()) != Some(DUMP_EXTENSION) {
            continue;
        }
        if let Some(name) = path.file_stem().and_then(|s| s.to_str()) {
            files.push((name.to_string(), path.clone()));
        }
    }
    files.sort();
    if files.is_empty() {
        return Ok(Vec::new());
    }
    let dir = lancedb_root(store_id)?;
    if let Some(parent) = dir.parent() {
        crate::paths::ensure_private_dir(parent)?;
    }
    tokio::fs::create_dir_all(&dir).await?;
    let conn = connect(&dir).await?;
    let existing = conn.table_names().execute().await?;
    let mut created = Vec::new();
    for (name, path) in files {
        if DERIVED_TABLES.contains(&name.as_str()) {
            continue;
        }
        if existing.contains(&name) {
            anyhow::bail!(
                "store {store_id} already has a {name} table at {}; restore into an empty data directory",
                dir.display()
            );
        }
        let (schema, batches) = tokio::task::spawn_blocking(move || read_ipc(&path)).await??;
        if batches.iter().all(|b| b.num_rows() == 0) {
            conn.create_empty_table(&name, schema)
                .execute()
                .await
                .with_context(|| format!("creating table {name}"))?;
        } else {
            let reader: Box<dyn arrow_array::RecordBatchReader + Send> = Box::new(
                RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
            );
            conn.create_table(&name, reader)
                .execute()
                .await
                .with_context(|| format!("creating table {name}"))?;
        }
        created.push(name);
    }
    Ok(created)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Int64Array, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use std::sync::Arc;

    #[tokio::test]
    async fn a_dump_round_trips_and_leaves_out_derived_tables() {
        let store_id = "00000000000000d1";
        let dir = lancedb_root(store_id).unwrap();
        std::fs::create_dir_all(&dir).unwrap();
        let conn = connect(&dir).await.unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("n", DataType::Int64, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec!["a", "b"])),
                Arc::new(Int64Array::from(vec![Some(1), None])),
            ],
        )
        .unwrap();
        for name in ["memory_events", "memories"] {
            let reader: Box<dyn arrow_array::RecordBatchReader + Send> = Box::new(
                RecordBatchIterator::new(vec![Ok(batch.clone())], schema.clone()),
            );
            conn.create_table(name, reader).execute().await.unwrap();
        }
        conn.create_empty_table("hook_events", schema.clone())
            .execute()
            .await
            .unwrap();

        let out = tempfile::TempDir::new().unwrap();
        let dumped = dump_tables(store_id, out.path()).await.unwrap();
        assert_eq!(dumped, vec!["hook_events", "memory_events"]);

        // Into another store's (empty) directory.
        let other = "00000000000000d2";
        let loaded = load_tables(other, out.path()).await.unwrap();
        assert_eq!(loaded, dumped);
        let conn2 = connect(&lancedb_root(other).unwrap()).await.unwrap();
        let t = conn2.open_table("memory_events").execute().await.unwrap();
        assert_eq!(t.count_rows(None).await.unwrap(), 2);
        assert_eq!(t.schema().await.unwrap(), schema);
        let t = conn2.open_table("hook_events").execute().await.unwrap();
        assert_eq!(t.count_rows(None).await.unwrap(), 0);

        // A second load is refused: the tables exist.
        assert!(load_tables(other, out.path()).await.is_err());
    }
}
