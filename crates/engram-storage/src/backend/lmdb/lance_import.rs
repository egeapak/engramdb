//! The import of an upgraded store's LanceDB tables into LMDB (plan phase 3,
//! PR 3.1).
//!
//! A store written by an older binary has its index, vectors, conversations
//! and telemetry in `lancedb/`. On a writable open, under the store's write
//! lock and before the rebuild of the rows from the `.md` files, this copies
//! into the store's `db/` environments:
//!
//! - every memory's vectors from `chunks` (quantized to int8, each with its
//!   embed digest, so the rebuild keeps them and nothing is embedded again);
//! - every `conversations` row, at the width the LanceDB table was created
//!   with, and its recorded embedding model;
//! - every telemetry row (`memory_events` with the `memory_usage` rollup,
//!   `hook_events`, `stats_events`) and the newest `daemon_metrics` snapshot.
//!
//! `memories` and `edges` are derived from the `.md` files and are not read.
//! `lancedb/` is never written.
//!
//! **It runs again when LanceDB moves.** An older process that was running
//! during the upgrade (an MCP server of an open session, a hook) may still
//! write to `lancedb/` after the copy. The import records what it read (the
//! modification time of each table's version folder) in the index
//! environment's meta, and a later open whose tables moved imports again.
//! Every write fills only what is missing, so a second run writes nothing
//! twice and never replaces newer data: a memory that has vectors keeps them
//! (a memory an older process embedded again after the copy keeps the copy's
//! vectors until `reindex` finds their digest stale), a session that has a
//! row keeps it, an event that is here is not written again. A re-import
//! brings vectors only to memories that have a row, so a deleted memory's
//! vectors do not come back.
//!
//! **A table that cannot be read is skipped**, warned, and recorded as
//! failed in the stamp: the store still opens, and that table is read again
//! only when it moves. A file system whose modification times are coarser
//! than a write can miss a write made in the same tick as the import
//! (declared).

use std::collections::BTreeMap;
use std::path::Path;
use std::time::UNIX_EPOCH;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use super::conversations::LmdbConversationIndex;
use super::memories::LmdbIndex;
use super::telemetry::{LegacyCounts, LegacyTelemetry, LmdbTelemetry};
use crate::backend::lance;

/// What an import read, recorded after it ran.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Stamp {
    /// When the import ran (RFC 3339).
    pub(crate) at: String,
    /// Each LanceDB table's fingerprint ([`fingerprints`]) when it was read.
    pub(crate) tables: BTreeMap<String, String>,
    /// The tables that could not be read.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) failed: Vec<String>,
}

/// What one import wrote.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ImportReport {
    /// Memories that got vectors.
    pub(crate) vectors: usize,
    /// Conversation rows written.
    pub(crate) conversations: usize,
    /// Telemetry rows written, by table.
    pub(crate) telemetry: LegacyCounts,
    /// The tables that could not be read.
    pub(crate) failed: Vec<String>,
    /// Whether this was the first import of the store.
    pub(crate) first: bool,
}

/// Each table of the LanceDB folder by name, with the modification time of
/// its version folder (every commit adds a file there), or `None` when there
/// is no LanceDB folder. Blocking: a directory read and a `stat` per table.
pub(crate) fn fingerprints(lance_dir: &Path) -> Option<BTreeMap<String, String>> {
    let entries = std::fs::read_dir(lance_dir).ok()?;
    let mut out = BTreeMap::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(table) = name.to_str().and_then(|n| n.strip_suffix(".lance")) else {
            continue;
        };
        let path = entry.path();
        let versions = path.join("_versions");
        let meta = std::fs::metadata(&versions).or_else(|_| std::fs::metadata(&path));
        let fp = match meta.and_then(|m| m.modified()) {
            Ok(t) => match t.duration_since(UNIX_EPOCH) {
                Ok(d) => format!("{}.{:09}", d.as_secs(), d.subsec_nanos()),
                Err(_) => "0".to_owned(),
            },
            Err(_) => "unreadable".to_owned(),
        };
        out.insert(table.to_owned(), fp);
    }
    Some(out)
}

/// The stamp the index holds, if it holds one that parses.
async fn recorded(index: &LmdbIndex) -> Result<Option<Stamp>> {
    Ok(index
        .lance_import_stamp()
        .await?
        .and_then(|s| serde_json::from_str(&s).ok()))
}

/// The LanceDB fingerprints when an import is due: the store has a LanceDB
/// folder, and it was never imported or one of its tables moved since.
pub(crate) async fn due(
    lance_dir: &Path,
    index: &LmdbIndex,
) -> Result<Option<BTreeMap<String, String>>> {
    let dir = lance_dir.to_path_buf();
    let Some(now) = tokio::task::spawn_blocking(move || fingerprints(&dir))
        .await
        .context("fingerprint task failed")?
    else {
        return Ok(None);
    };
    match recorded(index).await? {
        Some(stamp) if stamp.tables == now => Ok(None),
        _ => Ok(Some(now)),
    }
}

/// Imports what is missing from `lance_dir` into the store's LMDB
/// environments, then records the stamp. The caller holds the store's write
/// lock and checked [`due`] under it. `store_id` is the store's id (the
/// telemetry rollup rows carry it).
pub(crate) async fn run(
    lance_dir: &Path,
    index: &LmdbIndex,
    store_id: &str,
    tables: BTreeMap<String, String>,
) -> Result<ImportReport> {
    let previous = recorded(index).await?;
    let mut report = ImportReport {
        first: previous.is_none(),
        ..ImportReport::default()
    };
    // A table whose last read failed and that has not moved since is not
    // read again: the failure is recorded, and the store must still open.
    let skip: Vec<String> = previous
        .as_ref()
        .map(|p| {
            p.failed
                .iter()
                .filter(|t| p.tables.get(*t) == tables.get(*t))
                .cloned()
                .collect()
        })
        .unwrap_or_default();
    let wanted = |t: &str| tables.contains_key(t) && !skip.iter().any(|s| s == t);
    let db_dir = super::db_dir_beside(lance_dir);
    let path = lance_dir
        .to_str()
        .context("the LanceDB folder's path is not UTF-8")?;
    let conn = lancedb::connect(path)
        .execute()
        .await
        .context("opening the LanceDB folder")?;

    let mut failed: Vec<String> = skip.clone();
    let mut fail = |table: &str, e: anyhow::Error| {
        tracing::warn!(
            "importing {}'s LanceDB table {table} into LMDB failed: {e:#}. The store \
             opens without it; the table is read again when it changes",
            lance_dir.display()
        );
        failed.push(table.to_owned());
    };

    // Vectors first: the rebuild from the files that follows keeps them.
    if wanted("chunks") {
        match import_vectors(&conn, index).await {
            Ok(n) => report.vectors = n,
            Err(e) => fail("chunks", e),
        }
    }
    if wanted("conversations") {
        match import_conversations(lance_dir, &db_dir).await {
            Ok(n) => report.conversations = n,
            Err(e) => fail("conversations", e),
        }
    }
    let telemetry_tables = [
        "memory_events",
        "memory_usage",
        "hook_events",
        "stats_events",
        "daemon_metrics",
    ];
    if telemetry_tables.iter().any(|t| wanted(t)) {
        match import_telemetry(&conn, lance_dir, &db_dir, store_id, &wanted).await {
            Ok(counts) => report.telemetry = counts,
            Err(e) => {
                for t in telemetry_tables.iter().filter(|t| wanted(t)) {
                    fail(t, anyhow::anyhow!("{e:#}"));
                }
            }
        }
    }
    failed.sort();
    failed.dedup();
    report.failed = failed.clone();
    let stamp = Stamp {
        at: chrono::Utc::now().to_rfc3339(),
        tables,
        failed,
    };
    index
        .set_lance_import_stamp(serde_json::to_string(&stamp)?)
        .await?;
    Ok(report)
}

async fn import_vectors(conn: &lancedb::Connection, index: &LmdbIndex) -> Result<usize> {
    let Some((width, chunks)) = lance::memories::LanceIndex::read_all_chunks(conn).await? else {
        return Ok(0);
    };
    if chunks.is_empty() {
        return Ok(0);
    }
    if width != index.dimensions() {
        tracing::warn!(
            "the LanceDB vectors are {width}-dimensional and this store is configured for {}; \
             they are not imported (`engramdb reindex --embeddings-only` embeds the memories \
             again)",
            index.dimensions()
        );
        return Ok(0);
    }
    // While the rows are still owed a rebuild (the first import), every
    // memory's vectors come: the rebuild keeps those whose file it indexes
    // and prunes the rest.
    index
        .fill_missing_vectors(chunks, !index.rebuild_owed())
        .await
}

async fn import_conversations(lance_dir: &Path, db_dir: &Path) -> Result<usize> {
    let Some(table) = lance::conversations::ConversationIndex::open_existing_at(lance_dir).await?
    else {
        return Ok(0);
    };
    let rows = table.all_rows().await?;
    if rows.is_empty() {
        // No environment is created for an empty table: an index nobody
        // wrote would keep the store from `projects prune`.
        return Ok(0);
    }
    let model = table.stored_model().await?;
    let target = LmdbConversationIndex::open_at(db_dir, table.dimensions()).await?;
    target.fill_missing(&rows, model).await
}

async fn import_telemetry(
    conn: &lancedb::Connection,
    lance_dir: &Path,
    db_dir: &Path,
    store_id: &str,
    wanted: &(dyn Fn(&str) -> bool + Sync),
) -> Result<LegacyCounts> {
    use lance::telemetry::{daemon_metrics, hook_events, memory_events, stats_events};
    let mut legacy = LegacyTelemetry::default();
    if wanted("memory_events") || wanted("memory_usage") {
        let (events, rollup) = memory_events::read_all(conn).await?;
        legacy.events = events;
        legacy.rollup = rollup;
    }
    if wanted("hook_events") {
        legacy.hooks = hook_events::read_all(conn).await?;
    }
    if wanted("stats_events") {
        legacy.stats = stats_events::read_all(conn).await?;
    }
    if wanted("daemon_metrics") {
        legacy.metrics = daemon_metrics::load_latest_at(lance_dir).await?;
    }
    if legacy.events.is_empty()
        && legacy.rollup.is_empty()
        && legacy.hooks.is_empty()
        && legacy.stats.is_empty()
        && legacy.metrics.is_none()
    {
        return Ok(LegacyCounts::default());
    }
    let target = LmdbTelemetry::open_at(db_dir).await?;
    target.fill_missing(store_id, legacy).await
}
