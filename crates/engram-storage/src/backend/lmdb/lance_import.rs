//! The import of an upgraded store's LanceDB tables into LMDB (plan phase 3,
//! PR 3.1).
//!
//! A store written by an older binary has its index, vectors, conversations
//! and telemetry in `lancedb/`. On a writable open this copies into the
//! store's `db/` environments (the vectors under the store's write lock and
//! before the rebuild of the rows from the `.md` files, which must find
//! them; the other tables after it, under `lance_import.lock`, taken without
//! waiting, so a hook never waits for another process's copy):
//!
//! - every memory's vectors from `chunks` (quantized to int8, each with its
//!   embed digest, so the rebuild keeps them and nothing is embedded again);
//! - every `conversations` row, at the width the LanceDB table was created
//!   with, and its recorded embedding model;
//! - every telemetry row (`memory_events` with the `memory_usage` rollup,
//!   `hook_events`, `stats_events`) and the newest `daemon_metrics` snapshot.
//!   A rollup row here that folded nothing yet takes the LanceDB row's
//!   folded counts: another project's maintenance drains a shared store's
//!   usage log into this environment without opening the store, so before
//!   its import.
//!
//! `memories` and `edges` are derived from the `.md` files and are not read.
//! When `memories` moved, an older process created, edited or deleted a
//! memory: after the import and its own rebuild, the open adds the rows of
//! the files that are new or changed, removing nothing
//! (`MemoryStore::index_older_process_writes`), then records the table
//! ([`record_rows`]), for each checkout on its own: two clones share the
//! index, and neither sees the other's files. `lancedb/` is never written.
//!
//! **It runs again when a table moves.** An older process that was running
//! during the upgrade (an MCP server of an open session, a hook) may still
//! write to `lancedb/` after the copy. The import records, per table, what
//! it read (the newest version in the table's version folder; for `chunks`
//! also the configured width) and when, in the index environment's meta (a
//! backup carries it with the vectors), after each table. A later
//! open reads again only the tables that moved. Every write fills only what
//! is missing, so a second run writes nothing twice and never replaces newer
//! data, and a re-import takes only what is new since that table's last
//! import: the vectors of memories whose row was created since (a memory
//! whose vectors were cleared on purpose, or re-embedded by an older process,
//! does not get the old ones back; `reindex` finds a stale digest), the
//! conversations indexed since (a row here takes a curated summary written
//! since), and
//! the events this environment lacks (events a prune here already folded are
//! stored again but not counted, until the next prune deletes them).
//!
//! **A conversation removed here does not come back** (`harvest ledger rm`),
//! whatever the reason of the read: its row stays in `lancedb/`, so every
//! read, a first one after a failure included, leaves out a session the
//! ledger says was removed after the row was indexed. Only a removal since
//! the store's first import counts: an older binary's `ledger rm` deleted
//! the LanceDB row itself, and its `harvest reset`, which writes the same
//! line, kept it. Declared: a reset by this binary counts as a removal.
//!
//! **A table that cannot be read is skipped**, warned, and recorded as
//! failed: the store still opens. The error may pass (too many open files,
//! an I/O error, a permission) and nothing writes `lancedb/` after the
//! upgrade, so an open at least [`RETRY_AFTER`] after the failed read tries
//! again, and `engramdb reindex` does at once
//! (`MemoryStore::retry_lance_import`). A failed **write** here (a full disk, a refused layout) records
//! nothing, so the next open tries that table again. Two `stats_events`
//! rows identical to the microsecond become one (they have no id; declared).
//! A table that holds what it cannot take (another vector width, the
//! conversations of another embedding model) is
//! recorded as left unread, with the reason `doctor` shows.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use super::conversations::LmdbConversationIndex;
use super::memories::LmdbIndex;
use super::telemetry::{LegacyCounts, LegacyTelemetry, LmdbTelemetry};
use crate::backend::lance;

/// What the import read of one table.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct TableStamp {
    /// The table's fingerprint ([`fingerprints`]) when it was read.
    pub(crate) fp: String,
    /// When it was last read with success (RFC 3339); empty when never:
    /// a failed read, and conversations left unread on purpose, keep the last
    /// good time, so the read after it still takes only what is new since;
    /// vectors left unread on purpose (another width) record none, so their
    /// next read is a first one.
    pub(crate) at: String,
    /// Whether it could not be read.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) failed: bool,
    /// When a failed read was tried (RFC 3339); `None` unless it failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) tried: Option<String>,
    /// Rows the first good read wrote here.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub(crate) rows: u64,
    /// Rows the later reads wrote (what an older process added after the
    /// first copy).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub(crate) again: u64,
    /// Why the table was left unread on purpose (a width or a model that
    /// does not match), for `doctor`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) skipped: Option<String>,
    /// The memory rows' table only: the checkouts ([`checkout_key`]) whose
    /// files the rows here follow at `fp`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) checkouts: Vec<String>,
    /// The memory rows' table only: the checkouts whose pass over the files
    /// began and did not end, and when (RFC 3339).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub(crate) trying: BTreeMap<String, String>,
    /// What a newer binary records here, kept through every rewrite.
    #[serde(flatten)]
    pub(crate) extra: serde_json::Map<String, serde_json::Value>,
}

/// How long after a failed read an open reads the table again.
const RETRY_AFTER: chrono::Duration = chrono::Duration::hours(1);

impl TableStamp {
    /// Whether the table is read again although it did not move: it failed
    /// at least [`RETRY_AFTER`] ago (or at a time that cannot be told, or in
    /// the future by a clock since corrected). `now` (an explicit
    /// `reindex`) also reads one that failed since, and one left unread on
    /// purpose, whose cause (a configured width, the conversation index's
    /// model) may be gone.
    fn retry_due(&self, now: bool) -> bool {
        if now && self.skipped.is_some() {
            return true;
        }
        if !self.failed {
            return false;
        }
        now || !tried_lately(self.tried.as_deref())
    }
}

/// Whether `at` (RFC 3339) is less than [`RETRY_AFTER`] ago. One that cannot
/// be told, or is in the future (a clock since corrected), is not.
fn tried_lately(at: Option<&str>) -> bool {
    at.and_then(|t| DateTime::parse_from_rfc3339(t).ok())
        .is_some_and(|t| {
            let since = Utc::now().signed_duration_since(t);
            since < RETRY_AFTER && since >= chrono::Duration::zero()
        })
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

/// What the imports read, per LanceDB table.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Stamp {
    pub(crate) tables: BTreeMap<String, TableStamp>,
    /// When the store's first import began (RFC 3339).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) started: Option<String>,
    /// What a newer binary records here, kept through every rewrite.
    #[serde(flatten)]
    pub(crate) extra: serde_json::Map<String, serde_json::Value>,
}

impl Stamp {
    /// When `table` was last read with success (a later failed read keeps
    /// it).
    fn read_at(&self, table: &str) -> Option<DateTime<Utc>> {
        self.tables
            .get(table)
            .and_then(|t| DateTime::parse_from_rfc3339(&t.at).ok())
            .map(|t| t.with_timezone(&Utc))
    }

    /// The tables that failed.
    pub(crate) fn failed(&self) -> Vec<String> {
        self.tables
            .iter()
            .filter(|(_, t)| t.failed)
            .map(|(n, _)| n.clone())
            .collect()
    }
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
    /// The tables whose write failed here (tried again by the next open).
    pub(crate) retry: Vec<String>,
    /// Whether this was the store's first import.
    pub(crate) first: bool,
}

impl ImportReport {
    /// Adds what a second run (the other tables) wrote.
    pub(crate) fn merge(&mut self, other: ImportReport) {
        self.vectors += other.vectors;
        self.conversations += other.conversations;
        self.telemetry.add(other.telemetry);
        self.failed = other.failed;
        self.retry.extend(other.retry);
    }
}

/// Each table of the LanceDB folder by name, with what its version folder
/// holds (every commit adds a manifest there: the count and the newest
/// version, [`versions_fingerprint`]), or
/// `None` when there is no LanceDB folder. `chunks` also carries the width
/// `dims` it is imported at, so a corrected width reads it again. The names,
/// not the folder's modification time: a backup's restore creates every
/// file again with a new time, and a restored store must not read its
/// `lancedb/` again as if it had moved (that would bring back conversations
/// deleted since). Blocking: a directory read per table.
pub(crate) fn fingerprints(lance_dir: &Path, dims: usize) -> Option<BTreeMap<String, String>> {
    let entries = std::fs::read_dir(lance_dir).ok()?;
    let mut out = BTreeMap::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(table) = name.to_str().and_then(|n| n.strip_suffix(".lance")) else {
            continue;
        };
        let mut fp = versions_fingerprint(&entry.path().join("_versions"));
        if table == "chunks" {
            fp.push_str(&format!("@{dims}"));
        }
        out.insert(table.to_owned(), fp);
    }
    Some(out)
}

/// `<count>:<newest>` of the manifests in a table's version folder, the
/// newest by version number (Lance's first naming is `<version>.manifest`;
/// its second, `u64::MAX - version` in 20 digits, so the newest sorts first;
/// names neither (a detached manifest) are left out), `unreadable` when it
/// cannot be listed. A commit always adds a newer version, so the newest
/// moves even when a cleanup removes as many old ones.
fn versions_fingerprint(versions: &Path) -> String {
    let Ok(entries) = std::fs::read_dir(versions) else {
        return "unreadable".to_owned();
    };
    let mut count = 0usize;
    let mut newest: Option<u64> = None;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(stem) = name.to_str().and_then(|n| n.strip_suffix(".manifest")) else {
            continue;
        };
        if stem.is_empty() || !stem.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(n) = stem.parse::<u64>() else {
            continue;
        };
        let version = if stem.len() == 20 { u64::MAX - n } else { n };
        count += 1;
        newest = Some(newest.map_or(version, |v| v.max(version)));
    }
    format!("{count}:{}", newest.unwrap_or(0))
}

/// The table of the memory rows, which follows the files ([`record_rows`])
/// and is never imported.
const ROWS_TABLE: &str = "memories";

/// How the stamp names the checkout at `dir`: its canonical path.
pub(crate) fn checkout_key(dir: &Path) -> String {
    std::fs::canonicalize(dir)
        .unwrap_or_else(|_| dir.to_path_buf())
        .to_string_lossy()
        .into_owned()
}

/// The fingerprint of the memory rows' table when the rows here are not
/// known to follow it for the files of `checkout`, unless a pass over them
/// was begun less than [`RETRY_AFTER`] ago and did not end.
pub(crate) async fn rows_due(
    lance_dir: &Path,
    index: &LmdbIndex,
    checkout: &str,
) -> Result<Option<String>> {
    let versions = lance_dir.join(format!("{ROWS_TABLE}.lance/_versions"));
    let fp = tokio::task::spawn_blocking(move || {
        let table = versions.parent()?;
        table.is_dir().then(|| versions_fingerprint(&versions))
    })
    .await
    .context("fingerprint task failed")?;
    let Some(fp) = fp else { return Ok(None) };
    let stamp = recorded(index).await?.unwrap_or_default();
    let done = stamp.tables.get(ROWS_TABLE).is_some_and(|t| {
        (t.fp == fp && t.checkouts.iter().any(|c| c == checkout))
            || tried_lately(t.trying.get(checkout).map(String::as_str))
    });
    Ok((!done).then_some(fp))
}

/// Whether the rows here are known to follow the files of another checkout
/// than `checkout`.
pub(crate) async fn followed_elsewhere(index: &LmdbIndex, checkout: &str) -> Result<bool> {
    let stamp = recorded(index).await?.unwrap_or_default();
    Ok(stamp
        .tables
        .get(ROWS_TABLE)
        .is_some_and(|t| t.checkouts.iter().any(|c| c != checkout)))
}

/// The tables of `due` that `keep` names.
pub(crate) fn only(
    due: BTreeMap<String, String>,
    keep: impl Fn(&str) -> bool,
) -> BTreeMap<String, String> {
    due.into_iter().filter(|(name, _)| keep(name)).collect()
}

/// The lock of the import of the tables other than the vectors
/// (`lance_import.lock` beside the store's `lancedb/`). The vectors are
/// copied under the store's write lock instead, before the rebuild of the
/// rows. `None` when it cannot be opened (the next open tries again) or
/// another process holds it: a hook, `serve`, the daemon and the dashboard
/// do not wait (the holder copies the tables; until it is done such a
/// process may not see an older conversation, and a conversation deleted
/// meanwhile may come back from the copy: declared), and the CLI's ordinary
/// commands ([`super::env::compaction_allowed`]) wait up to
/// [`IMPORT_LOCK_WAIT`], so a command never runs on a store whose first
/// copy is under way.
pub(crate) async fn lock(lance_dir: &Path) -> Option<std::fs::File> {
    let path = lance_dir.parent()?.join("lance_import.lock");
    let wait = super::env::compaction_allowed();
    tokio::task::spawn_blocking(move || {
        let file = crate::state_file::open_lock_file(&path).ok()?;
        let until = std::time::Instant::now() + IMPORT_LOCK_WAIT;
        loop {
            match file.try_lock() {
                Ok(()) => return Some(file),
                Err(_) if wait && std::time::Instant::now() < until => {
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
                Err(_) => return None,
            }
        }
    })
    .await
    .ok()
    .flatten()
}

/// How long a CLI command waits for another process's copy of the tables
/// other than the vectors.
const IMPORT_LOCK_WAIT: std::time::Duration = std::time::Duration::from_secs(120);

/// The stamp the index holds. One that does not parse is an error, never
/// "no stamp": that would read every table again as a first import and
/// bring back what was deleted here since.
pub(crate) async fn recorded(index: &LmdbIndex) -> Result<Option<Stamp>> {
    index
        .lance_import_stamp()
        .await?
        .map(|s| serde_json::from_str(&s).context("the recorded LanceDB import does not parse"))
        .transpose()
}

/// The tables to import, with their fingerprints, when any is due: the
/// store has a LanceDB folder, and a table was never read, moved since it
/// was read, or is due for another try ([`TableStamp::retry_due`], with
/// `retry_now`). Not the memory rows' ([`rows_due`]).
pub(crate) async fn due(
    lance_dir: &Path,
    index: &LmdbIndex,
    retry_now: bool,
) -> Result<Option<BTreeMap<String, String>>> {
    let dir = lance_dir.to_path_buf();
    let dims = index.dimensions();
    let Some(now) = tokio::task::spawn_blocking(move || fingerprints(&dir, dims))
        .await
        .context("fingerprint task failed")?
    else {
        return Ok(None);
    };
    let stamp = recorded(index).await?.unwrap_or_default();
    let moved: BTreeMap<String, String> = now
        .into_iter()
        .filter(|(table, _)| table != ROWS_TABLE)
        .filter(|(table, fp)| {
            stamp
                .tables
                .get(table)
                .is_none_or(|t| t.fp != *fp || t.retry_due(retry_now))
        })
        .collect();
    Ok((!moved.is_empty()).then_some(moved))
}

/// What `doctor` reports of the import: every table of the LanceDB folder
/// with what the import recorded of it, or `None` when the store has no
/// LanceDB table (a store this backend created). Reads only.
pub(crate) async fn status(
    lance_dir: &Path,
    index: &LmdbIndex,
) -> Result<Option<crate::index::StorageMigration>> {
    let dir = lance_dir.to_path_buf();
    let dims = index.dimensions();
    let Some(now) = tokio::task::spawn_blocking(move || fingerprints(&dir, dims))
        .await
        .context("fingerprint task failed")?
    else {
        return Ok(None);
    };
    if now.is_empty() {
        return Ok(None);
    }
    let stamp = recorded(index).await?.unwrap_or_default();
    let tables = now
        .into_iter()
        .map(|(name, fp)| {
            let seen = stamp.tables.get(&name);
            crate::index::MigratedTable {
                read_at: stamp.read_at(&name),
                failed: seen.is_some_and(|t| t.failed),
                changed: seen.map(|t| &t.fp) != Some(&fp),
                rows: seen.map_or(0, |t| t.rows),
                again: seen.map_or(0, |t| t.again),
                skipped: seen.and_then(|t| t.skipped.clone()),
                name,
            }
        })
        .collect();
    Ok(Some(crate::index::StorageMigration { tables }))
}

/// How far before a table's last read a re-import looks again (see `run`).
const REREAD_SLACK: chrono::Duration = chrono::Duration::minutes(10);

/// What the import of one group did.
enum Outcome<'a> {
    /// Read: the rows written, per table of the group.
    Read(Vec<(&'a str, usize)>),
    /// Left unread on purpose, and why.
    Skipped(String),
}

/// Where an import of one table failed.
enum Failure {
    /// Reading LanceDB: recorded, read again once the table moves or
    /// [`RETRY_AFTER`] has passed.
    Read(anyhow::Error),
    /// Writing here: nothing recorded, so the next open tries again.
    Write(anyhow::Error),
}

fn read<T>(r: Result<T>) -> std::result::Result<T, Failure> {
    r.map_err(Failure::Read)
}

fn write<T>(r: Result<T>) -> std::result::Result<T, Failure> {
    r.map_err(Failure::Write)
}

/// The telemetry tables, in the groups they are imported in: a usage event
/// and its rollup row are read together.
const TELEMETRY_GROUPS: &[&[&str]] = &[
    &["memory_events", "memory_usage"],
    &["hook_events"],
    &["stats_events"],
    &["daemon_metrics"],
];

/// Imports what is missing from the `due` tables of `lance_dir` into the
/// store's LMDB environments, recording each table after it is done. The
/// caller holds the store's write lock and found them [`due`] under it.
/// `store_id` is the store's id (the telemetry rollup rows carry it), and
/// `project_dir` its directory (the harvest ledger).
pub(crate) async fn run(
    lance_dir: &Path,
    index: &LmdbIndex,
    store_id: &str,
    project_dir: &Path,
    due: BTreeMap<String, String>,
    file_ids: Option<HashSet<String>>,
) -> Result<ImportReport> {
    let mut stamp = recorded(index).await?.unwrap_or_default();
    let mut report = ImportReport {
        first: stamp.tables.is_empty(),
        ..ImportReport::default()
    };
    // Recorded before anything is read: a removal after a first import that
    // failed must count.
    if stamp.started.is_none() {
        let now = Utc::now().to_rfc3339();
        stamp.started = Some(now.clone());
        update_stamp(index, move |s| {
            s.started.get_or_insert_with(|| now.clone());
        })
        .await?;
    }
    let started = stamp
        .started
        .as_deref()
        .and_then(|t| DateTime::parse_from_rfc3339(t).ok())
        .map(|t| t.with_timezone(&Utc));
    let db_dir = super::db_dir_beside(lance_dir);
    let path = lance_dir
        .to_str()
        .context("the LanceDB folder's path is not UTF-8")?;
    let conn = lancedb::connect(path)
        .execute()
        .await
        .context("opening the LanceDB folder")?;

    let mut groups: Vec<Vec<&str>> = Vec::new();
    for table in due.keys() {
        let table = table.as_str();
        if let Some(group) = TELEMETRY_GROUPS.iter().find(|g| g.contains(&table)) {
            if !groups.iter().any(|g| g.contains(&table)) {
                groups.push(group.to_vec());
            }
        } else {
            groups.push(vec![table]);
        }
    }
    for group in groups {
        let name = group[0];
        // A re-import looks back `REREAD_SLACK` before the last read: an
        // older process stamps a memory's or a session's time before its
        // vectors or row reach LanceDB, so one written across the last read
        // would otherwise be missed for good. What this index already holds
        // is never replaced, so a second look adds nothing twice.
        let since = stamp.read_at(name).map(|t| t - REREAD_SLACK);
        let outcome: std::result::Result<Outcome<'_>, Failure> = match name {
            "chunks" => import_vectors(&conn, index, since, file_ids.as_ref())
                .await
                .map(|n| match n {
                    Ok(n) => {
                        report.vectors += n;
                        Outcome::Read(vec![("chunks", n)])
                    }
                    Err(why) => Outcome::Skipped(why),
                }),
            "conversations" => {
                let dir = project_dir.to_path_buf();
                let mut removed =
                    tokio::task::spawn_blocking(move || crate::harvest_state::removals(&dir))
                        .await
                        .context("harvest ledger")?;
                removed.retain(|_, at| started.is_none_or(|t| *at >= t));
                import_conversations(lance_dir, &db_dir, since, &removed)
                    .await
                    .map(|n| match n {
                        Ok(n) => {
                            report.conversations += n;
                            Outcome::Read(vec![("conversations", n)])
                        }
                        Err(why) => Outcome::Skipped(why),
                    })
            }
            "memory_events" | "hook_events" | "stats_events" | "daemon_metrics" => {
                import_telemetry(&conn, lance_dir, &db_dir, store_id, name)
                    .await
                    .map(|c| {
                        report.telemetry.add(c);
                        Outcome::Read(vec![
                            ("memory_events", c.events),
                            ("memory_usage", c.rollup),
                            ("hook_events", c.hooks),
                            ("stats_events", c.stats),
                            ("daemon_metrics", c.metrics),
                        ])
                    })
            }
            // `edges` is rebuilt from the files (`memories` too, and
            // recorded by `record_rows`); a table this build does not
            // know holds nothing it reads.
            _ => Ok(Outcome::Read(Vec::new())),
        };
        let now = Utc::now().to_rfc3339();
        let mut entries: Vec<(String, TableStamp)> = Vec::new();
        match outcome {
            Ok(Outcome::Skipped(why)) => {
                for t in &group {
                    if let Some(fp) = due.get(*t) {
                        // Not read, and `doctor` says why. The next read of
                        // the vectors is a first one: another width emptied
                        // them here. The conversations an earlier read
                        // brought are still here, so theirs still takes
                        // only what is new since.
                        let prev = stamp.tables.get(*t).filter(|_| *t != "chunks");
                        entries.push((
                            (*t).to_owned(),
                            TableStamp {
                                fp: fp.clone(),
                                at: prev.map_or_else(String::new, |p| p.at.clone()),
                                failed: false,
                                tried: None,
                                rows: prev.map_or(0, |p| p.rows),
                                again: prev.map_or(0, |p| p.again),
                                skipped: Some(why.clone()),
                                checkouts: Vec::new(),
                                trying: BTreeMap::new(),
                                extra: stamp
                                    .tables
                                    .get(*t)
                                    .map(|p| p.extra.clone())
                                    .unwrap_or_default(),
                            },
                        ));
                    }
                }
            }
            Ok(Outcome::Read(written)) => {
                for t in &group {
                    if let Some(fp) = due.get(*t) {
                        let n = written
                            .iter()
                            .find(|(w, _)| w == t)
                            .map_or(0, |(_, n)| *n as u64);
                        // A table read with success before counts this
                        // read's rows as copied again.
                        let (rows, again) = match stamp.tables.get(*t) {
                            Some(prev) if stamp.read_at(t).is_some() => {
                                (prev.rows, prev.again.saturating_add(n))
                            }
                            _ => (n, 0),
                        };
                        entries.push((
                            (*t).to_owned(),
                            TableStamp {
                                fp: fp.clone(),
                                at: now.clone(),
                                failed: false,
                                tried: None,
                                rows,
                                again,
                                skipped: None,
                                checkouts: Vec::new(),
                                trying: BTreeMap::new(),
                                extra: stamp
                                    .tables
                                    .get(*t)
                                    .map(|p| p.extra.clone())
                                    .unwrap_or_default(),
                            },
                        ));
                    }
                }
            }
            Err(Failure::Read(e)) => {
                tracing::warn!(
                    "{}: LanceDB table {} could not be read for the import into LMDB: {e:#}. \
                     The store opens without it; `engramdb reindex` tries again at once, \
                     and an open an hour from now does too",
                    lance_dir.display(),
                    group.join(" + ")
                );
                for t in &group {
                    if let Some(fp) = due.get(*t) {
                        // The last good read's time is kept, so a later
                        // read still takes only what is new since.
                        let prev = stamp.tables.get(*t);
                        let at = prev.map_or_else(String::new, |p| p.at.clone());
                        let (rows, again) = prev.map_or((0, 0), |p| (p.rows, p.again));
                        entries.push((
                            (*t).to_owned(),
                            TableStamp {
                                fp: fp.clone(),
                                at,
                                failed: true,
                                tried: Some(now.clone()),
                                rows,
                                again,
                                skipped: None,
                                checkouts: Vec::new(),
                                trying: BTreeMap::new(),
                                extra: stamp
                                    .tables
                                    .get(*t)
                                    .map(|p| p.extra.clone())
                                    .unwrap_or_default(),
                            },
                        ));
                    }
                }
            }
            Err(Failure::Write(e)) => {
                tracing::warn!(
                    "{}: importing LanceDB table {} into LMDB failed: {e:#}. The next open \
                     tries again",
                    lance_dir.display(),
                    group.join(" + ")
                );
                report.retry.extend(group.iter().map(|t| (*t).to_owned()));
                continue;
            }
        }
        for (t, entry) in &entries {
            stamp.tables.insert(t.clone(), entry.clone());
        }
        // Merged into the recorded stamp in one transaction: the vectors
        // and the other tables are imported under different locks.
        update_stamp(index, move |recorded| {
            for (t, entry) in &entries {
                recorded.tables.insert(t.clone(), entry.clone());
            }
        })
        .await?;
    }
    report.failed = stamp.failed();
    Ok(report)
}

/// Records that a pass over the files of `checkout` begins ([`rows_due`]).
pub(crate) async fn record_rows_try(index: &LmdbIndex, checkout: &str) -> Result<()> {
    let checkout = checkout.to_owned();
    update_rows(index, move |rows| {
        rows.trying.retain(|_, at| tried_lately(Some(at.as_str())));
        rows.trying
            .insert(checkout.clone(), Utc::now().to_rfc3339());
    })
    .await
}

/// Records that the rows here follow the `memories` table at fingerprint
/// `fp` for the files of `checkout`: they were rebuilt or brought up to date
/// from those files after that fingerprint was read. The checkouts recorded
/// at another fingerprint are due anyway, so they are dropped.
pub(crate) async fn record_rows(index: &LmdbIndex, fp: String, checkout: &str) -> Result<()> {
    let checkout = checkout.to_owned();
    update_rows(index, move |rows| {
        if rows.fp != fp {
            rows.fp.clone_from(&fp);
            rows.checkouts.clear();
        }
        if !rows.checkouts.contains(&checkout) {
            rows.checkouts.push(checkout.clone());
        }
        rows.trying.remove(&checkout);
        rows.at = Utc::now().to_rfc3339();
    })
    .await
}

/// Changes the memory rows' entry of the recorded stamp.
async fn update_rows(
    index: &LmdbIndex,
    change: impl Fn(&mut TableStamp) + Send + 'static,
) -> Result<()> {
    update_stamp(index, move |recorded| {
        change(recorded.tables.entry(ROWS_TABLE.to_owned()).or_default());
    })
    .await
}

/// Changes the recorded stamp in one transaction; one that does not parse is
/// left as it is (an error).
async fn update_stamp(
    index: &LmdbIndex,
    change: impl Fn(&mut Stamp) + Send + 'static,
) -> Result<()> {
    index
        .update_lance_import_stamp(move |current| {
            let mut recorded: Stamp = match current {
                Some(s) => serde_json::from_str(s).ok()?,
                None => Stamp::default(),
            };
            change(&mut recorded);
            serde_json::to_string(&recorded).ok()
        })
        .await
}

async fn import_vectors(
    conn: &lancedb::Connection,
    index: &LmdbIndex,
    since: Option<DateTime<Utc>>,
    file_ids: Option<&HashSet<String>>,
) -> std::result::Result<std::result::Result<usize, String>, Failure> {
    let Some((width, mut chunks)) = read(lance::memories::LanceIndex::read_all_chunks(conn).await)?
    else {
        return Ok(Ok(0));
    };
    if chunks.is_empty() {
        return Ok(Ok(0));
    }
    if width != index.dimensions() {
        // Recorded as not read: the fingerprint carries the configured
        // width, so a corrected configuration reads the table again, as a
        // first read (every memory's vectors).
        tracing::warn!(
            "the LanceDB vectors are {width}-dimensional and this store is configured for {}; \
             they are not imported (`engramdb reindex --embeddings-only` embeds the memories \
             again)",
            index.dimensions()
        );
        return Ok(Err(format!(
            "its vectors are {width}-dimensional and the store is configured for {}",
            index.dimensions()
        )));
    }
    let require_row = match since {
        // A re-import: only memories created since the last one, which an
        // older process embedded after it. A memory that had vectors then
        // and has none now lost them on purpose (a re-embed under way). An
        // older process that creates a memory writes its LanceDB row and its
        // file, and this index has no row for it until the file is indexed
        // (after this import), so the LanceDB row's time decides too, for a
        // memory whose file is here (one deleted here does not come back;
        // `file_ids` is `None` when another clone may have the file), and its
        // vectors go in without a row: the row that indexes the file later
        // sets its flag from them. Declared: vectors an older process
        // made with another model of the same width are copied as they are
        // (their embed digest names that model, so `reindex` embeds them
        // again).
        Some(since) => {
            let mut new: HashSet<String> = write(index.list_for_filtering().await)?
                .into_iter()
                .filter(|row| row.created_at >= since)
                .map(|row| row.id)
                .collect();
            match lance::memories::LanceIndex::read_ids_created_since(conn, since).await {
                Ok(ids) => new.extend(
                    ids.into_iter()
                        .filter(|id| file_ids.is_none_or(|files| files.contains(id))),
                ),
                // The rows are rebuilt from the files, so a broken
                // `memories` table costs only these vectors.
                Err(e) => tracing::warn!(
                    "the LanceDB memories table could not be read ({e:#}); the vectors \
                     of memories an older engramdb created since the last copy are not \
                     copied (`engramdb reindex` embeds them)"
                ),
            }
            chunks.retain(|(id, _, _)| new.contains(id));
            false
        }
        // The first import: while the rows are still owed a rebuild, every
        // memory's vectors come, and the rebuild keeps those whose file it
        // indexes and prunes the rest.
        None => !index.rebuild_owed(),
    };
    write(index.fill_missing_vectors(chunks, require_row).await).map(Ok)
}

async fn import_conversations(
    lance_dir: &Path,
    db_dir: &Path,
    since: Option<DateTime<Utc>>,
    removed: &HashMap<String, DateTime<Utc>>,
) -> std::result::Result<std::result::Result<usize, String>, Failure> {
    let Some(table) =
        read(lance::conversations::ConversationIndex::open_for_import_at(lance_dir).await)?
    else {
        return Ok(Ok(0));
    };
    // An index here set up for another width (a `reindex --archive-only`
    // after a change of `[embeddings]`) cannot take these rows; that does
    // not change until the LanceDB table moves, so it is recorded as not
    // read rather than tried again by every open.
    let dir = db_dir.to_path_buf();
    let here = tokio::task::spawn_blocking(move || LmdbConversationIndex::stored_width_at(&dir))
        .await
        .map_err(|e| Failure::Write(e.into()))?;
    if let Some(here) = here.filter(|w| *w != table.dimensions()) {
        tracing::warn!(
            "the LanceDB conversations are {}-dimensional and this store's conversation index \
             is {here}-dimensional; they are not imported (`engramdb reindex --archive-only` \
             rebuilds the index from the transcript copies)",
            table.dimensions()
        );
        return Ok(Err(format!(
            "its vectors are {}-dimensional and the conversation index here is {here}-dimensional",
            table.dimensions()
        )));
    }
    let rows = read(table.all_rows().await)?;
    // A conversation removed here (`harvest ledger rm`) is still in LanceDB
    // and must not come back; one an older process indexed again since is a
    // new one. A re-import inserts only the sessions indexed since the last
    // one. A row whose summary an older process wrote since only gives that
    // summary to the row here, if there is one.
    let rows: Vec<(_, bool)> = rows
        .into_iter()
        .filter(|r| {
            removed
                .get(&r.session_id)
                .is_none_or(|at| r.indexed_at > *at)
        })
        .filter_map(|r| {
            let Some(since) = since else {
                return Some((r, true));
            };
            let insert = r.indexed_at >= since;
            let summary = r.summary_updated_at.is_some_and(|at| at >= since);
            (insert || summary).then_some((r, insert))
        })
        .collect();
    if rows.is_empty() || (here.is_none() && !rows.iter().any(|(_, insert)| *insert)) {
        // No environment is created for nothing: an index nobody wrote
        // would keep the store from `projects prune`.
        return Ok(Ok(0));
    }
    let model = read(table.stored_model().await)?;
    let target = write(LmdbConversationIndex::open_at(db_dir, table.dimensions()).await)?;
    let filled = write(target.fill_missing(&rows, model).await)?;
    let Some(why) = filled.refused else {
        return Ok(Ok(filled.rows));
    };
    // Recorded as not read, like another width: 0.12 offers to delete a
    // folder whose tables were all copied, and this one still holds
    // conversations that are nowhere else.
    tracing::warn!(
        "{}: {why}; they are not imported, except the curated summaries of {} conversation(s) \
         indexed here (`engramdb reindex --archive-only` rebuilds the index from the transcript \
         copies)",
        lance_dir.display(),
        filled.rows
    );
    Ok(Err(match filled.rows {
        0 => why,
        n => format!("{why} (the curated summaries of {n} conversation(s) here were copied)"),
    }))
}

/// Imports one telemetry group ([`TELEMETRY_GROUPS`], named by its first
/// table).
async fn import_telemetry(
    conn: &lancedb::Connection,
    lance_dir: &Path,
    db_dir: &Path,
    store_id: &str,
    group: &str,
) -> std::result::Result<LegacyCounts, Failure> {
    use lance::telemetry::{daemon_metrics, hook_events, memory_events, stats_events};
    let mut legacy = LegacyTelemetry::default();
    match group {
        "memory_events" => {
            let (events, rollup) = read(memory_events::read_all(conn).await)?;
            legacy.events = events;
            legacy.rollup = rollup;
        }
        "hook_events" => legacy.hooks = read(hook_events::read_all(conn).await)?,
        "stats_events" => legacy.stats = read(stats_events::read_all(conn).await)?,
        _ => legacy.metrics = read(daemon_metrics::load_latest_at(lance_dir).await)?,
    }
    if legacy.events.is_empty()
        && legacy.rollup.is_empty()
        && legacy.hooks.is_empty()
        && legacy.stats.is_empty()
        && legacy.metrics.is_none()
    {
        return Ok(LegacyCounts::default());
    }
    let target = write(LmdbTelemetry::open_at(db_dir).await)?;
    write(target.fill_missing(store_id, legacy).await)
}
