//! The state of this machine's index of a store: `index_state.toml`, beside
//! the store's `lancedb/` in its data directory
//! ([`crate::paths::index_state_path`]).
//!
//! It records what the index on *this* machine was built with: the schema
//! version of the memories table, the normalizer that produced the stored
//! `keyword_stems`, the embedding model the stored vectors came from, and
//! the memory count and logical scopes (personal memories included).
//!
//! These used to be fields of `.engramdb/manifest.toml`, which is committed
//! with the shared memories while the index is per machine (ST-2). A pulled
//! manifest then described a teammate's index: it could skip this machine's
//! schema migration, made two developers on different embedding backends see
//! "model changed, reindex" after every pull, put the count of a developer's
//! personal memories into git (a merge conflict on every other write), and a
//! conflicted manifest was replaced by a default one that dropped the
//! fingerprint. The committed manifest now holds the project's identity
//! only ([`crate::manifest::Manifest`]).
//!
//! **Migration.** The first writable open of a store with no state file
//! seeds one ([`seed`]): from the old fields of the committed manifest when
//! this machine's memories table already existed (so an upgrade causes no
//! reindex), as a new store's state when the open created the table (a fresh
//! clone: the committed values describe another machine). From then on the
//! committed manifest's old fields are ignored, also when an older binary
//! writes them back, and the seeding open removes them from the committed
//! file once.
//!
//! **Reads create nothing.** [`read`] answers for read-only consumers (the
//! dashboard, `doctor`, the fan-in's fingerprint comparison): the state file
//! when there is one, else the old fields of the committed manifest (a store
//! this binary has not opened for writing yet), else nothing.
//!
//! Every open goes through [`crate::state_file`] (no symlink followed, no
//! FIFO read, a uniquely named temp renamed into place) and the directory is
//! owner-only ([`crate::paths::ensure_private_dir`]).

use crate::error::{Result, StorageError};
use crate::manifest::{self, EmbeddingFingerprint, Manifest, ManifestStats};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// What this machine's index of a store was built with.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndexState {
    /// Schema version of the memories table (see
    /// [`manifest::CURRENT_SCHEMA_VERSION`]). A missing key reads as the
    /// pre-migration baseline, so it migrates.
    #[serde(default = "manifest::default_schema_version")]
    pub schema_version: String,
    /// The normalizer that produced the stored `keyword_stems` (see
    /// `engram_types::NORMALIZER_STAMP`); `None` reads as stale.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalizer: Option<String>,
    /// The embedding model the stored vectors were produced with; `None` is
    /// an untracked store (the first embed or a reindex stamps it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding: Option<EmbeddingFingerprint>,
    /// Memory count (shared + personal) and logical scopes, kept by every
    /// write.
    #[serde(default)]
    pub stats: ManifestStats,
    /// Every checkout of the project that opened this store for writing, by
    /// canonical path, and whether the index holds rows derived from its
    /// files (`store::checkouts`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub checkouts: BTreeMap<String, bool>,
    /// A copy of the record 0.11 left in the index that it imported
    /// `lancedb/`, so that the rebuild of a damaged index can put it back
    /// ([`crate::MemoryStore::rebuild_damaged_index`]). The index's own
    /// record decides: this one follows it at every writable open.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lance_import: Option<String>,
    /// Keys this binary does not know (a newer binary's), kept verbatim so
    /// a load-modify-save here does not erase them.
    #[serde(flatten)]
    pub extra: toml::Table,
}

impl IndexState {
    /// The state of a table this open just created: born at the current
    /// schema and normalizer, with no vectors.
    pub fn born_current() -> Self {
        Self {
            schema_version: manifest::CURRENT_SCHEMA_VERSION.to_string(),
            normalizer: Some(engram_types::NORMALIZER_STAMP.to_string()),
            embedding: None,
            stats: ManifestStats::default(),
            checkouts: BTreeMap::new(),
            lance_import: None,
            extra: toml::Table::new(),
        }
    }

    /// The state of an existing table nothing describes (the state file was
    /// lost and the committed manifest has no old fields): treated as
    /// pre-migration, so the open rebuilds it (seconds, no re-embed), and
    /// untracked.
    pub fn unknown() -> Self {
        Self {
            schema_version: manifest::default_schema_version(),
            normalizer: None,
            embedding: None,
            stats: ManifestStats::default(),
            checkouts: BTreeMap::new(),
            lance_import: None,
            extra: toml::Table::new(),
        }
    }

    /// The state the old fields of a committed manifest describe, `None`
    /// when it has none (a manifest this binary wrote, or a new store's).
    pub fn from_legacy(m: &Manifest) -> Option<Self> {
        if !m.has_legacy_index_fields() {
            return None;
        }
        Some(Self {
            schema_version: m
                .legacy_schema_version
                .clone()
                .unwrap_or_else(manifest::default_schema_version),
            normalizer: m.legacy_normalizer.clone(),
            embedding: m.legacy_embedding.clone(),
            stats: m.legacy_stats.clone().unwrap_or_default(),
            checkouts: BTreeMap::new(),
            lance_import: None,
            extra: toml::Table::new(),
        })
    }
}

/// Read the state file at `path`: `Ok(None)` when there is none, an error
/// when it cannot be read or parsed. Creates nothing.
pub async fn load(path: &Path) -> Result<Option<IndexState>> {
    let path = path.to_path_buf();
    let text = tokio::task::spawn_blocking(move || crate::state_file::read_state_file(&path))
        .await
        .map_err(|e| StorageError::Validation(format!("reading the index state: {e}")))??;
    match text {
        Some(text) => Ok(Some(toml::from_str(&text)?)),
        None => Ok(None),
    }
}

/// Write the state file at `path` atomically, creating its directory
/// owner-only. Callers hold the store's write lock (it is a
/// load-modify-save racing every write's stats refresh).
pub async fn save(path: &Path, state: &IndexState) -> Result<()> {
    let content = serialize(state)?;
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || -> Result<()> {
        if let Some(parent) = path.parent() {
            crate::paths::ensure_private_dir(parent)?;
        }
        crate::state_file::write_state_file(&path, &content)
    })
    .await
    .map_err(|e| StorageError::Validation(format!("writing the index state: {e}")))?
}

/// Create the state file at `path` unless one exists. `Ok(true)` when this
/// call created it; `Ok(false)` when another process got there first.
async fn create(path: &Path, state: &IndexState) -> Result<bool> {
    let content = serialize(state)?;
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || -> Result<bool> {
        if let Some(parent) = path.parent() {
            crate::paths::ensure_private_dir(parent)?;
        }
        crate::state_file::create_state_file_exclusive(&path, &content)
    })
    .await
    .map_err(|e| StorageError::Validation(format!("writing the index state: {e}")))?
}

fn serialize(state: &IndexState) -> Result<String> {
    let body =
        toml::to_string_pretty(state).map_err(|e| StorageError::Validation(e.to_string()))?;
    Ok(format!(
        "# State of this machine's EngramDB index of one store. Written by engramdb;\n\
         # not shared, not committed. Deleting it makes the next open rebuild the index.\n\
         {body}"
    ))
}

/// The committed manifest of the store rooted at `project_dir`, if readable.
async fn committed_manifest(project_dir: &Path) -> Option<Manifest> {
    manifest::load_manifest(&crate::paths::project_dir(project_dir).join("manifest.toml"))
        .await
        .ok()
}

/// The state a reader should go by, without writing anything: the state
/// file at `path`, else the old fields of the committed manifest of the
/// store rooted at `project_dir` (a store no writable open of this binary
/// has seeded yet), else `None`.
pub async fn read(path: &Path, project_dir: &Path) -> Option<IndexState> {
    match load(path).await {
        Ok(Some(state)) => return Some(state),
        Ok(None) => {}
        Err(e) => tracing::debug!("{} unreadable: {e}", path.display()),
    }
    committed_manifest(project_dir)
        .await
        .as_ref()
        .and_then(IndexState::from_legacy)
}

/// The state a writer should modify, under the store's write lock: the
/// state file, else what [`seed`] would have seeded for an existing table.
/// Never fails: a writer refreshing stats after its write must not report
/// the write as failed (the file is rewritten by the caller's save).
pub async fn load_for_update(path: &Path, project_dir: &Path) -> IndexState {
    match load(path).await {
        Ok(Some(state)) => return state,
        Ok(None) => {}
        Err(e) => tracing::warn!(
            "{} is unreadable ({e}); rewriting it (the next open rebuilds the index)",
            path.display()
        ),
    }
    committed_manifest(project_dir)
        .await
        .as_ref()
        .and_then(IndexState::from_legacy)
        .unwrap_or_else(IndexState::unknown)
}

/// What [`seed`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Seeded {
    /// The state file was already there.
    Present,
    /// Seeded from the committed manifest's old fields.
    FromManifest,
    /// Seeded as a new table's state (an empty memories table).
    New,
    /// Seeded as unknown (an existing table nothing describes).
    Unknown,
}

/// On a writable open: make sure the store's state file exists, and return
/// the state with what was done.
///
/// `table_has_rows` answers whether this machine's memories table holds any
/// row; it is asked only when there is no state file. A missing file is
/// seeded from the committed manifest's old fields when the table has rows
/// (an upgrade: the values describe this machine's table as well as the
/// committed file ever could, so no reindex), as a new table's state when it
/// has none (a fresh clone or a restore: the committed values describe
/// another machine's index, and an empty table has no vectors to describe),
/// and as unknown when the manifest has none or cannot be read (the next
/// step rebuilds the table; the fingerprint stays unknown, and the first
/// embed does not stamp a store whose chunks table already holds vectors).
///
/// The row count, not "the table existed before this open", is what
/// decides, because it cannot race: an open that finds a table another
/// process created a moment ago finds it empty (that process seeds its
/// state before it writes a row), so both seed it as new. The file is
/// created exclusively, so concurrent opens seed it once. An unreadable
/// file is replaced under the store's write lock.
///
/// When it seeded, the committed manifest's old fields are then removed
/// (best effort, warned): this binary no longer reads them there.
pub async fn seed<F, Fut>(
    path: &Path,
    project_dir: &Path,
    store_id: &str,
    table_has_rows: F,
) -> Result<(IndexState, Seeded)>
where
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = bool>,
{
    let unreadable = match load(path).await {
        Ok(Some(state)) => return Ok((state, Seeded::Present)),
        Ok(None) => false,
        Err(e) => {
            tracing::warn!(
                "{} is unreadable ({e}); recreating it from the store",
                path.display()
            );
            true
        }
    };
    let committed = committed_manifest(project_dir).await;
    let legacy = committed.as_ref().and_then(IndexState::from_legacy);
    let has_rows = table_has_rows().await;
    let (state, how) = match (has_rows, committed.is_some(), legacy) {
        (true, _, Some(legacy)) => (legacy, Seeded::FromManifest),
        (false, true, _) => (IndexState::born_current(), Seeded::New),
        // No readable manifest (a directory `init` never finished, a
        // conflicted file) or nothing in it about an existing table: nothing
        // describes the store, so the open rebuilds it from the files, as it
        // did when the stamps were read from the manifest.
        _ => (IndexState::unknown(), Seeded::Unknown),
    };
    let state = if unreadable {
        let _lock = crate::write_lock::acquire_write_lock(store_id).await?;
        save(path, &state).await?;
        state
    } else if !create(path, &state).await? {
        // Another open seeded it first: go by that one.
        match load(path).await? {
            Some(theirs) => return Ok((theirs, Seeded::Present)),
            None => state,
        }
    } else {
        state
    };
    if let Some(m) = committed.filter(Manifest::has_legacy_index_fields) {
        let manifest_path = crate::paths::project_dir(project_dir).join("manifest.toml");
        if let Err(e) = manifest::save_manifest(&manifest_path, &m).await {
            tracing::warn!(
                "could not remove this machine's index state from {} ({e}); it is ignored",
                manifest_path.display()
            );
        }
    }
    Ok((state, how))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A newer binary's keys survive this binary's load → modify → save, so
    /// a stats refresh here never erases what a later version recorded.
    #[tokio::test]
    async fn unknown_keys_survive_a_load_modify_save() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(crate::paths::INDEX_STATE_FILE);
        let mut state = IndexState::born_current();
        state.stats.memory_count = 3;
        // What a newer binary writes: this binary's keys plus its own.
        let mut table: toml::Table = toml::from_str(&serialize(&state).unwrap()).unwrap();
        table.insert("future_stamp".into(), "v7".into());
        let section: toml::Table = toml::from_str("weight = 2\nnames = [\"a\", \"b\"]").unwrap();
        table.insert("future_section".into(), toml::Value::Table(section));
        let text = toml::to_string(&table).unwrap();
        crate::state_file::write_state_file(&path, &text).unwrap();

        let mut loaded = load(&path).await.unwrap().unwrap();
        assert_eq!(loaded.stats.memory_count, 3);
        assert_eq!(loaded.extra["future_stamp"].as_str(), Some("v7"));
        loaded.stats.memory_count = 4;
        save(&path, &loaded).await.unwrap();

        let again = load(&path).await.unwrap().unwrap();
        assert_eq!(again.stats.memory_count, 4);
        assert_eq!(again.extra["future_stamp"].as_str(), Some("v7"));
        let section = again.extra["future_section"].as_table().unwrap();
        assert_eq!(section["weight"].as_integer(), Some(2));
        assert_eq!(section["names"].as_array().unwrap().len(), 2);
        assert_eq!(again, loaded);
    }
}
