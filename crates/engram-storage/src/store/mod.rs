//! Main storage orchestrator - MemoryStore.
//!
//! This module provides the [`MemoryStore`] struct, which orchestrates all
//! file system operations for memories:
//! - Initialize new EngramDB stores with `init()`
//! - Open existing stores with `open()`
//! - Create, read, update, delete memories (CRUD operations)
//! - List all memories via unified index
//! - Rebuild index from files with `reindex()`
//! - Vector search and embedding storage in the index
//!
//! MemoryStore handles both shared (project-level) and personal (user-level)
//! memories in a single index table with a `visibility` column. It also
//! manages the global registry of projects and updates manifest statistics
//! automatically.
//!
//! ID matching supports prefix matching for convenience (e.g., "abcd" matches
//! "abcd1234-5678-..."), with ambiguity detection.

use super::backend::MemoryIndex;
use super::error::{Result, StorageError};
use super::registry::RegistryBackend;
use super::{manifest, memory_file, paths, project_id, registry, write_lock};
use crate::config::{load_config, load_config_or_default};
use crate::digest::FileDigest;
use crate::index::{
    IndexDigest, IndexEntry, IndexFilterable, IndexForFiltering, IndexSummary, VectorMatch,
};
use crate::staleness::StalenessFindings;
use chrono::{DateTime, Utc};
use engram_types::config::{IndexConfig, StalenessCheck};
use engram_types::{Memory, MemoryType, MemoryUpdate, Visibility};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use tokio::fs as async_fs;

mod absent;
pub mod apply;
mod checkouts;
mod chunks;
mod edges;
mod fingerprint;
mod git_replay;
pub mod git_rule;
mod list;
mod open;
mod reindex;
pub mod scan;
mod staleness;
pub mod sync;
mod write;
pub use absent::{DeleteTarget, SyncedMemory};
pub use checkouts::{data_dir_use, DataDirUse, Forgotten, HeldElsewhere};
pub use open::refuse_linked_store;
use reindex::Pass;
pub use write::SuccessorView;

/// How many memory-file reads may be in flight at once.
///
/// Read latency is what serializing these costs, so overlapping them is worth
/// it; the bound is what keeps a 5,000-memory reindex from opening 5,000 file
/// descriptors at once.
const PARALLEL_READ_WIDTH: usize = 16;

/// Batch size at or above which [`parse_batch`] goes through rayon.
///
/// Parsing is ~20µs per memory, and entering the rayon pool costs a few µs of
/// its own, so the crossover is low — but the retrieval path calls `get_batch`
/// with a handful of survivor IDs on every query, and paying pool latency
/// there to save nothing would be a regression on the most common shape. 32 is
/// comfortably past the crossover in both directions (`parse/*` in
/// `benches/parallel_simd.rs` still shows ~2.6x at 100).
const PARALLEL_PARSE_MIN: usize = 32;

/// Parse a batch of already-read memory files, in parallel above
/// [`PARALLEL_PARSE_MIN`].
///
/// Frontmatter deserialization plus the V2 section split is pure CPU and
/// perfectly per-file — the shape rayon is for. Measured at ~20ms per 1,000
/// memories serially and ~6ms across four cores (`benches/parallel_simd.rs`,
/// `parse/*`).
///
/// Unparseable files are dropped with a warning rather than failing the batch,
/// matching what every caller did inline before.
///
/// Order follows the input, so a caller that ordered `ids` still gets its
/// order back — rayon's `collect` into a `Vec` is order-preserving.
fn parse_batch(read: Vec<(String, PathBuf, String)>) -> Vec<(String, Memory)> {
    use rayon::prelude::*;

    fn parse_one(id: String, path: &Path, content: &str) -> Option<(String, Memory)> {
        match parse_located(content, path) {
            Ok(memory) => Some((id, memory)),
            Err(e) => {
                tracing::warn!(
                    "skipping {} ({}): failed to parse: {}",
                    id,
                    path.display(),
                    e
                );
                None
            }
        }
    }

    if read.len() < PARALLEL_PARSE_MIN {
        return read
            .into_iter()
            .filter_map(|(id, path, content)| parse_one(id, &path, &content))
            .collect();
    }
    read.into_par_iter()
        .filter_map(|(id, path, content)| parse_one(id, &path, &content))
        .collect()
}

/// Where a store's on-disk schema stands against this binary's
/// ([`MemoryStore::schema_state`]).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct SchemaState {
    /// The `schema_version` this machine's index records
    /// ([`crate::index_state`]); `None` when nothing records one.
    pub stored: Option<String>,
    /// This binary's [`manifest::CURRENT_SCHEMA_VERSION`].
    pub current: &'static str,
    /// The next ordinary open would migrate (schema behind, or stems written
    /// by another normalizer).
    pub needs_migration: bool,
}

impl SchemaState {
    /// Nothing records this machine's schema version (no index state, and
    /// no old fields in the committed manifest): unknown, and not reported
    /// as behind. A writable open seeds the state and decides then.
    pub fn unknown() -> Self {
        Self {
            stored: None,
            current: manifest::CURRENT_SCHEMA_VERSION,
            needs_migration: false,
        }
    }
}

/// Main storage interface for EngramDB operations.
///
/// Manages memory files, a unified index, its index state, and coordinates
/// between shared (project-level) and personal (user-level) storage locations.
///
/// # Concurrency
/// Mutating operations (`create`, `update`, `delete`, `reindex`,
/// `upsert_chunks`, `delete_chunks`) acquire an advisory file lock
/// (`flock(2)`) per project, serializing concurrent writes across processes.
/// Read operations (`get`, `list_*`, `count`, `get_batch`, `batch_exists`)
/// are lock-free — LMDB's MVCC handles concurrent readers.
///
/// File writes use atomic temp-then-rename to prevent partial reads.
#[derive(Clone)]
pub struct MemoryStore {
    /// Root directory of the project (contains .engramdb/)
    pub project_dir: PathBuf,
    /// Unique identifier for this project
    pub project_id: String,
    /// Unified index (metadata + optional vectors)
    index: MemoryIndex,
    /// The store's op log, when sync is on for it ([`sync`]). Only writable
    /// opens attach one.
    sync: Option<std::sync::Arc<sync::StoreSync>>,
    /// See [`Self::index_may_be_shared`]. One flag for every clone of the
    /// handle.
    index_shared: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

/// Keep `.engramdb/state/` out of version control.
///
/// `.engramdb/memories/` is meant to be committed — shared memories travel
/// with a `git clone`. `.engramdb/state/` is not: it holds per-machine session
/// bookkeeping (session→task mappings, the harvest ledger) whose contents are
/// session ids, task names, and local decisions. Committing those leaks local
/// working context into a shared repository and produces pointless diffs on
/// every checkout.
///
/// Written on `init` and best-effort: an existing file is never overwritten
/// (a user may have customized it), and a failure must not fail `init`.
async fn write_state_gitignore(engramdb_dir: &Path) {
    let path = engramdb_dir.join(".gitignore");
    let body = "# Per-machine session bookkeeping — not shared state.\n\
                # `memories/` is deliberately NOT ignored: it is meant to be committed.\n\
                state/\n";
    if let Err(e) = create_if_missing(&path, body).await {
        tracing::debug!("could not write .engramdb/.gitignore (non-fatal): {e}");
    }
}

/// Write `body` to a new file at `path`; anything already there stays.
///
/// `O_EXCL` instead of an `exists()` check: `exists()` is false for a link
/// whose target is missing, and a plain write then creates that target,
/// wherever a cloned repository pointed it.
async fn create_if_missing(path: &Path, body: &str) -> std::io::Result<()> {
    use tokio::io::AsyncWriteExt as _;
    // The common case on every open: one stat, no failed create.
    if async_fs::symlink_metadata(path).await.is_ok() {
        return Ok(());
    }
    let mut file = match async_fs::File::create_new(path).await {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => return Ok(()),
        Err(e) => return Err(e),
    };
    file.write_all(body.as_bytes()).await?;
    file.flush().await
}

/// Failpoint: make the chunk-presence probe of a batched update fail.
#[cfg(test)]
static FAIL_CHUNK_PROBE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// How many schema migrations actually rebuilt the index in this process
/// (the re-check under the lock passed), for `concurrent_opens_migrate_once`.
#[cfg(test)]
static MIGRATION_REBUILDS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(any(test, feature = "test-support"))]
impl MemoryStore {
    /// The store's index, for test fixtures that break it on purpose.
    pub(crate) fn index_for_test(&self) -> &MemoryIndex {
        &self.index
    }
}

impl MemoryStore {
    // ---- Helper methods ----

    fn get_memories_dir(&self, visibility: &Visibility) -> Result<PathBuf> {
        match visibility {
            Visibility::Shared => Ok(paths::memories_dir(&self.project_dir)),
            Visibility::Personal => paths::personal_memories_dir(&self.project_id),
        }
    }

    /// Delete just the .md file(s) from a directory (does not touch the index).
    ///
    /// All files matching the ID are removed: `find_memory_files` guarantees
    /// they share one full ID, so any extra file is a stale duplicate left by
    /// a crashed rename-update — deleting the memory sweeps it up too.
    /// Whether `id` has embedding chunks, for a row about to be written.
    async fn probe_has_chunks(&self, id: &str) -> Result<bool> {
        #[cfg(test)]
        if FAIL_CHUNK_PROBE.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(StorageError::index("has_chunks")(anyhow::anyhow!(
                "injected chunk-probe failure"
            )));
        }
        self.index
            .has_chunks(id)
            .await
            .map_err(StorageError::index("has_chunks"))
    }

    /// Remove every file of `id` from the shared AND the personal directory.
    ///
    /// Both, always: stopping at the first directory that had a copy left a
    /// cross-directory duplicate's other copy on disk, and the next reindex
    /// brought the deleted memory back. `NotFound` only when neither
    /// directory had one; a real I/O error propagates as-is.
    ///
    /// **Declared loss.** Two files with one id and different text (a file
    /// copied by hand) both go: a delete names the id, and text it left
    /// behind would be text the user asked to remove. An update or a reindex
    /// before it moves the other file aside instead.
    pub(super) async fn delete_files_in_both_dirs(&self, id: &str) -> Result<()> {
        self.delete_files_listed(id, None).await
    }

    /// [`Self::delete_files_in_both_dirs`], through `listings` when the
    /// caller writes a batch.
    pub(super) async fn delete_files_listed(
        &self,
        id: &str,
        mut listings: Option<&mut Listings>,
    ) -> Result<()> {
        let shared = self
            .delete_file_from_dir(
                id,
                &paths::memories_dir(&self.project_dir),
                listings.as_deref_mut(),
            )
            .await;
        let personal = self
            .delete_file_from_dir(
                id,
                &paths::personal_memories_dir(&self.project_id)?,
                listings,
            )
            .await;
        match (shared, personal) {
            (Err(StorageError::NotFound(_)), Err(e @ StorageError::NotFound(_))) => Err(e),
            (Err(StorageError::NotFound(_)), other) | (other, Err(StorageError::NotFound(_))) => {
                other
            }
            (Err(e), _) | (_, Err(e)) => Err(e),
            (Ok(()), Ok(())) => Ok(()),
        }
    }

    async fn delete_file_from_dir(
        &self,
        id: &str,
        dir: &Path,
        mut listings: Option<&mut Listings>,
    ) -> Result<()> {
        let found = match listings.as_deref_mut() {
            Some(l) => l.find(dir, id).await,
            None => find_memory_files(dir, id).await,
        };
        let mut matches = match found {
            Ok(found) => found,
            // Several ids start with `id` and none is `id` itself.
            Err(StorageError::AmbiguousId { .. }) => Vec::new(),
            Err(e) => return Err(e),
        };
        // Every caller passes a full id, and the lookup also matches a
        // prefix: deleting `abc` must not remove `abcd`'s file from a
        // directory that has no `abc`.
        matches.retain(|p| stem_id(p) == Some(id));

        if matches.is_empty() {
            return Err(StorageError::NotFound(id.to_string()));
        }
        for path in &matches {
            match async_fs::remove_file(path).await {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e.into()),
            }
            if let Some(l) = listings.as_deref_mut() {
                l.removed(path);
            }
        }
        Ok(())
    }

    /// Resolve a prefix ID to a full ID through the index.
    async fn resolve_full_id(&self, id: &str) -> Result<String> {
        self.resolve_id(id).await
    }

    /// The full id a unique prefix (or a full id) names, from the index.
    /// `NotFound` when nothing matches, `AmbiguousId` when the prefix is
    /// ambiguous, `Validation` when `id` is blank.
    pub async fn resolve_id(&self, id: &str) -> Result<String> {
        StorageError::refuse_blank_id("memory", id)?;
        let matches = self
            .index
            .find_ids_by_prefix(id)
            .await
            .map_err(StorageError::index("prefix search"))?;

        match matches.len() {
            0 => Err(StorageError::NotFound(id.to_string())),
            1 => Ok(matches.into_iter().next().unwrap()),
            // Exact full-ID match beats prefix ambiguity (legacy non-UUID
            // ids can be prefixes of each other) — mirrors
            // `find_memory_files` and `paths::find_memory_in_dir`.
            _ if matches.iter().any(|m| m == id) => Ok(id.to_string()),
            _ => Err(StorageError::AmbiguousId {
                prefix: id.to_string(),
                matches: matches.len(),
            }),
        }
    }

    /// Reindex all .md files in a directory with a given visibility,
    /// appending the IDs of successfully indexed memories to `indexed_ids`.
    ///
    /// A file that cannot be read (an I/O error, a byte that is not UTF-8)
    /// or parsed is reported in [`ScannedDir::unparseable`] and warned, so
    /// that a single corrupted file does not abort the entire reindex, and
    /// its memory is neither dropped from the index nor read as deleted.
    ///
    /// When two files share one memory ID, one is the memory
    /// ([`wins_id`]) and the other is moved aside ([`set_duplicate_aside`]),
    /// never deleted unless it is the same bytes: an update that crashed
    /// between writing the renamed file and removing the old one leaves two
    /// versions of one memory, but a memory file copied by hand with its
    /// `id` line leaves two different memories, and nothing in the files
    /// tells the two apart.
    ///
    /// `recorded` maps memory id → the content digest its current row was built
    /// from. Non-empty only in incremental mode; a file whose hash matches its
    /// entry has its row left untouched. Returns how many rows were skipped.
    async fn scan_dir(&self, dir: &Path) -> Result<ScannedDir> {
        use rayon::prelude::*;

        use crate::digest::FileDigest;

        let mut by_id: HashMap<String, (PathBuf, std::time::SystemTime, Memory, FileDigest)> =
            HashMap::new();

        // Phase 1 — enumerate. Cheap, and it has to be sequential anyway.
        let mut md_paths: Vec<PathBuf> = Vec::new();
        let mut entries = match async_fs::read_dir(dir).await {
            Ok(entries) => entries,
            // Only a directory that is not there holds no files. Any other
            // error fails the pass: its files are unknown, not gone.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(ScannedDir::default()),
            Err(e) => return Err(e.into()),
        };
        while let Some(entry) = entries.next_entry().await? {
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) == Some("md")
                && !entry.file_type().await.is_ok_and(|t| t.is_dir())
            {
                md_paths.push(path);
            }
        }

        // A repository's files can check out far larger than they are in git:
        // the passes below hold them all, so their total is bounded.
        let (md_paths, over_budget) =
            within_scan_budget(md_paths, crate::bounded_read::MAX_SCAN_BYTES).await?;

        // Phase 2 — read + stat, overlapped. Bounded at the same width as
        // `get_batch` so a large store cannot exhaust the fd table.
        use futures_util::{stream, StreamExt};
        type ReadFile = std::result::Result<
            (PathBuf, std::time::SystemTime, String),
            (UnparseableMemoryFile, bool),
        >;
        let read: Vec<ReadFile> = stream::iter(md_paths)
            .map(|path| async move {
                let (error, bytes) = match crate::bounded_read::read_memory_file_bytes(&path).await
                {
                    Ok(bytes) => match String::from_utf8(bytes) {
                        Ok(content) => {
                            let mtime = file_mtime(&path).await;
                            return Ok((path, mtime, content));
                        }
                        Err(e) => (e.to_string(), Some(e.into_bytes())),
                    },
                    Err(e) => (e.to_string(), None),
                };
                // The id is ASCII, whatever the rest of the file holds.
                let text = String::from_utf8_lossy(bytes.as_deref().unwrap_or_default());
                let file = UnparseableMemoryFile {
                    id: memory_file::recover_id(&text, &path),
                    path,
                    error: format!("cannot be read: {error}"),
                    preserved: false,
                };
                Err((file, bytes.is_none()))
            })
            .buffered(PARALLEL_READ_WIDTH)
            .collect()
            .await;

        // Phase 3 — parse, in parallel. Frontmatter deserialization plus the
        // V2 section split is pure CPU and pure per-file: measured at ~20ms
        // per 1,000 memories serially, ~6ms across four cores
        // (`benches/parallel_simd.rs`, `parse/*`). This is the single largest
        // component of `reindex`.
        //
        // `reindex` already runs under the per-project write lock and is not
        // latency-critical, so occupying the rayon pool here is free; the
        // calling tokio worker is blocked for a *shorter* time than before,
        // since the work used to run inline on it.
        // The content digest is computed HERE, not in phase 2 and not in phase
        // 5. Phase 2's `content` strings are consumed by this very iterator, so
        // by phase 5 they are gone — carrying them that far would hold every
        // memory file's full text in memory across three phases, and re-reading
        // the file afterwards would both cost a second I/O pass and race the
        // writer we are not excluding (a foreign editor, not another EngramDB
        // process). Hashing inside this closure rides the rayon pool that is
        // already parallelising the parse, over bytes that are already hot.
        // A file that does not parse is NOT dropped silently: its id is
        // recovered (frontmatter line, else filename stem) so the caller can
        // keep its existing row and vectors, and it is reported. Dropping it
        // made a merge conflict in a hidden block delete the memory from the
        // index — and its vectors with it — on the next reindex.
        let results: Vec<std::result::Result<_, (UnparseableMemoryFile, bool)>> = read
            .into_par_iter()
            .map(|file| {
                let (path, mtime, content) = file?;
                match memory_file::parse_memory_file_at(&content, mtime.into()) {
                    Ok(memory) => {
                        let digest = FileDigest::of(content.as_bytes());
                        let memory = visibility_of_its_dir(memory, &path);
                        Ok((path, mtime, memory, digest))
                    }
                    Err(e) => {
                        let file = UnparseableMemoryFile {
                            id: memory_file::recover_id(&content, &path),
                            path,
                            error: e.to_string(),
                            preserved: false,
                        };
                        Err((file, false))
                    }
                }
            })
            .collect();
        let mut parsed: Vec<(PathBuf, std::time::SystemTime, Memory, FileDigest)> = Vec::new();
        let mut unparseable = Vec::new();
        let mut unidentified = false;
        // A file left out for its size is as unknown as one that cannot be
        // read: it takes the same way, so its memory is never read as deleted.
        let results = results
            .into_iter()
            .chain(over_budget.into_iter().map(|u| Err((u, true))));
        for r in results {
            match r {
                Ok(p) => parsed.push(p),
                Err((mut u, unread)) => {
                    // An id that is not a UUID (an older store's) can only be
                    // recognised as one the index holds.
                    if u.id.is_none() {
                        if let Some(id) = stem_id(&u.path) {
                            let known = self
                                .index
                                .find_ids_by_prefix(id)
                                .await
                                .map_err(StorageError::index("prefix search"))?;
                            u.id = known.into_iter().find(|k| k == id);
                        }
                    }
                    unidentified |= unread && u.id.is_none();
                    tracing::warn!(
                        "{} is not a readable memory ({}); its index row and vectors are kept as \
                         they were — fix the file (an unresolved merge conflict?) and reindex",
                        u.path.display(),
                        u.error
                    );
                    unparseable.push(u);
                }
            }
        }

        // Phase 4 — resolve duplicate IDs. Sequential by nature (it is a
        // fold over a shared map) and cheap: no parsing.
        // The digest travels with its own file through this fold: when two
        // files claim one id, the row must record the identity of the file that
        // WON (the one that stays the memory), not of the one moved aside.
        let mut losers: Vec<(String, PathBuf, FileDigest)> = Vec::new();
        for (path, mtime, memory, digest) in parsed {
            match by_id.entry(memory.id.clone()) {
                std::collections::hash_map::Entry::Vacant(slot) => {
                    slot.insert((path, mtime, memory, digest));
                }
                std::collections::hash_map::Entry::Occupied(mut slot) => {
                    let id = slot.key().clone();
                    let (ref slot_path, slot_mtime, _, _) = *slot.get();
                    let lost = if wins_id(&id, (mtime, &path), (slot_mtime, slot_path)) {
                        slot.insert((path, mtime, memory, digest))
                    } else {
                        (path, mtime, memory, digest)
                    };
                    losers.push((id, lost.0, lost.3));
                }
            }
        }
        let mut duplicates: Vec<DuplicateIdFile> = Vec::new();
        for (id, path, digest) in losers {
            // Another version of the file that won, byte for byte: nothing
            // is lost with it.
            let same = by_id
                .get(&id)
                .is_some_and(|(_, _, _, won)| won.sha256 == digest.sha256);
            if same {
                match async_fs::remove_file(&path).await {
                    Ok(()) => tracing::warn!(
                        "removed {}: a copy of the file of memory {id} with the same content",
                        path.display()
                    ),
                    Err(e) => tracing::warn!("could not remove {}: {e}", path.display()),
                }
                continue;
            }
            match set_duplicate_aside(&path).await {
                Ok(aside) => {
                    tracing::warn!(
                        "{} has the same id as another memory file ({id}); moved it to {} — if \
                         it is a different memory, add it again with `engramdb add`",
                        path.display(),
                        aside.display()
                    );
                    duplicates.push(DuplicateIdFile { id, path, aside });
                }
                Err(e) => tracing::warn!(
                    "{} has the same id as another memory file ({id}) and could not be moved \
                     aside ({e}); it is not indexed",
                    path.display()
                ),
            }
        }
        duplicates.sort_by(|a, b| a.path.cmp(&b.path));

        // Heal a file whose name hides its id. Every lookup by id goes
        // through the filename (`extract_id_from_stem`), so a file whose stem
        // does not yield the id inside it is indexed and then unreachable:
        // `get`, `update` and `delete` all answer NotFound. That is what a
        // titled non-UUID id was renamed to before `memory_filename` stopped
        // adding a slug to one, and what a hand-named file is. Renamed here,
        // under the write lock; the bytes (and so the digest) do not change.
        let mut renamed: Vec<(String, PathBuf)> = Vec::new();
        for (id, (path, _mtime, memory, _digest)) in by_id.iter_mut() {
            if stem_id(path) == Some(id.as_str()) {
                continue;
            }
            let target = dir.join(memory_file::memory_filename(memory));
            if target == *path {
                // An id no filename can carry (see `memory_filename`).
                continue;
            }
            if target.exists() {
                tracing::warn!(
                    "{} holds memory {id} but its name does not carry that id, and {} \
                     already exists; leaving it (the memory is not reachable by id)",
                    path.display(),
                    target.display()
                );
                continue;
            }
            match async_fs::rename(&*path, &target).await {
                Ok(()) => {
                    tracing::warn!(
                        "renamed {} to {}: the old name did not carry the id of the memory \
                         in it, so the memory could not be found by id",
                        path.display(),
                        target.display()
                    );
                    *path = target.clone();
                    renamed.push((id.clone(), target));
                }
                Err(e) => tracing::warn!(
                    "could not rename {} to {} ({e}); memory {id} stays unreachable by id",
                    path.display(),
                    target.display()
                ),
            }
        }

        let mut paths = HashMap::with_capacity(by_id.len());
        let owned: Vec<(String, Memory, FileDigest)> = by_id
            .into_iter()
            .map(|(id, (path, _mtime, memory, digest))| {
                paths.insert(id.clone(), path);
                (id, memory, digest)
            })
            .collect();
        Ok(ScannedDir {
            owned,
            paths,
            unparseable,
            unidentified,
            renamed,
            duplicates,
        })
    }

    /// Phase 5 of a reindex: derive the rows and edges of the files
    /// [`Self::scan_dir`] read. Returns how many rows an incremental pass
    /// skips.
    fn derive_rows(
        owned: &[(String, Memory, crate::digest::FileDigest)],
        visibility: Visibility,
        chunk_ids: &std::collections::HashSet<String>,
        indexed_ids: &mut Vec<String>,
        recorded: &HashMap<String, RowIdentity>,
        rows: &mut Vec<IndexEntry>,
        edges: &mut Vec<crate::index::edges::EdgeRow>,
    ) -> usize {
        use rayon::prelude::*;

        // Phase 5 — build the index rows, in parallel. `IndexEntry::for_file`
        // derives the memory's keyword stems (tokenize → stoplist → Snowball
        // stem → dedup for three fields), the second-largest CPU cost here at
        // ~16ms per 1,000 memories serially, ~5.7ms across four cores
        // (`benches/parallel_simd.rs`, `stems/*`).

        // Incremental mode drops the rows whose file still hashes to what the
        // row was built from. This happens AFTER phase 4, never before: phase 4
        // deletes the loser of a duplicate-id pair, so skipping enumeration or
        // deduplication would leave stale files on disk forever. What is skipped
        // is only the derivation and the write.
        //
        // `indexed_ids` gets every id either way, skipped ones included. It
        // drives the orphan-chunk prune, so omitting a skipped memory would make
        // its vectors look orphaned and delete them — turning a no-op reindex
        // into silent vector loss.
        // A row is skippable only when EVERY column a rebuild would write is
        // already what the rebuild would write. Comparing the hash alone was
        // not enough, because two of those columns are not determined by it:
        //
        // - `content_len` is the RAW on-disk length while `content_sha256` is
        //   computed over CRLF-normalized bytes, deliberately (see
        //   `digest.rs`). A `core.autocrlf` checkout therefore leaves a
        //   matching hash and a stale length — and the default `size`
        //   staleness tier compares exactly that length, so the store warned on
        //   every read and the incremental reindex the warning names could
        //   never clear it.
        // - `has_embedding` mirrors the chunks table, not the file. Vectors
        //   added or dropped since the last rebuild leave an unchanged file and
        //   a stale flag, and the retrieval scorer reads that flag to decide
        //   whether a memory has semantic evidence at all.
        //
        // `visibility` needs no check: it is serialized into the file's hidden
        // metadata block, so changing it rewrites the bytes and moves the hash.
        let mut skipped = 0;
        let to_write: Vec<&(String, Memory, crate::digest::FileDigest)> = owned
            .iter()
            .filter(|(id, _, digest)| {
                let current = recorded.get(id).is_some_and(|row| {
                    row.sha256 == digest.sha256
                        && row.len == digest.len
                        && row.has_embedding == chunk_ids.contains(id.as_str())
                });
                if current {
                    skipped += 1;
                }
                !current
            })
            .collect();

        rows.par_extend(to_write.par_iter().map(|(id, memory, digest)| {
            let mut index_entry = IndexEntry::for_file(memory, digest);
            index_entry.visibility = visibility;
            // R3: stamp the embedding flag from the chunk-table snapshot so a
            // reindex (including the on-open schema migration) leaves
            // `has_embedding` authoritative.
            index_entry.has_embedding = chunk_ids.contains(id.as_str());
            index_entry
        }));
        indexed_ids.extend(owned.iter().map(|(id, _, _)| id.clone()));
        // Every memory's edges, skipped rows included: the edges table is
        // rebuilt whole from this, and deriving it is a walk
        // over already-parsed memories — no I/O, so the incremental skip has
        // nothing to save here.
        edges.extend(
            owned
                .iter()
                .flat_map(|(_, memory, _)| crate::index::edges::edges_of(memory)),
        );
        skipped
    }

    /// Path of this store's [`crate::index_state`] file, beside its
    /// `lancedb/` in the data dir.
    pub fn index_state_path(&self) -> Result<PathBuf> {
        paths::index_state_path(&self.project_id)
    }

    /// The state of this machine's index of the store (schema and
    /// normalizer stamps, embedding fingerprint, stats), read without
    /// writing anything: the index state file, else what an older binary
    /// left in the committed manifest. `None` when neither says anything.
    pub async fn index_state(&self) -> Option<crate::index_state::IndexState> {
        let path = self.index_state_path().ok()?;
        crate::index_state::read(&path, &self.project_dir).await
    }

    /// What this store's `lancedb/` folder is to this binary
    /// ([`crate::legacy_lance`]): absent, copied by 0.11, or holding data
    /// this binary no longer reads. Reads only; an index that cannot be
    /// read counts as no import record, so the folder is never called
    /// copied on a guess. Walks the folder to measure it; see
    /// [`Self::legacy_lance_unsized`].
    pub async fn legacy_lance(&self) -> crate::legacy_lance::LegacyLance {
        self.classify_legacy_lance(true).await
    }

    /// [`Self::legacy_lance`] without measuring the folder (`bytes` is 0): a
    /// directory read per table, no walk.
    pub async fn legacy_lance_unsized(&self) -> crate::legacy_lance::LegacyLance {
        self.classify_legacy_lance(false).await
    }

    async fn classify_legacy_lance(&self, measure: bool) -> crate::legacy_lance::LegacyLance {
        let Some((lance_dir, stamp)) = self.legacy_lance_inputs().await else {
            return crate::legacy_lance::LegacyLance::Absent;
        };
        tokio::task::spawn_blocking(move || {
            if measure {
                crate::legacy_lance::classify(&lance_dir, stamp.as_deref())
            } else {
                crate::legacy_lance::classify_unsized(&lance_dir, stamp.as_deref())
            }
        })
        .await
        .unwrap_or(crate::legacy_lance::LegacyLance::Absent)
    }

    /// The store's `lancedb/` path, when it exists, and 0.11's import
    /// record (`None` when there is none or the index does not read).
    async fn legacy_lance_inputs(&self) -> Option<(PathBuf, Option<String>)> {
        let lance_dir = paths::store_data_dir(&self.project_id)
            .ok()?
            .join("lancedb");
        if !tokio::fs::try_exists(&lance_dir).await.unwrap_or(false) {
            return None;
        }
        let stamp = self.index.lance_import_stamp().await.ok().flatten();
        Some((lance_dir, stamp))
    }

    /// Deletes this store's `lancedb/` folder when it lost nothing
    /// ([`crate::legacy_lance::delete_imported`]: classified, moved aside and
    /// classified again against the import record). Returns the bytes
    /// deleted; refuses a folder holding data 0.11 did not copy.
    pub async fn delete_legacy_lance(&self) -> std::io::Result<u64> {
        let Some((lance_dir, stamp)) = self.legacy_lance_inputs().await else {
            return Ok(0);
        };
        tokio::task::spawn_blocking(move || {
            let state = crate::legacy_lance::classify(&lance_dir, stamp.as_deref());
            if !state.can_delete() {
                return Err(std::io::Error::other(format!(
                    "{} holds data engramdb 0.11 did not copy, or is not a directory; it is kept",
                    lance_dir.display()
                )));
            }
            crate::legacy_lance::delete_imported(&state, stamp.as_deref())
        })
        .await
        .map_err(std::io::Error::other)?
    }

    /// Whether the maintenance pass already tried, once, to embed again the
    /// memories whose vectors only the `lancedb/` folder held (an index
    /// that does not read counts as tried, so nothing runs on a guess).
    pub async fn legacy_reembed_tried(&self) -> bool {
        self.index.legacy_reembed_tried().await.unwrap_or(true)
    }

    /// Records that the one automatic re-embed ran.
    pub async fn mark_legacy_reembed_tried(&self) -> Result<()> {
        self.index
            .mark_legacy_reembed_tried()
            .await
            .map_err(StorageError::index("mark legacy re-embed"))
    }

    /// Whether the first writable open's warning about what a store that
    /// skipped 0.11 lost was given (an index that does not read counts as
    /// given, so nothing warns on a guess).
    pub async fn legacy_warned(&self) -> bool {
        self.index.legacy_warned().await.unwrap_or(true)
    }

    /// Records that the warning was given.
    pub async fn mark_legacy_warned(&self) -> Result<()> {
        self.index
            .mark_legacy_warned()
            .await
            .map_err(StorageError::index("mark legacy warning"))
    }

    /// What embeds this store's memory vectors again, for a message: the
    /// command for a project or the global store; for a group (no command
    /// reindexes one) an MCP session of a project that subscribes to it.
    pub fn reembed_hint(&self) -> &'static str {
        if self.is_global() {
            "`engramdb reindex --global --embeddings-only`, or an MCP session when it starts"
        } else if self.is_group() {
            "an MCP session in a project that subscribes to this group, when it starts"
        } else {
            "`engramdb reindex --embeddings-only` in the project, or an MCP session when it \
             starts"
        }
    }

    /// [`crate::legacy_lance::lost_data_message`] for this store and its
    /// `state`: the vectors are named lost only while a live memory has
    /// none (a failed read counts as some missing).
    pub async fn legacy_lost_data_message(
        &self,
        state: &crate::legacy_lance::LegacyLance,
    ) -> Option<String> {
        if !state.has_unread_data() {
            return None;
        }
        let missing = match self.list_for_filtering().await {
            Ok(rows) => rows
                .iter()
                .any(|r| r.invalidated_at.is_none() && !r.has_embedding),
            Err(_) => true,
        };
        crate::legacy_lance::lost_data_message(state, missing.then(|| self.reembed_hint()))
    }

    /// Records `stamp` as 0.11's import record (test fixtures).
    #[cfg(any(test, feature = "test-support"))]
    pub async fn set_lance_import_stamp_for_test(&self, stamp: &str) -> Result<()> {
        self.index
            .set_lance_import_stamp_for_test(stamp)
            .await
            .map_err(StorageError::index("test lance import stamp"))
    }

    /// The index state to modify and save. Callers hold the write lock.
    async fn index_state_for_update(&self) -> Result<(PathBuf, crate::index_state::IndexState)> {
        let path = self.index_state_path()?;
        let state = crate::index_state::load_for_update(&path, &self.project_dir).await;
        Ok((path, state))
    }

    /// Recompute and persist the index stats (load-modify-save of the
    /// store's index state file; never the committed manifest, ST-2).
    ///
    /// Callers MUST hold the per-project write lock — every call site
    /// (`create`, `write_updated_locked`, `delete`, `reindex`) already runs
    /// inside it. Calling this unlocked could race another state writer
    /// (e.g. [`Self::set_embedding_fingerprint`]) and clobber its fields.
    ///
    /// This runs on every mutation while the lock is held, so it is kept
    /// deliberately cheap: one single-column index scan (no 7-column
    /// deserialize, no per-row summary allocation), and the rewrite is
    /// skipped entirely when the stats did not change (the common case for
    /// updates).
    async fn update_manifest_stats(&self) -> Result<()> {
        let (path, state) = self.index_state_for_update().await?;
        self.rescan_manifest_stats(&path, state).await
    }

    /// [`Self::update_manifest_stats`] for a write that added `added` rows
    /// carrying `new_scopes`, without the full `logical` column scan when the
    /// stats can be shown to have been current.
    ///
    /// The check is `count_rows()` (table metadata, no scan) against
    /// `memory_count + added`: when they agree the stats were in step before
    /// this write, so the new count and the union of the scopes are exactly
    /// what the scan would produce. Any disagreement falls back to the scan,
    /// so drifted stats still self-heal on the next write. (Stats whose
    /// count happens to match while the scope list is stale are corrected by
    /// the next update, delete or reindex, all of which always scan.)
    async fn update_manifest_stats_after(&self, added: usize, new_scopes: &[String]) -> Result<()> {
        let (path, mut state) = self.index_state_for_update().await?;
        let rows = self
            .index
            .count()
            .await
            .map_err(StorageError::index("count"))?;
        if rows != state.stats.memory_count + added {
            return self.rescan_manifest_stats(&path, state).await;
        }
        let mut logical_scopes = state.stats.logical_scopes.clone();
        logical_scopes.extend(new_scopes.iter().cloned());
        logical_scopes.sort();
        logical_scopes.dedup();
        state.stats.memory_count = rows;
        state.stats.logical_scopes = logical_scopes;
        crate::index_state::save(&path, &state).await
    }

    /// Recompute the stats from the index (one `logical` column scan) and
    /// write the index state when they changed.
    async fn rescan_manifest_stats(
        &self,
        path: &Path,
        mut state: crate::index_state::IndexState,
    ) -> Result<()> {
        let (memory_count, scope_set) = self
            .index
            .count_and_logical_scopes()
            .await
            .map_err(StorageError::index("stats scan"))?;
        // Sorted for a deterministic file (HashSet order used to make the
        // scope list churn between otherwise-identical rewrites).
        let mut logical_scopes: Vec<String> = scope_set.into_iter().collect();
        logical_scopes.sort();

        let mut current = state.stats.logical_scopes.clone();
        current.sort();
        if state.stats.memory_count == memory_count && current == logical_scopes {
            // Unchanged, but a missing file is still written: this is also
            // how a store whose state file was lost gets one back.
            if tokio::fs::try_exists(path).await.unwrap_or(true) {
                return Ok(());
            }
        }

        state.stats.memory_count = memory_count;
        state.stats.logical_scopes = logical_scopes;
        crate::index_state::save(path, &state).await
    }
}

/// Write content atomically and durably using write-to-temp-then-rename.
///
/// Creates a temp file in the same directory, writes and **fsyncs** it, then
/// persists (renames) to the target path.  `rename(2)` is atomic on
/// APFS/ext4, eliminating partial-read windows, and the fsync-before-rename
/// ensures the rename can never survive a power loss without the data (which
/// would leave a zero-length or partial file).  On Unix the parent directory
/// is fsynced afterwards so the rename itself is durable too.  The temp file
/// is auto-cleaned on error.
///
/// The blocking syscalls (write/fsync/rename) run on the blocking thread
/// pool so the async executor is never stalled.
///
/// Public because every writer of store-managed files — including the CLI's
/// `migrate`/`rollback` bulk rewrites — must honor the same atomicity
/// contract; a plain `std::fs::write` can leave a truncated memory file on
/// crash.
pub async fn atomic_write(path: &Path, content: &str) -> Result<()> {
    let path = path.to_path_buf();
    let content = content.to_owned();
    tokio::task::spawn_blocking(move || -> Result<()> {
        use std::io::Write;

        let parent = path.parent().ok_or_else(|| {
            StorageError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "atomic_write target has no parent directory",
            ))
        })?;
        let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
        tmp.as_file_mut().write_all(content.as_bytes())?;
        // fsync BEFORE rename: otherwise the rename can be persisted without
        // the file contents.
        tmp.as_file().sync_all()?;
        crate::replace_file::persist_replacing(tmp, &path)?;
        // fsync the directory so the rename (the file's existence under its
        // final name) is durable. Directories can't be opened for writing on
        // Windows, so this is Unix-only; the data itself is already synced.
        #[cfg(unix)]
        std::fs::File::open(parent)?.sync_all()?;
        Ok(())
    })
    .await
    .map_err(|e| {
        StorageError::Io(std::io::Error::other(format!(
            "atomic_write task failed: {e}"
        )))
    })?
}

/// The memory files of directories listed once, for a batch that writes many
/// memories under one lock (the sync apply). Each lookup answers what
/// [`find_memory_files`] would, without listing the directory again: a
/// batch of n memories listed each directory 3n times, which made applying
/// a large pull quadratic in the store's size. The caller reports every
/// file it writes or removes; nothing else may change the directories while
/// it holds the listing (the write lock).
#[derive(Default)]
pub(super) struct Listings {
    dirs: HashMap<PathBuf, BTreeMap<String, Vec<PathBuf>>>,
    /// Look ids up exactly, never as a prefix ([`Self::exact`]).
    exact: bool,
}

impl Listings {
    /// A listing whose lookups match a whole id only. The apply path holds
    /// full ids that came from another replica: a prefix lookup there let a
    /// received op whose id is a prefix of a live memory's id (`0193ab` for
    /// `0193ab…`) remove or replace that memory's file.
    pub(super) fn exact() -> Self {
        Self {
            dirs: HashMap::new(),
            exact: true,
        }
    }

    async fn dir(&mut self, dir: &Path) -> Result<&mut BTreeMap<String, Vec<PathBuf>>> {
        if !self.dirs.contains_key(dir) {
            let mut by_id: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
            if dir.exists() {
                let mut entries = async_fs::read_dir(dir).await?;
                while let Some(entry) = entries.next_entry().await? {
                    let path = entry.path();
                    if path.extension().and_then(|s| s.to_str()) != Some("md") {
                        continue;
                    }
                    if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                        let id = memory_file::extract_id_from_stem(stem).to_string();
                        by_id.entry(id).or_default().push(path);
                    }
                }
            }
            self.dirs.insert(dir.to_path_buf(), by_id);
        }
        Ok(self.dirs.get_mut(dir).expect("inserted above"))
    }

    /// [`find_memory_files`] over the listing.
    pub(super) async fn find(&mut self, dir: &Path, id: &str) -> Result<Vec<PathBuf>> {
        StorageError::refuse_blank_id("memory", id)?;
        let exact = self.exact;
        let by_id = self.dir(dir).await?;
        if exact {
            return Ok(by_id.get(id).cloned().unwrap_or_default());
        }
        let found: Vec<(&String, &Vec<PathBuf>)> = by_id
            .range::<str, _>((std::ops::Bound::Included(id), std::ops::Bound::Unbounded))
            .take_while(|(k, _)| k.starts_with(id))
            .filter(|(_, paths)| !paths.is_empty())
            .collect();
        if found.len() > 1 {
            if let Some((_, paths)) = found.iter().find(|(k, _)| k.as_str() == id) {
                return Ok((*paths).clone());
            }
            return Err(StorageError::AmbiguousId {
                prefix: id.to_string(),
                matches: found.len(),
            });
        }
        Ok(found.into_iter().flat_map(|(_, p)| p.clone()).collect())
    }

    fn key_of(path: &Path) -> Option<(PathBuf, String)> {
        let dir = path.parent()?.to_path_buf();
        if path.extension().and_then(|s| s.to_str()) != Some("md") {
            return None;
        }
        let stem = path.file_stem()?.to_str()?;
        Some((dir, memory_file::extract_id_from_stem(stem).to_string()))
    }

    /// Record a file written at `path` (in a listed directory or not).
    pub(super) fn wrote(&mut self, path: &Path) {
        let Some((dir, id)) = Self::key_of(path) else {
            return;
        };
        if let Some(by_id) = self.dirs.get_mut(&dir) {
            let paths = by_id.entry(id).or_default();
            if !paths.iter().any(|p| p == path) {
                paths.push(path.to_path_buf());
            }
        }
    }

    /// Record a file removed from `path`.
    pub(super) fn removed(&mut self, path: &Path) {
        let Some((dir, id)) = Self::key_of(path) else {
            return;
        };
        if let Some(paths) = self.dirs.get_mut(&dir).and_then(|m| m.get_mut(&id)) {
            paths.retain(|p| p != path);
        }
    }
}

/// Locate every file in `dir` whose stem matches the given ID (or ID prefix).
///
/// Multiple files may legitimately share one full ID: a rename-update (title
/// or visibility change) writes the new file before removing the old one, so
/// a crash in between leaves a stale duplicate. All files for the SAME full
/// ID are returned (callers resolve by mtime or clean them all up); matches
/// spanning DISTINCT full IDs are a true ambiguous-prefix error.
///
/// Returns an empty Vec when the directory does not exist.
async fn find_memory_files(dir: &Path, id: &str) -> Result<Vec<PathBuf>> {
    StorageError::refuse_blank_id("memory", id)?;
    if !dir.exists() {
        return Ok(Vec::new());
    }

    let mut matches = Vec::new();
    let mut distinct_ids = HashSet::new();
    let mut entries = async_fs::read_dir(dir).await?;
    while let Some(entry) = entries.next_entry().await? {
        let path = entry.path();
        // Memory files only. `<id>.bak` has the stem `<id>` and
        // `<id>.md.orig` a stem that starts with it; without this filter an
        // editor's backup was read as the memory, and removed by the next
        // update or delete.
        if path.extension().and_then(|s| s.to_str()) != Some("md") {
            continue;
        }
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
            if memory_file::stem_matches_id_prefix(stem, id) {
                distinct_ids.insert(memory_file::extract_id_from_stem(stem).to_string());
                matches.push(path);
            }
        }
    }

    if distinct_ids.len() > 1 {
        // An exact full-ID match beats prefix ambiguity: with legacy
        // non-UUID ids, "abc" and "abcd" can coexist, and `get("abc")` must
        // resolve to the exact memory rather than erroring (mirrors
        // `paths::find_memory_in_dir`).
        if distinct_ids.contains(id) {
            matches.retain(|path| {
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .is_some_and(|stem| memory_file::extract_id_from_stem(stem) == id)
            });
            return Ok(matches);
        }
        return Err(StorageError::AmbiguousId {
            prefix: id.to_string(),
            matches: distinct_ids.len(),
        });
    }
    Ok(matches)
}

/// Modification time of a file; `UNIX_EPOCH` when unavailable, so a file we
/// cannot stat loses any newest-wins comparison. Of a link, its own time.
async fn file_mtime(path: &Path) -> std::time::SystemTime {
    match async_fs::symlink_metadata(path).await {
        Ok(meta) => meta.modified().unwrap_or(std::time::SystemTime::UNIX_EPOCH),
        Err(_) => std::time::SystemTime::UNIX_EPOCH,
    }
}

/// Whether candidate `a` should be preferred over the current best `b` when
/// resolving which of several duplicate files for one memory ID is "current".
///
/// Newer mtime wins. On a *tie* (identical mtimes — common on filesystems with
/// 1-second mtime granularity when an update and its stale predecessor are
/// written in the same second, or when files are copied), the lexicographically
/// greater path wins. The tiebreak makes duplicate resolution **deterministic**
/// rather than dependent on directory-iteration order, which would otherwise let
/// a crash-during-rename resurrect stale content nondeterministically (finding
/// #14).
fn prefers_newer(a: (std::time::SystemTime, &Path), b: (std::time::SystemTime, &Path)) -> bool {
    match a.0.cmp(&b.0) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => a.1 > b.1,
    }
}

/// Whether file `a` of memory `id` is the memory rather than file `b`.
///
/// A file whose name carries the id beats one whose name does not: only the
/// first is what every lookup by id reads, and a crashed rename-update always
/// leaves two of the first kind, so the other one is a copy made by hand.
/// Between two of a kind, [`prefers_newer`].
fn wins_id(id: &str, a: (std::time::SystemTime, &Path), b: (std::time::SystemTime, &Path)) -> bool {
    match (stem_id(a.1) == Some(id), stem_id(b.1) == Some(id)) {
        (true, false) => true,
        (false, true) => false,
        _ => prefers_newer(a, b),
    }
}

/// What the name of a file moved aside ends with, before a number when the
/// name is taken ([`set_duplicate_aside`]).
const DUPLICATE_SUFFIX: &str = ".md.duplicate";

/// Whether two memories are the same but for their visibility and the time of
/// their last change. A crashed visibility change leaves such a pair.
pub(crate) fn says_the_same(a: &Memory, b: &Memory) -> bool {
    let mut b = b.clone();
    b.visibility = a.visibility;
    b.updated_at = a.updated_at;
    match (
        memory_file::write_memory_file(a),
        memory_file::write_memory_file(&b),
    ) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

/// Parses the memory file at `path` ([`visibility_of_its_dir`]).
pub(crate) fn parse_located(content: &str, path: &Path) -> Result<Memory> {
    let memory = memory_file::parse_memory_file_from(content, path)?;
    Ok(visibility_of_its_dir(memory, path))
}

/// `memory`, read from `path` in one of a store's two memory directories, with
/// the visibility of that directory. The directory says who sees the memory,
/// as it does for its index row: a file copied from one directory to the
/// other still names the first in its hidden block, and an update that
/// believed it would write over the first one's file, a sync scan send the
/// personal text as shared.
fn visibility_of_its_dir(mut memory: Memory, path: &Path) -> Memory {
    // `.engramdb/memories/` and `personal/memories/`.
    let dir = path.parent().and_then(Path::parent);
    match dir.and_then(Path::file_name).and_then(|n| n.to_str()) {
        Some(".engramdb") => memory.visibility = Visibility::Shared,
        Some("personal") => memory.visibility = Visibility::Personal,
        _ => {}
    }
    memory
}

/// Whether `name` is the name of a file [`set_duplicate_aside`] made.
pub(crate) fn is_set_aside(name: &str) -> bool {
    name.contains(DUPLICATE_SUFFIX)
}

/// Moves a memory file whose id another file has to `<name>.md.duplicate`
/// (`-2`, `-3`, … when that name is taken) and returns the new path. It is no
/// memory file under that name: no pass reads, indexes, syncs or deletes it.
pub(crate) async fn set_duplicate_aside(path: &Path) -> std::io::Result<PathBuf> {
    let stem = path.file_stem().unwrap_or_default().to_owned();
    for n in 1..1000 {
        let mut name = stem.clone();
        name.push(DUPLICATE_SUFFIX);
        if n > 1 {
            name.push(format!("-{n}"));
        }
        let aside = path.with_file_name(name);
        // The write lock is held, so no other EngramDB process takes the
        // name between the check and the rename.
        match async_fs::symlink_metadata(&aside).await {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
            Ok(_) => continue,
        }
        async_fs::rename(path, &aside).await?;
        return Ok(aside);
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "too many files moved aside under this name",
    ))
}

/// Pick the most recently modified path. `paths` must be non-empty.
async fn newest_by_mtime(paths: &[PathBuf]) -> &PathBuf {
    let mut best = &paths[0];
    let mut best_mtime = file_mtime(best).await;
    for path in &paths[1..] {
        let mtime = file_mtime(path).await;
        if prefers_newer((mtime, path), (best_mtime, best)) {
            best = path;
            best_mtime = mtime;
        }
    }
    best
}

/// Which copy of an id present in both visibility directories is the memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum CrossDirWinner {
    Shared,
    Personal,
}

/// An id with a file in both the shared and the personal directory.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct CrossDirDuplicate {
    pub id: String,
    pub shared: PathBuf,
    pub personal: PathBuf,
    pub winner: CrossDirWinner,
}

/// The one rule for an id in both directories, from each copy's parsed
/// `updated_at` (`None` = the copy does not parse):
///
/// - the newest `updated_at` wins;
/// - on a tie the **personal** copy wins — the private choice is the safe
///   one: a `git checkout` that restores a tracked shared file must not make
///   a memory public again;
/// - a copy that does not parse loses to one that does.
fn cross_dir_rule(
    shared: Option<chrono::DateTime<chrono::Utc>>,
    personal: Option<chrono::DateTime<chrono::Utc>>,
) -> CrossDirWinner {
    match (shared, personal) {
        (Some(s), Some(p)) if s > p => CrossDirWinner::Shared,
        (Some(_), None) => CrossDirWinner::Shared,
        _ => CrossDirWinner::Personal,
    }
}

/// [`cross_dir_rule`] for two files. `get`, `get_batch`, the staleness check,
/// `file_digests` and `reindex` all go through the rule, so they agree.
async fn cross_dir_winner(shared: &Path, personal: &Path) -> CrossDirWinner {
    async fn updated_at(path: &Path) -> Option<chrono::DateTime<chrono::Utc>> {
        let content = crate::bounded_read::read_memory_file(path).await.ok()?;
        Some(
            memory_file::parse_memory_file_from(&content, path)
                .ok()?
                .updated_at,
        )
    }
    cross_dir_rule(updated_at(shared).await, updated_at(personal).await)
}

/// The id a memory file's name carries.
fn stem_id(path: &Path) -> Option<&str> {
    path.file_stem()
        .and_then(|s| s.to_str())
        .map(memory_file::extract_id_from_stem)
}

/// The current file for `id` (or a unique prefix) in one directory: the
/// newest when a crashed rename left several for the same id.
async fn locate_memory_file(dir: &Path, id: &str) -> Result<Option<PathBuf>> {
    let mut matches = find_memory_files(dir, id).await?;
    Ok(match matches.len() {
        0 => None,
        1 => matches.pop(),
        // Multiple files for ONE full ID (`find_memory_files` already
        // rejected distinct IDs as ambiguous): a stale duplicate left by an
        // update that crashed between writing the renamed file and removing
        // the old one. The newest file is the current state — the rename
        // path always writes the new file last.
        _ => Some(newest_by_mtime(&matches).await.clone()),
    })
}

/// The two directories' files as one id → file map.
struct MergedDirs {
    by_id: HashMap<String, FileStat>,
    /// Every `.md` file, an id present in both directories counted once.
    file_count: usize,
    duplicates: Vec<CrossDirDuplicate>,
}

/// Merge the shared and the personal scan, resolving an id present in both
/// with [`cross_dir_winner`] (two file reads per such id, none otherwise).
async fn merge_cross_dir(shared: DirStats, personal: DirStats) -> MergedDirs {
    let mut file_count = shared.file_count + personal.file_count;
    let mut by_id = shared.by_id;
    let mut duplicates = Vec::new();
    for (id, personal_stat) in personal.by_id {
        let Some(shared_stat) = by_id.get(&id) else {
            by_id.insert(id, personal_stat);
            continue;
        };
        let winner = cross_dir_winner(&shared_stat.path, &personal_stat.path).await;
        duplicates.push(CrossDirDuplicate {
            id: id.clone(),
            shared: shared_stat.path.clone(),
            personal: personal_stat.path.clone(),
            winner,
        });
        file_count = file_count.saturating_sub(1);
        if winner == CrossDirWinner::Personal {
            by_id.insert(id, personal_stat);
        }
    }
    MergedDirs {
        by_id,
        file_count,
        duplicates,
    }
}

/// `.md` files in both directories, an id present in both counted once (the
/// `counts` tier: names only, no `statx`, no read).
async fn count_distinct_md_files(shared_dir: &Path, personal_dir: &Path) -> usize {
    async fn ids(dir: &Path) -> (usize, HashSet<String>) {
        let mut ids = HashSet::new();
        let mut count = 0;
        let Ok(mut entries) = async_fs::read_dir(dir).await else {
            return (0, ids);
        };
        while let Ok(Some(entry)) = entries.next_entry().await {
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) == Some("md") {
                count += 1;
                if let Some(id) = stem_id(&path) {
                    ids.insert(id.to_string());
                }
            }
        }
        (count, ids)
    }
    let (shared_count, shared_ids) = ids(shared_dir).await;
    let (personal_count, personal_ids) = ids(personal_dir).await;
    let in_both = shared_ids.intersection(&personal_ids).count();
    (shared_count + personal_count).saturating_sub(in_both)
}

/// Count `.md` files in a directory. Returns 0 if the directory doesn't exist.
#[cfg(test)]
async fn count_md_files(dir: &Path) -> usize {
    let Ok(mut entries) = async_fs::read_dir(dir).await else {
        return 0;
    };
    let mut count = 0;
    while let Ok(Some(entry)) = entries.next_entry().await {
        if entry.path().extension().and_then(|s| s.to_str()) == Some("md") {
            count += 1;
        }
    }
    count
}

/// One `.md` file's identity on disk, as the staleness check needs it.
pub(crate) struct FileStat {
    pub path: PathBuf,
    pub len: u64,
}

/// A directory's `.md` files, deduplicated by memory id.
pub(crate) struct DirStats {
    /// Winner per id, matching [`scan_dir_to_map_blocking`]'s newest-wins rule.
    pub by_id: HashMap<String, FileStat>,
    /// Every `.md` file, including duplicates that lost the id race — this is
    /// what the count tier has always compared against the row count.
    pub file_count: usize,
}

/// The columns an incremental rebuild must compare before it may skip a row.
///
/// Everything here is something a full rebuild would (re)write and that a
/// matching content hash does **not** imply — see the skip predicate in
/// `reindex_dir` for why each one is load-bearing.
struct RowIdentity {
    sha256: String,
    len: u64,
    has_embedding: bool,
}

/// One directory's parse result ([`MemoryStore::scan_dir`]).
#[derive(Default)]
struct ScannedDir {
    owned: Vec<(String, Memory, crate::digest::FileDigest)>,
    /// The file each owned id was read from.
    paths: HashMap<String, PathBuf>,
    /// Files that could not be read or parsed.
    unparseable: Vec<UnparseableMemoryFile>,
    /// Whether one of them could not be read at all and does not say whose
    /// it is: any memory without a file may be in it.
    unidentified: bool,
    /// Files renamed because their name hid their id: `(id, new path)`.
    renamed: Vec<(String, PathBuf)>,
    /// Files moved aside because another file has the same id.
    duplicates: Vec<DuplicateIdFile>,
}

/// A memory file moved aside because another file in the same directory has
/// the same id ([`set_duplicate_aside`]).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct DuplicateIdFile {
    pub id: String,
    /// Where the file was.
    pub path: PathBuf,
    /// Where it is now. Its name does not end in `.md`, so nothing reads it.
    pub aside: PathBuf,
}

/// A memory file `reindex` could not read or parse.
///
/// Its row and vectors are kept as they were (`preserved`) rather than
/// dropped: the file still exists, it is just unreadable right now — most
/// often an unresolved merge conflict, a byte that is not UTF-8, a link in
/// the file's place, or too large ([`within_scan_budget`]) — and dropping the row would delete the
/// memory from every query until someone noticed.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct UnparseableMemoryFile {
    pub path: PathBuf,
    /// Recovered from the frontmatter or the filename; `None` when neither
    /// yields an id (nothing can be kept then).
    pub id: Option<String>,
    pub error: String,
    /// Whether an existing row was carried across the rebuild.
    pub preserved: bool,
}

/// What a metadata rebuild did.
///
/// `indexed` counts every memory now represented in the index — skipped rows
/// included, since they are still correctly indexed. `skipped` is how many of
/// those needed no rewrite, and is always 0 for a full rebuild.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReindexCounts {
    pub indexed: usize,
    pub skipped: usize,
    /// Files that did not parse. Their rows, vectors and edges were kept
    /// (see [`UnparseableMemoryFile`]); every surface must show these.
    pub unparseable: Vec<UnparseableMemoryFile>,
    /// Ids with a file in both the shared and the personal directory: the
    /// id and the path of the copy that LOST ([`cross_dir_rule`]). The
    /// winner is indexed; the loser is left on disk — it may be a tracked
    /// file git would restore anyway, or a private copy with edits, and an
    /// unattended reindex (it also runs as the forced migration) must not
    /// decide that. An `update` or `delete` of the id removes it.
    pub shadowed: Vec<(String, PathBuf)>,
    /// Files renamed because their name did not carry the id of the memory
    /// inside (so it could not be found by id): `(id, new path)`.
    pub renamed: Vec<(String, PathBuf)>,
    /// Files moved aside because another file has the same id.
    pub duplicates: Vec<DuplicateIdFile>,
}

/// Split memory files into the ones a pass reads and the ones it leaves out
/// so as to hold at most `budget` bytes, smallest files first: a few huge
/// files cannot push out the ordinary ones. A file over the limit of one
/// memory file is left out as well.
///
/// What is left out is reported like a file that does not parse, so its row
/// and vectors are kept and it is never taken for a deleted memory. The id is
/// read from the start of the file.
async fn within_scan_budget(
    mut paths: Vec<PathBuf>,
    budget: u64,
) -> Result<(Vec<PathBuf>, Vec<UnparseableMemoryFile>)> {
    use crate::bounded_read::{read_memory_start, MAX_MEMORY_FILE_BYTES};
    const FRONTMATTER: u64 = 64 << 10;

    tokio::task::spawn_blocking(move || {
        // Of a link, its own size: what it points to is not read.
        let size = |p: &PathBuf| std::fs::symlink_metadata(p).map_or(0, |m| m.len());
        let sizes: Vec<u64> = paths.iter().map(size).collect();
        let largest = sizes.iter().max().copied().unwrap_or(0);
        let total = sizes.iter().fold(0u64, |a, b| a.saturating_add(*b));
        if total <= budget && largest <= MAX_MEMORY_FILE_BYTES {
            return Ok((paths, Vec::new()));
        }
        let mut order: Vec<usize> = (0..paths.len()).collect();
        order.sort_by_key(|&i| sizes[i]);
        let mut left_out = HashMap::new();
        let mut held = 0u64;
        for i in order {
            held = held.saturating_add(sizes[i]);
            if held <= budget && sizes[i] <= MAX_MEMORY_FILE_BYTES {
                continue;
            }
            let start = read_memory_start(&paths[i], FRONTMATTER).unwrap_or_default();
            let file = UnparseableMemoryFile {
                id: memory_file::recover_id(&String::from_utf8_lossy(&start), &paths[i]),
                path: paths[i].clone(),
                error: format!(
                    "not read: {} bytes, and the memory files of one directory may take {budget} \
                     together ({MAX_MEMORY_FILE_BYTES} each)",
                    sizes[i]
                ),
                preserved: false,
            };
            tracing::warn!(
                "{} is left out ({}); its index row and vectors are kept as they were",
                file.path.display(),
                file.error
            );
            left_out.insert(paths[i].clone(), file);
        }
        paths.retain(|p| !left_out.contains_key(p));
        Ok((paths, left_out.into_values().collect()))
    })
    .await
    .map_err(|e| StorageError::Validation(format!("memory file sizes: {e}")))?
}

/// Scan a directory for `.md` files, recording each one's path and length.
///
/// One `statx` per file (`DirEntry::metadata`, which on Linux is served from
/// the `getdents` batch where possible) and no file reads — this is the whole
/// cost of the `size` tier.
///
/// Duplicate ids resolve newest-wins, exactly as [`scan_dir_to_map_blocking`] does, so
/// the file the staleness check compares is the same one the read path would
/// serve. A file whose metadata cannot be read is skipped rather than counted
/// with a length of zero, which would report as drift.
async fn scan_dir_to_stats(dir: &Path) -> DirStats {
    let mut by_id: HashMap<String, FileStat> = HashMap::new();
    let mut file_count = 0;
    if !dir.exists() {
        return DirStats { by_id, file_count };
    }
    let Ok(mut entries) = async_fs::read_dir(dir).await else {
        return DirStats { by_id, file_count };
    };
    while let Ok(Some(entry)) = entries.next_entry().await {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("md") {
            continue;
        }
        file_count += 1;
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let Ok(meta) = entry.metadata().await else {
            continue;
        };
        let id = memory_file::extract_id_from_stem(stem).to_string();
        let stat = FileStat {
            path,
            len: meta.len(),
        };
        match by_id.get(&id) {
            Some(existing) => {
                // `prefers_newer`, like every other duplicate resolution: a
                // bare `>=` let equal mtimes resolve by directory order.
                if prefers_newer(
                    (file_mtime(&stat.path).await, &stat.path),
                    (file_mtime(&existing.path).await, &existing.path),
                ) {
                    by_id.insert(id, stat);
                }
            }
            None => {
                by_id.insert(id, stat);
            }
        }
    }
    DirStats { by_id, file_count }
}

/// Scan directories and build, per directory, a `HashMap` mapping memory ID
/// → path for the `.md` files whose id is in `wanted`. Handles both old
/// (`<uuid>.md`) and new (`<slug>_<uuid>.md`) filename formats. A directory
/// that does not exist gives an empty map.
///
/// The whole scan runs as one blocking task with `std::fs`. Through
/// `tokio::fs` each directory cost one blocking-pool hop per 32 entries:
/// on the network server's all-stores query (20 stores of 1,000 memories,
/// two directories and two or three reads per store) that was thousands of
/// thread hand-offs per query.
///
/// An entry whose id is not wanted costs only the `OsString` that
/// `DirEntry::file_name` returns: the id is compared as a slice of that
/// name, and only a wanted one is turned into an owned id and path.
async fn scan_dirs_to_maps<const N: usize>(
    dirs: [PathBuf; N],
    wanted: HashSet<String>,
) -> [HashMap<String, PathBuf>; N] {
    tokio::task::spawn_blocking(move || dirs.map(|dir| scan_dir_to_map_blocking(&dir, &wanted)))
        .await
        .unwrap_or_else(|_| std::array::from_fn(|_| HashMap::new()))
}

/// One directory of [`scan_dirs_to_maps`], on the calling thread.
fn scan_dir_to_map_blocking(dir: &Path, wanted: &HashSet<String>) -> HashMap<String, PathBuf> {
    let mut map = HashMap::new();
    if !dir.exists() {
        return map;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return map;
    };
    // The first failed entry ends the scan, as `tokio::fs::ReadDir` did.
    for entry in entries.map_while(std::io::Result::ok) {
        let name = entry.file_name();
        let name = Path::new(&name);
        if name.extension().and_then(|s| s.to_str()) == Some("md") {
            if let Some(stem) = name.file_stem().and_then(|s| s.to_str()) {
                let id = memory_file::extract_id_from_stem(stem);
                if !wanted.contains(id) {
                    continue;
                }
                let (id, path) = (id.to_string(), entry.path());
                match map.get(&id) {
                    // Stale duplicate from a crashed rename-update: keep the
                    // newest file (the rename path writes the new file last).
                    Some(existing) => {
                        if prefers_newer(
                            (file_mtime_blocking(&path), &path),
                            (file_mtime_blocking(existing), existing),
                        ) {
                            map.insert(id, path);
                        }
                    }
                    None => {
                        map.insert(id, path);
                    }
                }
            }
        }
    }
    map
}

/// [`file_mtime`] on the calling thread.
fn file_mtime_blocking(path: &Path) -> std::time::SystemTime {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => meta.modified().unwrap_or(std::time::SystemTime::UNIX_EPOCH),
        Err(_) => std::time::SystemTime::UNIX_EPOCH,
    }
}

/// Collect memory IDs from `.md` filenames in a directory into a `HashSet`.
/// Handles both old (`<uuid>.md`) and new (`<slug>_<uuid>.md`) formats.
async fn collect_stems(dir: &Path, stems: &mut HashSet<String>) -> std::io::Result<()> {
    let mut entries = match async_fs::read_dir(dir).await {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    while let Some(entry) = entries.next_entry().await? {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("md") {
            if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                let id = memory_file::extract_id_from_stem(stem);
                stems.insert(id.to_string());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod apply_tests;
#[cfg(test)]
mod handoff_tests;
#[cfg(test)]
mod scan_tests;
#[cfg(test)]
mod sync_tests;
#[cfg(test)]
mod tests;
