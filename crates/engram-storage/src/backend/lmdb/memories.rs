//! The memories index on LMDB: the `memories` and `chunks` tables, over the `filter`,
//! `memories`, `tags` and `vectors` databases of `db/index/`.
//!
//! The row layout is in [`super::rows`], the vector layout and the search
//! order in [`super::vectors`]. Every call runs its transaction on the
//! blocking pool (plan D10). A write is one transaction, so a row and its
//! tags, or a memory's vectors and its `has_embedding` flag, are never seen
//! apart (LanceDB took two commits for the latter).
//!
//! Differences from the LanceDB index of 0.10 and earlier, all deliberate:
//!
//! * vectors are int8 (plan D12): a distance is close to, not equal to, the
//!   `f32` one, and `chunks_for_memories` returns the vectors the int8 values
//!   stand for;
//! * results tied on score are ordered by memory id (LanceDB's order of ties
//!   was the hash map's);
//! * listings come in id order (LanceDB's in fragment order);
//! * there is no vector or scalar index to build, and no fragment to compact
//!   (`optimize` frees reader slots and marks a file for compaction).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use engram_types::{IndexFilter, MemoryType};
use heed::{RoTxn, RwTxn};

use super::env::{read_generation, Db, LmdbEnv, Tables, REBUILD_PENDING_KEY};
use super::rows::{self, decode_filter, decode_rest, encode_entry, tag_key};
use super::spec::INDEX;
use super::vectors::{self, Candidate, Query, TopK};
use crate::index::decode::{fold_chunk_score, rank_vector_matches};
use crate::index::{
    ChunkWrite, FilterProjection, IndexDigest, IndexEntry, IndexFilterable, IndexForFiltering,
    IndexSummary, SourceSessionLink, VectorMatch, WatchedEntry,
};

const FILTER: &str = "filter";
const MEMORIES: &str = "memories";
const TAGS: &str = "tags";
const VECTORS: &str = "vectors";
const EDGES: &str = "edges";
const EDGE_ENDS: &str = "edge_ends";

/// The `meta` key holding the vector width the `vectors` database was set up
/// for (u32, big-endian).
const VECTOR_DIMS_KEY: &[u8] = b"vector_dims";
/// What the last import of the store's LanceDB tables read (0.11's import,
/// plan phase 3), as JSON. Nothing writes it since 0.12; a backup carries
/// it, so a restore keeps the record that `lancedb/` was copied.
const LANCE_IMPORT_KEY: &[u8] = b"lance_import";

/// Set once the maintenance pass tried to embed again a store that skipped
/// 0.11 (its vectors were only in `lancedb/`), so it runs once, not on every
/// pass. Lives in the index meta like the import record.
const LEGACY_REEMBED_KEY: &[u8] = b"legacy_reembed";

/// Set once the first writable open of a store that skipped 0.11 warned
/// what it lost, so a later rebuild (a schema bump, a cleared derived
/// environment) does not warn again. `doctor` keeps reporting it.
const LEGACY_WARNED_KEY: &[u8] = b"legacy_warned";

/// The most chunks one search keeps before folding them into memories: the
/// same bound as the LanceDB search's over-fetch.
const MAX_CHUNK_FETCH: usize = 65_536;

/// The four databases of a row, plus `meta`.
#[derive(Clone, Copy)]
pub(super) struct Dbs {
    pub(super) filter: Db,
    pub(super) memories: Db,
    pub(super) tags: Db,
    pub(super) vectors: Db,
    /// A memory's declared edge rows, keyed by the memory (see `edges.rs`).
    pub(super) edges: Db,
    /// `len ‖ end ‖ owner` for both ends of every edge row.
    pub(super) edge_ends: Db,
    pub(super) meta: Db,
}

impl Dbs {
    /// The databases, `None` when the environment was never set up (a
    /// read-only handle then reads as empty).
    pub(super) fn of(t: &Tables) -> Option<Dbs> {
        Some(Dbs {
            filter: t.get(FILTER)?,
            memories: t.get(MEMORIES)?,
            tags: t.get(TAGS)?,
            vectors: t.get(VECTORS)?,
            edges: t.get(EDGES)?,
            edge_ends: t.get(EDGE_ENDS)?,
            meta: t.meta()?,
        })
    }

    pub(super) fn need(t: &Tables) -> heed::Result<Dbs> {
        Dbs::of(t)
            .ok_or_else(|| heed::Error::Decoding("the index environment is not set up".into()))
    }
}

pub(super) fn to_heed(err: anyhow::Error) -> heed::Error {
    heed::Error::Decoding(err.into())
}

/// LMDB's key size limit: heed builds LMDB with the default 511 bytes.
pub(crate) const MAX_KEY_BYTES: usize = 511;

/// `id` as a key, `None` when LMDB cannot hold it as one (empty or over
/// the limit): no row can have such a key, so it reads as absent.
pub(super) fn id_key(id: &str) -> Option<&[u8]> {
    (!id.is_empty() && id.len() <= MAX_KEY_BYTES).then_some(id.as_bytes())
}

/// The value of `id` in `db`; an id that cannot be a key is absent, as
/// Lance answers an empty or over-long id with no row.
pub(super) fn get_id<'t>(db: Db, txn: &'t RoTxn<'_>, id: &str) -> heed::Result<Option<&'t [u8]>> {
    match id_key(id) {
        Some(key) => db.get(txn, key),
        None => Ok(None),
    }
}

/// Deletes `id` from `db`; an id that cannot be a key has nothing to delete.
pub(super) fn delete_id(db: Db, txn: &mut RwTxn<'_>, id: &str) -> heed::Result<bool> {
    match id_key(id) {
        Some(key) => db.delete(txn, key),
        None => Ok(false),
    }
}

/// The longest memory id a row is kept for: a row's id goes into a `tags`
/// key after the tag (4 + up to [`rows::MAX_KEYED_TAG_BYTES`] + id bytes),
/// which must stay inside LMDB's 511-byte limit. The same bound as an edge
/// owner's. Memory ids are UUIDs; only a hand-written file has a longer one.
pub(crate) const MAX_ROW_ID_BYTES: usize = MAX_KEY_BYTES - 4 - rows::MAX_KEYED_TAG_BYTES;

/// Whether a row can be kept for `id` ([`MAX_ROW_ID_BYTES`]).
pub(crate) fn row_id_fits(id: &str) -> bool {
    !id.is_empty() && id.len() <= MAX_ROW_ID_BYTES
}

/// [`row_id_fits`], warning about an id that does not: its row and its
/// vectors are left out of the index, never a failed batch.
pub(super) fn indexable(id: &str, what: &str) -> bool {
    let fits = row_id_fits(id);
    if !fits {
        tracing::warn!(
            "memory id of {} bytes is not indexed ({what}): an LMDB index keeps ids of 1 to \
             {MAX_ROW_ID_BYTES} bytes (id starts {:?})",
            id.len(),
            id.chars().take(40).collect::<String>()
        );
    }
    fits
}

/// `id` as a key for a write, refused with the reason when LMDB cannot
/// hold it (memory ids are UUIDs, so only a malformed id gets here).
pub(super) fn put_key(id: &str) -> heed::Result<&[u8]> {
    id_key(id).ok_or_else(|| {
        heed::Error::Decoding(
            format!(
                "memory id of {} bytes cannot be an LMDB key (1 to {MAX_KEY_BYTES})",
                id.len()
            )
            .into(),
        )
    })
}

pub(super) fn key_str(key: &[u8]) -> heed::Result<&str> {
    std::str::from_utf8(key).map_err(|e| heed::Error::Decoding(Box::new(e)))
}

/// The LMDB memories index of one store.
#[derive(Clone)]
pub(crate) struct LmdbIndex {
    env: LmdbEnv,
    dimensions: usize,
    /// 0.11's import record, as this writable open read it.
    import_stamp: Option<Arc<str>>,
    rebuild_needed: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl std::fmt::Debug for LmdbIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LmdbIndex")
            .field("env", &self.env)
            .field("dimensions", &self.dimensions)
            .finish()
    }
}

/// A read-only read of an index that owes a rebuild from the store's files.
#[derive(Debug, thiserror::Error)]
#[error(
    "this store's index must be rebuilt from its memory files before it can be read; \
     any writable engramdb command there (or `engramdb reindex`) rebuilds it"
)]
pub(crate) struct RebuildOwed;

/// Whether the store whose `db/` folder this is was indexed before this
/// index existed: its index state or its LanceDB folder is beside it.
fn store_was_indexed(db_dir: &Path) -> bool {
    db_dir.parent().is_some_and(|store| {
        store.join(crate::paths::INDEX_STATE_FILE).exists() || store.join("lancedb").exists()
    })
}

/// Records a rebuild as owed in the index at `db_dir`, as a cleared older
/// layout does (test fixtures).
#[cfg(any(test, feature = "test-support"))]
pub(crate) fn mark_rebuild_pending_for_test(db_dir: &Path) {
    let (env, _) = LmdbEnv::open_writable(db_dir, &INDEX).unwrap();
    env.write("test rebuild pending", |txn, t| {
        Dbs::need(t)?.meta.put(txn, REBUILD_PENDING_KEY, &[])
    })
    .unwrap();
}

impl LmdbIndex {
    /// Opens (creating if needed) the index under `db_dir` (a store's `db/`
    /// folder), for writing.
    pub(crate) async fn new(db_dir: &Path, dimensions: usize) -> Result<Self> {
        let db_dir = db_dir.to_path_buf();
        tokio::task::spawn_blocking(move || Self::new_blocking(&db_dir, dimensions))
            .await
            .context("LMDB open task failed")?
    }

    fn new_blocking(db_dir: &Path, dimensions: usize) -> Result<Self> {
        // A new index beside a store that was indexed before (its index
        // state or a LanceDB folder is there) holds none of its rows: it is
        // owed a rebuild from the files like a cleared one. The mark rides
        // the transaction that creates the index, so an open killed right
        // after it still leaves the rebuild owed. (0.12 reads nothing from a
        // LanceDB folder: a store that skipped 0.11 gets its vectors back
        // from the re-embed, `ops::maintenance::reembed_after_skipped_import`.)
        let options = super::env::EnvOptions {
            owes_rebuild_if_created: store_was_indexed(db_dir),
            ..super::env::EnvOptions::default()
        };
        let (env, _opened) = LmdbEnv::open_writable_with(db_dir, &INDEX, &options)?;
        let width = u32::try_from(dimensions).context("vector width too large")?;
        // The width the vectors database is for is set once, as LanceDB set
        // it when it created the chunks table.
        // The write re-reads the width in its own transaction, so two
        // openers of other widths cannot both see none and both set theirs;
        // the read first keeps an ordinary open from committing (and moving
        // the generation every cache is keyed on).
        let stored = env.read("lmdb vector width", |txn, t| match t.meta() {
            Some(meta) => Ok(meta.get(txn, VECTOR_DIMS_KEY)?.is_some()),
            None => Ok(false),
        })?;
        if !stored {
            env.write("lmdb vector width", |txn, t| {
                let meta = Dbs::need(t)?.meta;
                if meta.get(txn, VECTOR_DIMS_KEY)?.is_none() {
                    meta.put(txn, VECTOR_DIMS_KEY, &width.to_be_bytes())?;
                }
                Ok(())
            })?;
        }
        let (rebuild_needed, import_stamp) =
            env.read("lmdb rebuild pending", |txn, t| match t.meta() {
                Some(meta) => Ok((
                    meta.get(txn, REBUILD_PENDING_KEY)?.is_some(),
                    meta.get(txn, LANCE_IMPORT_KEY)?
                        .map(|b| Arc::from(String::from_utf8_lossy(b))),
                )),
                None => Ok((false, None)),
            })?;
        Ok(LmdbIndex {
            env,
            dimensions,
            import_stamp,
            rebuild_needed: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(rebuild_needed)),
        })
    }

    /// Opens an index that exists, creating nothing; `None` when there is
    /// none. Its writes are refused.
    pub(crate) async fn open_existing(db_dir: &Path, dimensions: usize) -> Result<Option<Self>> {
        let db_dir = db_dir.to_path_buf();
        tokio::task::spawn_blocking(move || -> Result<Option<Self>> {
            LmdbEnv::open_read_only(&db_dir, &INDEX)?
                .map(|env| -> Result<Self> {
                    // A read-only view reports a rebuild still owed (the
                    // dashboard's "schema behind"), never does it.
                    let pending = env.read("lmdb rebuild pending", |txn, t| match t.meta() {
                        Some(meta) => Ok(meta.get(txn, REBUILD_PENDING_KEY)?.is_some()),
                        None => Ok(false),
                    })?;
                    Ok(LmdbIndex {
                        env,
                        dimensions,
                        import_stamp: None,
                        rebuild_needed: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
                            pending,
                        )),
                    })
                })
                .transpose()
        })
        .await
        .context("LMDB open task failed")?
    }

    /// Whether this open cleared an index of an older layout, which the
    /// store must then rebuild from its files (LanceDB's "schema was
    /// behind").
    ///
    /// A read-only handle reads the environment each time (one short read
    /// transaction, run where it is called: no I/O beyond a mapped page):
    /// another process may have cleared or rebuilt the index since this
    /// open, and a read-only handle refuses its reads exactly while a
    /// rebuild is owed.
    pub(crate) fn memories_schema_was_behind(&self) -> bool {
        let opened_behind = self
            .rebuild_needed
            .load(std::sync::atomic::Ordering::SeqCst);
        if self.env.is_writable() {
            return opened_behind;
        }
        self.rebuild_pending_now().unwrap_or(opened_behind)
    }

    /// Whether a rebuild is still owed, read from the environment (another
    /// process may have finished it, or cleared the index, since this open).
    pub(crate) async fn rebuild_pending(&self) -> Result<bool> {
        self.blocking(|this| this.rebuild_pending_now()).await
    }

    fn rebuild_pending_now(&self) -> Result<bool> {
        Ok(self
            .env
            .read("lmdb rebuild pending", |txn, t| match t.meta() {
                Some(meta) => Ok(meta.get(txn, REBUILD_PENDING_KEY)?.is_some()),
                None => Ok(false),
            })?)
    }

    /// The record of 0.11's import of the store's LanceDB tables
    /// ([`crate::legacy_lance`]), as JSON; `None` when it never ran here.
    pub(crate) async fn lance_import_stamp(&self) -> Result<Option<String>> {
        self.blocking(|this| {
            this.read(
                "lmdb lance import stamp",
                || None,
                |txn, dbs| {
                    Ok(dbs
                        .meta
                        .get(txn, LANCE_IMPORT_KEY)?
                        .map(|b| String::from_utf8_lossy(b).into_owned()))
                },
            )
        })
        .await
    }

    /// [`Self::lance_import_stamp`] as this writable open read it.
    pub(crate) fn import_stamp_at_open(&self) -> Option<&str> {
        self.import_stamp.as_deref()
    }

    /// Makes a new, empty index under `db_dir` that owes a rebuild from the
    /// files and holds `stamp` as 0.11's import record.
    pub(crate) fn create_owing_rebuild(db_dir: &Path, stamp: Option<&str>) -> Result<()> {
        let options = super::env::EnvOptions {
            owes_rebuild_if_created: true,
            ..super::env::EnvOptions::default()
        };
        let (env, _) = LmdbEnv::open_writable_with(db_dir, &INDEX, &options)?;
        if let Some(stamp) = stamp {
            env.write("lance import stamp", |txn, t| {
                Dbs::need(t)?
                    .meta
                    .put(txn, LANCE_IMPORT_KEY, stamp.as_bytes())
            })?;
        }
        Ok(())
    }

    /// Whether [`LEGACY_REEMBED_KEY`] is set.
    pub(crate) async fn legacy_reembed_tried(&self) -> Result<bool> {
        self.meta_flag("lmdb legacy re-embed marker", LEGACY_REEMBED_KEY)
            .await
    }

    /// Sets [`LEGACY_REEMBED_KEY`].
    pub(crate) async fn mark_legacy_reembed_tried(&self) -> Result<()> {
        self.set_meta_flag("legacy re-embed marker", LEGACY_REEMBED_KEY)
            .await
    }

    /// Whether [`LEGACY_WARNED_KEY`] is set.
    pub(crate) async fn legacy_warned(&self) -> Result<bool> {
        self.meta_flag("lmdb legacy warning marker", LEGACY_WARNED_KEY)
            .await
    }

    /// Sets [`LEGACY_WARNED_KEY`].
    pub(crate) async fn mark_legacy_warned(&self) -> Result<()> {
        self.set_meta_flag("legacy warning marker", LEGACY_WARNED_KEY)
            .await
    }

    /// Whether the meta key `key` is set (an index that does not read is
    /// an error, for the caller to decide).
    async fn meta_flag(&self, what: &'static str, key: &'static [u8]) -> Result<bool> {
        self.blocking(move |this| {
            this.read(
                what,
                || false,
                |txn, dbs| Ok(dbs.meta.get(txn, key)?.is_some()),
            )
        })
        .await
    }

    /// Sets the meta key `key`.
    async fn set_meta_flag(&self, what: &'static str, key: &'static [u8]) -> Result<()> {
        self.blocking(move |this| this.write(what, |txn, dbs| dbs.meta.put(txn, key, b"1")))
            .await
    }

    /// Records `stamp` as the import record (test fixtures: a store 0.11
    /// imported).
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) async fn set_lance_import_stamp_for_test(&self, stamp: &str) -> Result<()> {
        let stamp = stamp.to_owned();
        self.blocking(move |this| {
            this.write("test lance import stamp", |txn, dbs| {
                dbs.meta.put(txn, LANCE_IMPORT_KEY, stamp.as_bytes())
            })
        })
        .await
    }

    /// Forget that this handle opened an index that owed a rebuild, without
    /// touching the persisted record: another open did the rebuild while
    /// this one waited, and the caller just read the record as clear. Only
    /// [`Self::schema_rebuilt`] (after the stamp or a full reindex) deletes
    /// the record.
    pub(crate) fn forget_opened_behind(&self) {
        self.rebuild_needed
            .store(false, std::sync::atomic::Ordering::SeqCst);
    }

    /// The store rebuilt this index from its files and stamped its state:
    /// the rebuild is no longer owed.
    pub(crate) async fn schema_rebuilt(&self) -> Result<()> {
        self.rebuild_needed
            .store(false, std::sync::atomic::Ordering::SeqCst);
        // Read first: a write with nothing to delete would still commit and
        // move the generation every cache is keyed on.
        if !self.rebuild_pending().await? {
            return Ok(());
        }
        self.blocking(|this| {
            this.write("lmdb rebuild done", |txn, dbs| {
                if dbs.meta.get(txn, REBUILD_PENDING_KEY)?.is_some() {
                    dbs.meta.delete(txn, REBUILD_PENDING_KEY)?;
                }
                Ok(())
            })
        })
        .await
    }

    /// Whether this handle may write (not an `open_existing` one).
    pub(crate) fn is_writable(&self) -> bool {
        self.env.is_writable()
    }

    /// Frees the reader slots of dead processes; returns how many.
    pub(crate) fn clear_stale_readers(&self) -> crate::Result<usize> {
        self.env.clear_stale_readers()
    }

    /// This index's environment and the store's other environments that
    /// exist (opened read-only, or the process's own copy when it has one).
    pub(crate) fn store_envs(&self) -> Vec<LmdbEnv> {
        let mut envs = vec![self.env.clone()];
        if let Some(db_dir) = self.env.path().parent() {
            for spec in [&super::spec::CONVERSATIONS, &super::spec::TELEMETRY] {
                // One that will not open is skipped: the others are still
                // measured (its own reads report the failure).
                match LmdbEnv::open_read_only(db_dir, spec) {
                    Ok(Some(env)) => envs.push(env),
                    Ok(None) => {}
                    Err(err) => {
                        tracing::warn!("lmdb: skipping {} in {}: {err}", spec.dir, db_dir.display())
                    }
                }
            }
        }
        envs
    }

    #[cfg(test)]
    /// The environment folder.
    pub(crate) fn path(&self) -> &Path {
        self.env.path()
    }

    #[cfg(any(test, feature = "test-support"))]
    /// The environment folder (canonical).
    pub(crate) fn env_path(&self) -> &Path {
        self.env.path()
    }

    #[cfg(any(test, feature = "test-support"))]
    /// The generation counter: changes with every committed write.
    pub(crate) async fn generation(&self) -> Result<u64> {
        self.blocking(|this| Ok(this.env.generation()?)).await
    }

    pub(super) async fn blocking<R: Send + 'static>(
        &self,
        f: impl FnOnce(&LmdbIndex) -> Result<R> + Send + 'static,
    ) -> Result<R> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || f(&this))
            .await
            .context("LMDB task failed")?
    }

    /// A read of the index. On a read-only handle an index that owes a
    /// rebuild (cleared, or created beside an indexed store) is refused with
    /// [`RebuildOwed`]: its rows are missing or incomplete, and only a
    /// writable open rebuilds it.
    pub(super) fn read<R>(
        &self,
        op: &'static str,
        empty: impl FnOnce() -> R,
        f: impl FnOnce(&RoTxn<'_>, Dbs) -> heed::Result<R>,
    ) -> Result<R> {
        // Checked in the read's own transaction, so a clear committed in
        // between cannot slip an empty answer past it.
        let refuse_owed = !self.env.is_writable();
        self.env
            .read(op, |txn, t| {
                if refuse_owed {
                    if let Some(meta) = t.meta() {
                        if meta.get(txn, REBUILD_PENDING_KEY)?.is_some() {
                            return Ok(None);
                        }
                    }
                }
                match Dbs::of(t) {
                    Some(dbs) => f(txn, dbs).map(Some),
                    None => Ok(Some(empty())),
                }
            })?
            .ok_or_else(|| anyhow::Error::new(RebuildOwed))
    }

    pub(super) fn write<R>(
        &self,
        op: &'static str,
        mut f: impl FnMut(&mut RwTxn<'_>, Dbs) -> heed::Result<R>,
    ) -> Result<R> {
        Ok(self.env.write(op, |txn, t| f(txn, Dbs::need(t)?))?)
    }

    // ---- rows -------------------------------------------------------------

    /// Inserts or replaces one row.
    pub(crate) async fn upsert(&self, entry: &IndexEntry) -> Result<()> {
        self.upsert_batch(std::slice::from_ref(entry)).await
    }

    /// Inserts or replaces many rows in one transaction.
    pub(crate) async fn upsert_batch(&self, entries: &[IndexEntry]) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        // A row whose id LMDB cannot key is left out with a warning, never
        // a failed batch: a reindex upserts every file in one batch after it
        // cleared the rows, so one such file would leave the index empty.
        let encoded = entries
            .iter()
            .filter(|e| indexable(&e.id, "row"))
            .map(|e| Ok((e.id.clone(), encode_entry(e)?, e.tags.clone())))
            .collect::<Result<Vec<_>>>()?;
        if encoded.is_empty() {
            return Ok(());
        }
        self.blocking(move |this| {
            this.write("lmdb upsert rows", |txn, dbs| {
                for (id, value, tags) in &encoded {
                    put_row(txn, dbs, id, value, tags)?;
                }
                Ok(())
            })
        })
        .await
    }

    /// Deletes one row (its vectors stay, as with LanceDB).
    pub(crate) async fn delete(&self, id: &str) -> Result<()> {
        self.delete_batch(&[id.to_owned()]).await
    }

    /// Deletes many rows in one transaction.
    pub(crate) async fn delete_batch(&self, ids: &[String]) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let ids = ids.to_vec();
        self.blocking(move |this| {
            this.write("lmdb delete rows", |txn, dbs| {
                for id in &ids {
                    delete_row(txn, dbs, id)?;
                }
                Ok(())
            })
        })
        .await
    }

    /// The number of rows.
    pub(crate) async fn count(&self) -> Result<usize> {
        self.blocking(|this| {
            this.read(
                "lmdb count rows",
                || 0,
                |txn, dbs| Ok(usize::try_from(dbs.filter.len(txn)?).unwrap_or(usize::MAX)),
            )
        })
        .await
    }

    /// The number of rows and every logical scope they name.
    pub(crate) async fn count_and_logical_scopes(&self) -> Result<(usize, HashSet<String>)> {
        self.blocking(|this| {
            this.read("lmdb logical scopes", Default::default, |txn, dbs| {
                let mut count = 0;
                let mut scopes = HashSet::new();
                for item in dbs.filter.iter(txn)? {
                    let (_, value) = item?;
                    count += 1;
                    scopes.extend(decode_filter(value).map_err(to_heed)?.logical);
                }
                Ok((count, scopes))
            })
        })
        .await
    }

    /// Rows per memory type.
    pub(crate) async fn count_by_type(&self) -> Result<HashMap<MemoryType, usize>> {
        self.blocking(|this| {
            this.read("lmdb count by type", HashMap::new, |txn, dbs| {
                let mut counts = HashMap::new();
                for item in dbs.filter.iter(txn)? {
                    let (_, value) = item?;
                    let row = decode_filter(value).map_err(to_heed)?;
                    *counts
                        .entry(row.memory_type().map_err(to_heed)?)
                        .or_insert(0) += 1;
                }
                Ok(counts)
            })
        })
        .await
    }

    /// Every row's id, in id order.
    pub(crate) async fn list_ids(&self) -> Result<Vec<String>> {
        self.blocking(|this| {
            this.read("lmdb list ids", Vec::new, |txn, dbs| {
                let mut ids = Vec::new();
                for item in dbs.filter.lazily_decode_data().iter(txn)? {
                    let (key, _) = item?;
                    ids.push(key_str(key)?.to_owned());
                }
                Ok(ids)
            })
        })
        .await
    }

    /// Whether a row with exactly this id exists.
    pub(crate) async fn id_exists(&self, id: &str) -> Result<bool> {
        let id = id.to_owned();
        self.blocking(move |this| {
            this.read(
                "lmdb id exists",
                || false,
                |txn, dbs| Ok(get_id(dbs.filter, txn, &id)?.is_some()),
            )
        })
        .await
    }

    /// The ids that start with `prefix` (byte for byte, case kept), in id
    /// order.
    pub(crate) async fn find_ids_by_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        let prefix = prefix.to_owned();
        self.blocking(move |this| {
            this.read("lmdb prefix lookup", Vec::new, |txn, dbs| {
                let mut ids = Vec::new();
                let filter = dbs.filter.lazily_decode_data();
                // LMDB refuses an empty key, so the empty prefix (every id,
                // like Lance's `LIKE '%'`) walks the whole database.
                if prefix.is_empty() {
                    for item in filter.iter(txn)? {
                        ids.push(key_str(item?.0)?.to_owned());
                    }
                } else {
                    for item in filter.prefix_iter(txn, prefix.as_bytes())? {
                        ids.push(key_str(item?.0)?.to_owned());
                    }
                }
                Ok(ids)
            })
        })
        .await
    }

    /// Every memory that cites at least one source session.
    pub(crate) async fn list_source_session_links(&self) -> Result<Vec<SourceSessionLink>> {
        self.blocking(|this| {
            this.read("lmdb source sessions", Vec::new, |txn, dbs| {
                let mut out = Vec::new();
                for item in dbs.memories.iter(txn)? {
                    let (key, value) = item?;
                    let rest = decode_rest(value).map_err(to_heed)?;
                    if !rest.source_sessions.is_empty() {
                        out.push(SourceSessionLink {
                            memory_id: key_str(key)?.to_owned(),
                            sessions: rest.source_sessions,
                        });
                    }
                }
                Ok(out)
            })
        })
        .await
    }

    /// Every row's content digest and `has_embedding` flag.
    pub(crate) async fn list_digests(&self) -> Result<Vec<IndexDigest>> {
        self.blocking(|this| {
            this.read("lmdb digests", Vec::new, |txn, dbs| {
                let mut out = Vec::new();
                for item in dbs.filter.iter(txn)? {
                    let (key, value) = item?;
                    let row = decode_filter(value).map_err(to_heed)?;
                    let rest = rest_of(txn, dbs, key)?;
                    out.push(IndexDigest {
                        memory_id: key_str(key)?.to_owned(),
                        content_sha256: rest.content_sha256,
                        content_len: rest.content_len,
                        has_embedding: row.has_embedding,
                    });
                }
                Ok(out)
            })
        })
        .await
    }

    /// Every row's summary projection.
    pub(crate) async fn list_summary(&self) -> Result<Vec<IndexSummary>> {
        self.blocking(|this| {
            this.read("lmdb list summaries", Vec::new, |txn, dbs| {
                let mut out = Vec::new();
                for item in dbs.filter.iter(txn)? {
                    let (key, value) = item?;
                    let row = decode_filter(value).map_err(to_heed)?;
                    out.push(row.summary(key_str(key)?).map_err(to_heed)?);
                }
                Ok(out)
            })
        })
        .await
    }

    /// Every row's displayable projection.
    pub(crate) async fn list_filterable(&self) -> Result<Vec<IndexFilterable>> {
        self.filterable_where(None).await
    }

    /// The displayable rows of one memory type.
    pub(crate) async fn list_filterable_of_type(
        &self,
        type_: MemoryType,
    ) -> Result<Vec<IndexFilterable>> {
        self.filterable_where(Some(type_.as_str().to_owned())).await
    }

    async fn filterable_where(&self, type_name: Option<String>) -> Result<Vec<IndexFilterable>> {
        self.blocking(move |this| {
            this.read("lmdb list filterable", Vec::new, |txn, dbs| {
                let mut out = Vec::new();
                for item in dbs.filter.iter(txn)? {
                    let (key, value) = item?;
                    let row = decode_filter(value).map_err(to_heed)?;
                    if type_name.as_deref().is_some_and(|t| t != row.type_) {
                        continue;
                    }
                    let rest = rest_of(txn, dbs, key)?;
                    out.push(row.filterable(key_str(key)?, &rest).map_err(to_heed)?);
                }
                Ok(out)
            })
        })
        .await
    }

    /// Every row's filtering projection, every column.
    pub(crate) async fn list_for_filtering(&self) -> Result<Vec<IndexForFiltering>> {
        self.list_for_filtering_projected(FilterProjection::Full)
            .await
    }

    /// Every row's filtering projection.
    pub(crate) async fn list_for_filtering_projected(
        &self,
        proj: FilterProjection,
    ) -> Result<Vec<IndexForFiltering>> {
        self.list_for_filtering_matching(&IndexFilter::default(), proj)
            .await
    }

    /// The filtering projection of the rows `filter` keeps
    /// ([`IndexFilter::matches`], evaluated here in one scan).
    pub(crate) async fn list_for_filtering_matching(
        &self,
        filter: &IndexFilter,
        proj: FilterProjection,
    ) -> Result<Vec<IndexForFiltering>> {
        let filter = filter.clone();
        self.blocking(move |this| {
            this.read("lmdb list for filtering", Vec::new, |txn, dbs| {
                scan_filtering(txn, dbs, &filter, proj)
            })
        })
        .await
    }

    /// The filtering projection of exactly `ids` (unknown ids are absent),
    /// once each, in id order.
    pub(crate) async fn list_for_filtering_by_ids(
        &self,
        ids: &[String],
        proj: FilterProjection,
    ) -> Result<Vec<IndexForFiltering>> {
        let ids: BTreeSet<String> = ids.iter().cloned().collect();
        self.blocking(move |this| {
            this.read("lmdb rows by id", Vec::new, |txn, dbs| {
                let mut out = Vec::new();
                for id in &ids {
                    if let Some(value) = get_id(dbs.filter, txn, id)? {
                        let row = decode_filter(value).map_err(to_heed)?;
                        out.push(row.for_filtering(id, proj).map_err(to_heed)?);
                    }
                }
                Ok(out)
            })
        })
        .await
    }

    /// Every row, full projection, from [`crate::row_cache`] when it is on;
    /// `None` when it is off. The entry is keyed by the environment folder
    /// (its inode and birth time, which a re-created store changes) and the
    /// generation, read in the same transaction as the rows.
    pub(crate) async fn list_for_filtering_cached(&self) -> Result<Option<Vec<IndexForFiltering>>> {
        if !crate::row_cache::enabled() {
            return Ok(None);
        }
        let Some(key) = cache_key(self.env.path(), "rows") else {
            return Ok(None);
        };
        self.blocking(move |this| {
            let generation = this.env.generation()?;
            if let Some(rows) = crate::row_cache::get(&key, generation) {
                return Ok(Some(rows.as_ref().clone()));
            }
            let (generation, rows) = this.read(
                "lmdb cached rows",
                || (0, Vec::new()),
                |txn, dbs| {
                    Ok((
                        read_generation(txn, dbs.meta)?,
                        scan_filtering(txn, dbs, &IndexFilter::default(), FilterProjection::Full)?,
                    ))
                },
            )?;
            let rows = Arc::new(rows);
            crate::row_cache::put(&key, generation, Arc::clone(&rows));
            Ok(Some(Arc::unwrap_or_clone(rows)))
        })
        .await
    }

    /// Every row that watches at least one path.
    pub(crate) async fn list_watched(&self) -> Result<Vec<WatchedEntry>> {
        self.blocking(|this| {
            this.read("lmdb watched rows", Vec::new, |txn, dbs| {
                let mut out = Vec::new();
                for item in dbs.filter.iter(txn)? {
                    let (key, value) = item?;
                    let row = decode_filter(value).map_err(to_heed)?;
                    if !row.watch_paths.is_empty() {
                        out.push(row.watched(key_str(key)?).map_err(to_heed)?);
                    }
                }
                Ok(out)
            })
        })
        .await
    }

    #[cfg(test)]
    /// The ids of the memories carrying `tag` (exactly), in id order.
    pub(crate) async fn ids_with_tag(&self, tag: &str) -> Result<Vec<String>> {
        let prefix = rows::tag_prefix(tag);
        self.blocking(move |this| {
            this.read("lmdb tag lookup", Vec::new, |txn, dbs| {
                let mut out = Vec::new();
                for item in dbs.tags.lazily_decode_data().prefix_iter(txn, &prefix)? {
                    let (key, _) = item?;
                    out.push(key_str(&key[prefix.len()..])?.to_owned());
                }
                Ok(out)
            })
        })
        .await
    }

    #[cfg(test)]
    /// The rows of `ids` as entries, to put back with
    /// [`Self::restore_entries`].
    pub(crate) async fn snapshot_entries(&self, ids: &[String]) -> Result<Vec<IndexEntry>> {
        let ids = ids.to_vec();
        self.blocking(move |this| {
            this.read("lmdb snapshot rows", Vec::new, |txn, dbs| {
                let mut out = Vec::new();
                for id in &ids {
                    if let Some(value) = get_id(dbs.filter, txn, id)? {
                        let row = decode_filter(value).map_err(to_heed)?;
                        let rest = rest_of(txn, dbs, id.as_bytes())?;
                        out.push(row.entry(id, &rest).map_err(to_heed)?);
                    }
                }
                Ok(out)
            })
        })
        .await
    }

    #[cfg(test)]
    /// Puts back rows [`Self::snapshot_entries`] took. The layout never
    /// changes under a snapshot (a new layout clears the environment); a
    /// row whose id the index cannot key is the one loss. Returns
    /// (restored, lost).
    pub(crate) async fn restore_entries(&self, entries: Vec<IndexEntry>) -> Result<(usize, usize)> {
        let kept = entries.iter().filter(|e| row_id_fits(&e.id)).count();
        let lost = entries.len() - kept;
        self.upsert_batch(&entries).await?;
        Ok((kept, lost))
    }

    #[cfg(test)]
    /// Empties the rows and tags (the vectors stay).
    pub(crate) async fn clear_memories(&self) -> Result<()> {
        self.blocking(|this| {
            this.write("lmdb clear rows", |txn, dbs| {
                dbs.filter.clear(txn)?;
                dbs.memories.clear(txn)?;
                dbs.tags.clear(txn)
            })
        })
        .await
    }

    /// Empties rows and vectors. Tests only, as with LanceDB.
    #[cfg(test)]
    pub(crate) async fn clear(&self) -> Result<()> {
        self.clear_memories().await?;
        self.clear_chunks().await
    }

    /// Whether the index folder was deleted or created again since this
    /// handle opened it: the handle then reads the old, unlinked file.
    pub(crate) fn index_replaced(&self) -> bool {
        self.env.is_replaced()
    }

    /// Overwrite a row's filter value with bytes that do not decode (a
    /// damaged value). Tests only.
    #[cfg(test)]
    pub(crate) async fn damage_row_for_test(&self, id: &str) -> Result<()> {
        let id = id.to_owned();
        self.blocking(move |this| {
            this.write("lmdb damage row", |txn, dbs| {
                dbs.filter.put(txn, put_key(&id)?, &[0xff, 0xff, 0xff])
            })
        })
        .await
    }

    /// Null a row's keyword stems (the shape of a row written before stems
    /// were stored). Test fixtures only.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) async fn null_keyword_stems_for_test(&self, ids: &[String]) -> Result<()> {
        let ids = ids.to_vec();
        self.blocking(move |this| {
            this.write("lmdb null stems", |txn, dbs| {
                for id in &ids {
                    let Some(value) = get_id(dbs.filter, txn, id)?.map(<[u8]>::to_vec) else {
                        continue;
                    };
                    let mut row = decode_filter(&value).map_err(to_heed)?;
                    row.stems = rows::RawBytes(&[]);
                    let bytes = super::codec::encode(&row)?;
                    dbs.filter.put(txn, put_key(id)?, &bytes)?;
                }
                Ok(())
            })
        })
        .await
    }

    // ---- vectors ----------------------------------------------------------

    fn check_widths(&self, memory_id: &str, chunks: &[Vec<f32>]) -> Result<()> {
        for (i, chunk) in chunks.iter().enumerate() {
            if chunk.len() != self.dimensions {
                bail!(
                    "Embedding dimension mismatch for memory '{}': chunk {} has {} dimensions \
                     but the index expects {}. The embedding provider and the configured \
                     [embeddings].dimensions disagree — set [embeddings].dimensions = {} in \
                     config.toml, then run `engramdb reindex --embeddings-only`.",
                    memory_id,
                    i,
                    chunk.len(),
                    self.dimensions,
                    chunk.len()
                );
            }
        }
        Ok(())
    }

    /// Replaces a memory's vectors and sets its `has_embedding` flag, in one
    /// transaction. No chunks deletes them.
    pub(crate) async fn upsert_chunks(
        &self,
        memory_id: &str,
        chunks: Vec<Vec<f32>>,
        embed_sha256: Option<&str>,
    ) -> Result<()> {
        self.upsert_chunks_batch(&[(
            memory_id.to_owned(),
            chunks,
            embed_sha256.map(str::to_owned),
        )])
        .await
    }

    /// The vectors half of [`Self::upsert_chunks`], without the flag (the
    /// caller writes the row right after). `chunks` must not be empty.
    pub(crate) async fn write_chunks(
        &self,
        memory_id: &str,
        chunks: Vec<Vec<f32>>,
        embed_sha256: Option<&str>,
    ) -> Result<()> {
        if chunks.is_empty() {
            bail!("write_chunks called with no chunks for memory '{memory_id}'");
        }
        self.check_widths(memory_id, &chunks)?;
        if !indexable(memory_id, "vectors") {
            return Ok(());
        }
        let value = vectors::encode(&chunks, self.dimensions, embed_sha256)?;
        let id = memory_id.to_owned();
        self.blocking(move |this| {
            this.write("lmdb write vectors", |txn, dbs| {
                this.check_stored_width(txn, dbs)?;
                dbs.vectors.put(txn, put_key(&id)?, &value)
            })
        })
        .await
    }

    /// [`Self::upsert_chunks`] for many memories, in one transaction.
    pub(crate) async fn upsert_chunks_batch(&self, entries: &[ChunkWrite]) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let mut values: Vec<(String, Option<Vec<u8>>)> = Vec::with_capacity(entries.len());
        for (id, chunks, digest) in entries {
            self.check_widths(id, chunks)?;
            if !indexable(id, "vectors") {
                continue;
            }
            let value = if chunks.is_empty() {
                None
            } else {
                Some(vectors::encode(chunks, self.dimensions, digest.as_deref())?)
            };
            values.push((id.clone(), value));
        }
        self.blocking(move |this| {
            this.write("lmdb upsert vectors", |txn, dbs| {
                this.check_stored_width(txn, dbs)?;
                for (id, value) in &values {
                    match value {
                        Some(value) => dbs.vectors.put(txn, put_key(id)?, value)?,
                        None => {
                            delete_id(dbs.vectors, txn, id)?;
                        }
                    }
                    set_flag(txn, dbs, id, value.is_some())?;
                }
                Ok(())
            })
        })
        .await
    }

    /// Refuses a vector write into a database set up for another width (the
    /// remedy is `clear_chunks`, which a re-embed runs first).
    fn check_stored_width(&self, txn: &RoTxn<'_>, dbs: Dbs) -> heed::Result<()> {
        let stored = stored_width(txn, dbs)?;
        match stored {
            Some(w) if w != self.dimensions => Err(heed::Error::Decoding(
                format!(
                    "the index holds {w}-dimension vectors and this write has {}: run \
                     `engramdb reindex --embeddings-only`",
                    self.dimensions
                )
                .into(),
            )),
            _ => Ok(()),
        }
    }

    #[cfg(test)]
    /// Sets one row's `has_embedding` flag (no row: nothing).
    pub(crate) async fn set_has_embedding(&self, memory_id: &str, value: bool) -> Result<()> {
        self.set_has_embedding_batch(&[memory_id.to_owned()], value)
            .await
    }

    #[cfg(test)]
    /// Sets many rows' `has_embedding` flags in one transaction.
    pub(crate) async fn set_has_embedding_batch(&self, ids: &[String], value: bool) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let ids = ids.to_vec();
        self.blocking(move |this| {
            this.write("lmdb set has_embedding", |txn, dbs| {
                for id in &ids {
                    set_flag(txn, dbs, id, value)?;
                }
                Ok(())
            })
        })
        .await
    }

    /// Every memory with vectors.
    pub(crate) async fn list_chunk_memory_ids(&self) -> Result<Vec<String>> {
        self.blocking(|this| {
            this.read("lmdb vector ids", Vec::new, |txn, dbs| {
                let mut ids = Vec::new();
                for item in dbs.vectors.lazily_decode_data().iter(txn)? {
                    let (key, _) = item?;
                    ids.push(key_str(key)?.to_owned());
                }
                Ok(ids)
            })
        })
        .await
    }

    /// Every memory's embed digest (`None`: vectors of unknown origin).
    pub(crate) async fn list_embed_digests(&self) -> Result<HashMap<String, Option<String>>> {
        self.blocking(|this| {
            this.read("lmdb embed digests", HashMap::new, |txn, dbs| {
                let mut out = HashMap::new();
                for item in dbs.vectors.iter(txn)? {
                    let (key, value) = item?;
                    let view = vectors::view(value).map_err(to_heed)?;
                    out.insert(key_str(key)?.to_owned(), view.header.embed_sha256);
                }
                Ok(out)
            })
        })
        .await
    }

    /// One memory's vectors, in chunk order (the values the int8 ones stand
    /// for); empty when it has none.
    pub(crate) async fn chunks_for_memory(&self, memory_id: &str) -> Result<Vec<Vec<f32>>> {
        Ok(self
            .chunks_for_memories(&[memory_id])
            .await?
            .remove(memory_id)
            .unwrap_or_default())
    }

    /// The vectors of many memories; a memory with none is absent.
    pub(crate) async fn chunks_for_memories(
        &self,
        memory_ids: &[&str],
    ) -> Result<HashMap<String, Vec<Vec<f32>>>> {
        let ids: Vec<String> = memory_ids.iter().map(|s| (*s).to_owned()).collect();
        self.blocking(move |this| {
            this.read("lmdb read vectors", HashMap::new, |txn, dbs| {
                let mut out = HashMap::new();
                for id in &ids {
                    if let Some(value) = get_id(dbs.vectors, txn, id)? {
                        let view = vectors::view(value).map_err(to_heed)?;
                        out.insert(id.clone(), view.chunks().map(|c| c.dequantize()).collect());
                    }
                }
                Ok(out)
            })
        })
        .await
    }

    /// Deletes a memory's vectors and clears its flag.
    pub(crate) async fn delete_chunks(&self, memory_id: &str) -> Result<()> {
        self.delete_chunks_batch(&[memory_id.to_owned()]).await
    }

    /// Deletes many memories' vectors and clears their flags, in one
    /// transaction.
    pub(crate) async fn delete_chunks_batch(&self, ids: &[String]) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let ids = ids.to_vec();
        self.blocking(move |this| {
            this.write("lmdb delete vectors", |txn, dbs| {
                for id in &ids {
                    delete_id(dbs.vectors, txn, id)?;
                    set_flag(txn, dbs, id, false)?;
                }
                Ok(())
            })
        })
        .await
    }

    /// Which of `ids` have vectors.
    pub(crate) async fn memory_ids_with_chunks(&self, ids: &[&str]) -> Result<HashSet<String>> {
        let ids: Vec<String> = ids.iter().map(|s| (*s).to_owned()).collect();
        self.blocking(move |this| {
            this.read("lmdb vector presence", HashSet::new, |txn, dbs| {
                let mut out = HashSet::new();
                for id in ids {
                    let Some(key) = id_key(&id) else { continue };
                    if dbs.vectors.lazily_decode_data().get(txn, key)?.is_some() {
                        out.insert(id);
                    }
                }
                Ok(out)
            })
        })
        .await
    }

    /// Whether `memory_id` has vectors.
    pub(crate) async fn has_chunks(&self, memory_id: &str) -> Result<bool> {
        Ok(!self.memory_ids_with_chunks(&[memory_id]).await?.is_empty())
    }

    /// Whether any memory has vectors.
    pub(crate) async fn has_any_chunks(&self) -> Result<bool> {
        self.blocking(|this| {
            this.read(
                "lmdb any vectors",
                || false,
                |txn, dbs| Ok(dbs.vectors.len(txn)? > 0),
            )
        })
        .await
    }

    /// The vector width the database is set up for; `None` before setup.
    pub(crate) async fn chunks_table_dimensions(&self) -> Result<Option<usize>> {
        self.blocking(|this| this.read("lmdb vector width", || None, stored_width))
            .await
    }

    /// Deletes every vector, clears every flag and sets the database up for
    /// this index's width (the remedy for a width change).
    pub(crate) async fn clear_chunks(&self) -> Result<()> {
        self.clear_chunks_keeping(&[]).await
    }

    /// [`Self::clear_chunks`], keeping the vectors and flags of `keep`.
    pub(crate) async fn clear_chunks_keeping(&self, keep: &[String]) -> Result<()> {
        let keep: HashSet<String> = keep.iter().cloned().collect();
        let width = u32::try_from(self.dimensions).context("vector width too large")?;
        self.blocking(move |this| {
            this.write("lmdb clear vectors", |txn, dbs| {
                if keep.is_empty() {
                    dbs.vectors.clear(txn)?;
                    dbs.meta.put(txn, VECTOR_DIMS_KEY, &width.to_be_bytes())?;
                } else {
                    let gone: Vec<Vec<u8>> = dbs
                        .vectors
                        .lazily_decode_data()
                        .iter(txn)?
                        .filter_map(|item| match item {
                            Ok((key, _)) => (!keep.contains(std::str::from_utf8(key).ok()?))
                                .then(|| Ok(key.to_vec())),
                            Err(e) => Some(Err(e)),
                        })
                        .collect::<heed::Result<_>>()?;
                    for key in gone {
                        dbs.vectors.delete(txn, &key)?;
                    }
                }
                let flagged: Vec<String> = {
                    let mut out = Vec::new();
                    for item in dbs.filter.iter(txn)? {
                        let (key, value) = item?;
                        let id = key_str(key)?;
                        if !keep.contains(id)
                            && decode_filter(value).map_err(to_heed)?.has_embedding
                        {
                            out.push(id.to_owned());
                        }
                    }
                    out
                };
                for id in &flagged {
                    set_flag(txn, dbs, id, false)?;
                }
                Ok(())
            })
        })
        .await
    }

    /// The memories nearest to `query`: the `5 × limit` nearest chunks (at
    /// most 65,536) folded into one score per memory, best first, cut at
    /// `limit`. `restrict_to` searches only those memories (`Some(&[])`
    /// finds nothing).
    pub(crate) async fn vector_search(
        &self,
        query: Vec<f32>,
        limit: usize,
        restrict_to: Option<&[String]>,
    ) -> Result<Vec<VectorMatch>> {
        if query.len() != self.dimensions {
            bail!(
                "Query vector dimension mismatch: expected {}, got {}",
                self.dimensions,
                query.len()
            );
        }
        if restrict_to.is_some_and(<[String]>::is_empty) {
            return Ok(Vec::new());
        }
        let k = limit.saturating_mul(5).min(MAX_CHUNK_FETCH);
        let restrict: Option<BTreeSet<String>> =
            restrict_to.map(|ids| ids.iter().cloned().collect());
        self.blocking(move |this| {
            let query = Query::new(&query);
            let nearest = match this.nearest_cached(&query, k, restrict.as_ref())? {
                Some(nearest) => nearest,
                None => this.nearest_cold(&query, k, restrict.as_ref())?,
            };
            let mut scores = HashMap::new();
            for (id, distance) in nearest {
                fold_chunk_score(&mut scores, id, distance);
            }
            let mut matches = rank_vector_matches(scores, usize::MAX);
            // Ties by id: a fixed order (the sort above keeps a hash map's).
            matches.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.id.cmp(&b.id))
            });
            matches.truncate(limit);
            Ok(matches)
        })
        .await
    }

    /// The search over the memory map, with no copy of the vectors.
    fn nearest_cold(
        &self,
        query: &Query,
        k: usize,
        restrict: Option<&BTreeSet<String>>,
    ) -> Result<Vec<(String, f32)>> {
        self.read("lmdb vector search", Vec::new, |txn, dbs| {
            let mut ids: Vec<String> = Vec::new();
            let mut top = TopK::new(k);
            let mut buf = Vec::with_capacity(self.dimensions);
            let mut visit = |id: &str, value: &[u8], top: &mut TopK| -> heed::Result<()> {
                let view = vectors::view(value).map_err(to_heed)?;
                if view.header.dims as usize != self.dimensions {
                    return Err(heed::Error::Decoding(
                        format!(
                            "memory {id} has {}-dimension vectors in a {}-dimension index",
                            view.header.dims, self.dimensions
                        )
                        .into(),
                    ));
                }
                let memory = u32::try_from(ids.len()).unwrap_or(u32::MAX);
                ids.push(id.to_owned());
                for (chunk, c) in (0u32..).zip(view.chunks()) {
                    c.int8_into(&mut buf);
                    let distance = query.distance(&buf, c.scale, c.norm2);
                    top.push(
                        Candidate {
                            distance,
                            memory,
                            chunk,
                        },
                        &ids,
                    );
                }
                Ok(())
            };
            match restrict {
                Some(set) => {
                    for id in set {
                        if let Some(value) = get_id(dbs.vectors, txn, id)? {
                            visit(id, value, &mut top)?;
                        }
                    }
                }
                None => {
                    for item in dbs.vectors.iter(txn)? {
                        let (key, value) = item?;
                        visit(key_str(key)?, value, &mut top)?;
                    }
                }
            }
            Ok(top
                .finish(&ids)
                .into_iter()
                .map(|c| (ids[c.memory as usize].clone(), c.distance))
                .collect())
        })
    }

    /// The search over [`crate::vector_cache`]'s resident copy, keyed by the
    /// environment and its generation; `None` when the cache is off or is
    /// being built elsewhere.
    fn nearest_cached(
        &self,
        query: &Query,
        k: usize,
        restrict: Option<&BTreeSet<String>>,
    ) -> Result<Option<Vec<(String, f32)>>> {
        use crate::vector_cache::Lookup;
        if !crate::vector_cache::enabled() {
            return Ok(None);
        }
        let Some(key) = cache_key(self.env.path(), "vectors") else {
            return Ok(None);
        };
        let generation = self.env.generation()?;
        let cached = match crate::vector_cache::get(&key, generation) {
            Lookup::Hit(cached) => cached,
            Lookup::Skip => return Ok(None),
            Lookup::Build(claim) => {
                let (generation, vectors) = self.load_resident()?;
                let cached = Arc::new(vectors);
                claim.finish(generation, cached.clone());
                cached
            }
        };
        // The key does not name the width: a handle opened for another
        // width (before `clear_chunks`) takes the cold path, which refuses
        // the mismatch, instead of a cached set of the old width.
        let all = cached;
        if all.dims() != query.values.len() {
            return Ok(None);
        }
        Ok(Some(all.nearest(query, k, restrict)))
    }

    fn load_resident(&self) -> Result<(u64, vectors::Resident)> {
        self.read(
            "lmdb load vectors",
            || (0, vectors::Resident::new(self.dimensions)),
            |txn, dbs| {
                let mut all = vectors::Resident::new(self.dimensions);
                for item in dbs.vectors.iter(txn)? {
                    let (key, value) = item?;
                    let view = vectors::view(value).map_err(to_heed)?;
                    all.push(key_str(key)?, &view).map_err(to_heed)?;
                }
                Ok((read_generation(txn, dbs.meta)?, all))
            },
        )
    }
}

/// The filtering projection of every row `filter` keeps.
fn scan_filtering(
    txn: &RoTxn<'_>,
    dbs: Dbs,
    filter: &IndexFilter,
    proj: FilterProjection,
) -> heed::Result<Vec<IndexForFiltering>> {
    let mut out = Vec::new();
    for item in dbs.filter.iter(txn)? {
        let (key, value) = item?;
        let row = decode_filter(value).map_err(to_heed)?;
        let entry = row.for_filtering(key_str(key)?, proj).map_err(to_heed)?;
        if filter.is_empty()
            || filter.matches(
                entry.type_,
                entry.epistemic,
                entry.criticality,
                entry.expires_at,
                entry.invalidated_at,
            )
        {
            out.push(entry);
        }
    }
    Ok(out)
}

/// The `memories` value of `key` (a row always has both halves).
fn rest_of(txn: &RoTxn<'_>, dbs: Dbs, key: &[u8]) -> heed::Result<rows::RestRow> {
    let value = dbs.memories.get(txn, key)?.ok_or_else(|| {
        heed::Error::Decoding(
            format!("row {} has no memories value", String::from_utf8_lossy(key)).into(),
        )
    })?;
    decode_rest(value).map_err(to_heed)
}

/// Inserts or replaces the row of `id`: its two values and its tag keys.
pub(super) fn put_row(
    txn: &mut RwTxn<'_>,
    dbs: Dbs,
    id: &str,
    (filter, rest): &(Vec<u8>, Vec<u8>),
    tags: &[String],
) -> heed::Result<()> {
    drop_tags(txn, dbs, id)?;
    dbs.filter.put(txn, put_key(id)?, filter)?;
    dbs.memories.put(txn, put_key(id)?, rest)?;
    for tag in tags {
        dbs.tags.put(txn, &tag_key(tag, id), &[])?;
    }
    Ok(())
}

/// Deletes the row of `id` and its tag keys.
pub(super) fn delete_row(txn: &mut RwTxn<'_>, dbs: Dbs, id: &str) -> heed::Result<()> {
    drop_tags(txn, dbs, id)?;
    delete_id(dbs.filter, txn, id)?;
    delete_id(dbs.memories, txn, id)?;
    Ok(())
}

/// The tags of a stored row; none for one that does not decode.
pub(super) fn tags_of(filter: &[u8]) -> Vec<String> {
    decode_filter(filter)
        .map(|row| row.tags)
        .unwrap_or_default()
}

/// Deletes the tag keys of the row `id` holds now.
fn drop_tags(txn: &mut RwTxn<'_>, dbs: Dbs, id: &str) -> heed::Result<()> {
    let Some(value) = get_id(dbs.filter, txn, id)? else {
        return Ok(());
    };
    let tags = match decode_filter(value) {
        Ok(row) => row.tags,
        Err(err) => {
            // A row that does not decode must not block every later write of
            // its id (LanceDB overwrote such a row): find its tag keys by
            // their id suffix instead.
            tracing::warn!("memory {id}'s index row does not decode ({err}); rewriting it");
            return drop_tags_by_scan(txn, dbs, id);
        }
    };
    for tag in tags {
        dbs.tags.delete(txn, &tag_key(&tag, id))?;
    }
    Ok(())
}

/// Deletes every `tags` key of `id` without the row: each key is
/// `u32 BE len`, the tag (or its 32-byte digest), then the id.
fn drop_tags_by_scan(txn: &mut RwTxn<'_>, dbs: Dbs, id: &str) -> heed::Result<()> {
    let mut stale = Vec::new();
    for item in dbs.tags.iter(txn)? {
        let (key, _) = item?;
        let Some(len) = key.get(..4).and_then(|b| <[u8; 4]>::try_from(b).ok()) else {
            continue;
        };
        let len = u32::from_be_bytes(len) as usize;
        let tag_bytes = if len > rows::MAX_KEYED_TAG_BYTES {
            32
        } else {
            len
        };
        if key.get(4 + tag_bytes..) == Some(id.as_bytes()) {
            stale.push(key.to_vec());
        }
    }
    for key in stale {
        dbs.tags.delete(txn, &key)?;
    }
    Ok(())
}

/// Sets one row's `has_embedding` flag, keeping the rest of the value.
fn set_flag(txn: &mut RwTxn<'_>, dbs: Dbs, id: &str, value: bool) -> heed::Result<()> {
    let Some(bytes) = get_id(dbs.filter, txn, id)?.map(<[u8]>::to_vec) else {
        return Ok(());
    };
    let mut row = match decode_filter(&bytes) {
        Ok(row) => row,
        Err(err) => {
            // Left for the next upsert of the row, which replaces it whole.
            tracing::warn!("memory {id}'s index row does not decode ({err}); flag not set");
            return Ok(());
        }
    };
    if row.has_embedding == value {
        return Ok(());
    }
    row.has_embedding = value;
    let encoded = super::codec::encode(&row)?;
    dbs.filter.put(txn, put_key(id)?, &encoded)
}

fn stored_width(txn: &RoTxn<'_>, dbs: Dbs) -> heed::Result<Option<usize>> {
    Ok(dbs
        .meta
        .get(txn, VECTOR_DIMS_KEY)?
        .and_then(|b| <[u8; 4]>::try_from(b).ok())
        .map(|b| u32::from_be_bytes(b) as usize))
}

/// The cache key of an environment's `what`: its folder and the folder's
/// identity (inode and birth time on Unix, birth time elsewhere: a store
/// deleted and created again at the same path starts its generation over).
/// `None` where the identity cannot be read (the caches are then not used).
fn cache_key(path: &Path, what: &str) -> Option<String> {
    let identity = super::env::folder_identity(path)?;
    Some(format!("{}#lmdb-{what}#{identity}", path.display()))
}

/// Parsed and checked vectors, not written yet.
pub(crate) struct VectorsImport {
    rows: Vec<(String, Vec<u8>)>,
    /// The LanceDB import stamp the backed-up index held, so a restored
    /// store does not import its `lancedb/` copy as if it had never been
    /// imported (that would bring back rows deleted since).
    lance_import: Option<String>,
}

/// The export header's key of the LanceDB import stamp.
const LANCE_IMPORT_META: &str = "lance_import";

/// One exported memory's vectors: its id (the key), then the value spelled
/// out ([`super::export::VectorJson`]).
#[derive(serde::Serialize, serde::Deserialize)]
struct VectorRecord {
    memory_id: String,
    #[serde(flatten)]
    vector: super::export::VectorJson,
}

/// The table name of the exported vectors.
pub(crate) const VECTORS_TABLE: &str = "vectors";

impl LmdbIndex {
    /// The `vectors` database (plan D14): a restore keeps every memory's
    /// vectors whose embed digest still matches, so it embeds nothing again.
    pub(crate) async fn export_vectors(&self) -> Result<super::export::TableExport> {
        self.blocking(|this| {
            let (lines, width, stamp) = this.env.read("lmdb vectors export", |txn, t| {
                let Some(dbs) = Dbs::of(t) else {
                    return Ok((Vec::new(), None, None));
                };
                let stamp = dbs
                    .meta
                    .get(txn, LANCE_IMPORT_KEY)?
                    .map(|b| String::from_utf8_lossy(b).into_owned());
                let width = dbs
                    .meta
                    .get(txn, VECTOR_DIMS_KEY)?
                    .and_then(|b| <[u8; 4]>::try_from(b).ok())
                    .map(|b| u32::from_be_bytes(b) as usize);
                let run = || -> Result<Vec<String>> {
                    let mut lines = Vec::new();
                    for item in dbs.vectors.iter(txn)? {
                        let (k, v) = item?;
                        let record = VectorRecord {
                            memory_id: key_str(k)?.to_owned(),
                            vector: super::export::VectorJson::of(v)?,
                        };
                        lines.push(super::export::checked_line(VECTORS_TABLE, &record)?);
                    }
                    Ok(lines)
                };
                run()
                    .map(|lines| (lines, width, stamp))
                    .map_err(|e| heed::Error::Decoding(format!("{e:#}").into()))
            })?;
            let mut export = super::export::TableExport::new(VECTORS_TABLE, INDEX.layout, lines);
            if let Some(w) = width {
                export.header.meta.insert("vector_dims".into(), w.into());
            }
            if let Some(stamp) = stamp {
                export
                    .header
                    .meta
                    .insert(LANCE_IMPORT_META.into(), stamp.into());
            }
            Ok(export)
        })
        .await
    }

    /// The vector width an export of [`Self::export_vectors`] was written at.
    pub(crate) fn export_width(export: &super::export::TableExport) -> Option<usize> {
        export
            .header
            .meta
            .get("vector_dims")
            .and_then(serde_json::Value::as_u64)
            .map(|w| w as usize)
    }

    #[cfg(test)]
    /// Writes exported vectors into this index, which must hold none. Every
    /// line is parsed first; one transaction writes them.
    pub(crate) async fn import_vectors(&self, export: super::export::TableExport) -> Result<usize> {
        let prepared = Self::prepare_vectors(export, self.dimensions)?;
        self.import_prepared_vectors(prepared).await
    }

    /// The parse and every check of [`Self::import_vectors`], writing
    /// nothing, for an index of `dims`-value vectors.
    pub(crate) fn prepare_vectors(
        export: super::export::TableExport,
        dims: usize,
    ) -> Result<VectorsImport> {
        if export.header.layout != INDEX.layout {
            anyhow::bail!(
                "{VECTORS_TABLE}: written at layout {}, this binary reads {}",
                export.header.layout,
                INDEX.layout
            );
        }
        let lance_import = export
            .header
            .meta
            .get(LANCE_IMPORT_META)
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned);
        let rows = super::export::parse_lines::<VectorRecord>(VECTORS_TABLE, &export.lines)?
            .into_iter()
            .map(|r| {
                if r.vector.dims as usize != dims {
                    anyhow::bail!(
                        "{VECTORS_TABLE}: memory {} has {}-value vectors, this index holds {dims}",
                        r.memory_id,
                        r.vector.dims
                    );
                }
                if id_key(&r.memory_id).is_none() {
                    anyhow::bail!(
                        "{VECTORS_TABLE}: memory id {:?} cannot be a key",
                        r.memory_id
                    );
                }
                Ok((r.memory_id.clone(), r.vector.bytes()?))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(VectorsImport { rows, lance_import })
    }

    /// Writes prepared vectors in one transaction, refused when the table
    /// already holds a row.
    pub(crate) async fn import_prepared_vectors(&self, prepared: VectorsImport) -> Result<usize> {
        let VectorsImport { rows, lance_import } = prepared;
        let n = rows.len();
        self.blocking(move |this| {
            this.write("lmdb vectors import", |txn, dbs| {
                if !dbs.vectors.is_empty(txn)? {
                    return Err(heed::Error::Decoding(
                        "the vectors table already holds rows; restore into an empty data directory"
                            .into(),
                    ));
                }
                for (id, value) in &rows {
                    dbs.vectors.put(txn, put_key(id)?, value)?;
                }
                if let Some(stamp) = &lance_import {
                    dbs.meta.put(txn, LANCE_IMPORT_KEY, stamp.as_bytes())?;
                }
                Ok(())
            })
        })
        .await?;
        Ok(n)
    }
}
