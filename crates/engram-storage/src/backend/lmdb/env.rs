//! The environment registry and the transaction helpers.
//!
//! **One open environment per folder per process.** heed's open is `unsafe`
//! because two memory maps of one file in one process, or a map whose file is
//! changed behind LMDB's locks, is undefined behaviour; heed itself refuses a
//! second open of a path (`EnvAlreadyOpened`). [`REGISTRY`] is the only code
//! that opens an environment: it hands every caller a shared handle to the one
//! open copy, and the copy closes when the last handle is dropped.
//!
//! **Every transaction runs under [`Shared::gate`]**, a read guard per
//! transaction. Growing the map (`MDB_MAP_FULL`) or adopting a size another
//! process set (`MDB_MAP_RESIZED`) takes the write guard, because LMDB allows
//! a resize only while this process has no transaction open. So a closure
//! given to [`LmdbEnv::read`] or [`LmdbEnv::write`] must never call either of
//! them again (the second read guard can wait behind a resize that waits on
//! the first: a deadlock), and transactions stay short.
//!
//! **What an open does** (writable): refuses a network file system; creates
//! `db/` and `db/<env>/` owner-only; opens through the registry; clears stale
//! reader slots (a killed reader keeps its slot, which stops page reuse and,
//! after 126 kills in the benchmark, refused every new reader); creates the
//! tables; checks the layout version: stamps a new environment, clears a
//! behind derived one, migrates a behind kept one, refuses a newer one and
//! never writes a lower number over it. A read-only open creates nothing: no
//! folder, no table, no stamp (LMDB itself may create `lock.mdb` beside an
//! existing `data.mdb`); a missing environment is `None`, so the caller reads
//! it as empty.
//!
//! **The generation counter** (`meta`, key `generation`) is incremented inside
//! every write transaction, so a reader in any process sees that something
//! changed; the row and vector caches key on it (with the path and inode), as
//! they key on the LanceDB table version today.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, PoisonError, RwLock, Weak};
use std::time::Duration;

use heed::types::Bytes;
use heed::{CommitOrAbort, Database, EnvOpenOptions, MdbError, WithoutTls};

use super::spec::{EnvClass, EnvSpec, Step, META};
use crate::error::{Result, StorageError};

/// A table handle: raw byte keys and values (values go through
/// [`super::codec`]).
pub(crate) type Db = Database<'static, Bytes, Bytes>;

/// Named databases an environment may hold (`MDB_maxdbs`).
pub(crate) const MAX_DBS: u32 = 16;

/// Reader slots (`MDB_maxreaders`). LMDB's default is 126; a read transaction
/// holds one slot for its life, and the server runs reads on the blocking pool
/// (up to 512 threads), so the table is larger. Each slot is 64 bytes of
/// `lock.mdb`.
pub(crate) const MAX_READERS: u32 = 1024;

/// The map an environment starts with (D11): address space, not disk. LMDB
/// grows the file as pages are written on every platform (mdb.master maps a
/// Windows file with `SEC_RESERVE`; `a_new_environment_takes_little_disk`
/// checks it).
pub(crate) const START_MAP_SIZE: usize = 1 << 30;

/// The largest map a growth makes: 1 TiB of address space.
const MAX_MAP_SIZE: usize = match 1usize.checked_shl(40) {
    Some(size) => size,
    None => usize::MAX / 2 + 1,
};

/// Growths one write may take before it gives up (1 GiB doubled ten times is
/// 1 TiB).
const MAX_GROWTHS: u32 = 12;

/// How long an open waits for this process's previous copy of the environment
/// to finish closing.
const CLOSE_WAIT: Duration = Duration::from_secs(5);

pub(super) const LAYOUT_KEY: &[u8] = b"layout";
/// In an environment folder: every process that has the environment open
/// holds a shared lock on this file; compaction takes it exclusively.
pub(super) const OPEN_LOCK: &str = "open.lock";
/// In an environment folder: maintenance found a quarter of the file free,
/// so the next writable open that finds no other process holding the
/// environment compacts it ([`compact_alone`]).
pub(super) const COMPACT_WANTED: &str = "compact.wanted";
/// Below this file size a free quarter is not worth a copy.
/// Whether this process may compact at an open ([`allow_compaction`]).
static COMPACTION_ALLOWED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Lets this process run [`compact_alone`] at a writable open. Tests and the
/// CLI's ordinary commands turn it on; hooks, the daemon and the server
/// leave it off, since the copy runs under the registry lock and so delays
/// every other open in the process.
pub(crate) fn allow_compaction() {
    COMPACTION_ALLOWED.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// How long an open waits for another process's compaction to finish.
const OPEN_LOCK_WAIT: Duration = Duration::from_secs(60);

pub(super) const COMPACT_MIN_FILE: u64 = 4 << 20;
const GENERATION_KEY: &[u8] = b"generation";
/// Set in a derived environment's meta by the transaction that clears it,
/// and deleted by the caller once it has rebuilt the environment: a rebuild
/// cut short (a hook killed by its timeout) is still owed on the next open,
/// in any process.
pub(super) const REBUILD_PENDING_KEY: &[u8] = b"rebuild_pending";

/// What a writable open found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Opened {
    /// The environment was there, at this binary's layout (or this process had
    /// already opened it).
    Existing,
    /// The environment was new: tables created, layout stamped.
    Created,
    /// A derived environment at an older layout with no step to keep it (an
    /// unreadable layout, or a [`Step::Rebuild`]): every table was cleared,
    /// the rebuild recorded and the layout stamped. The caller rebuilds it
    /// (reindex).
    Cleared { from: u32 },
    /// An environment at an older layout: its [`Step::Rewrite`]s ran (a
    /// derived one's may still have recorded a rebuild).
    Migrated { from: u32 },
}

/// A layout this binary cannot use. Carried as the source of a
/// [`StorageError::Index`], so a caller finds it with [`layout_error`].
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub(crate) enum LayoutError {
    #[error(
        "the {env} environment has layout {found}, newer than this binary's {supported}; \
         it is left as it is"
    )]
    Ahead {
        env: &'static str,
        found: u32,
        supported: u32,
    },
    #[error(
        "the {env} environment has layout {found}, older than this binary's {current}; \
         a writable open updates it"
    )]
    Behind {
        env: &'static str,
        found: u32,
        current: u32,
    },
    #[error("the {env} environment's layout version is unreadable")]
    Unreadable { env: &'static str },
}

/// An environment whose file is damaged (a bad block, a partial copy, a disk
/// that lies about flushes). Carried as the source of a
/// [`StorageError::Index`]; [`StorageError::is_index_damaged`] finds one of a
/// derived environment, which `reindex` moves aside and builds again
/// (LM-2). A kept one is never touched: only the user can say that its rows
/// may go.
#[derive(Debug, thiserror::Error)]
#[error("{} is damaged ({cause}). {}", file.display(), self.remedy())]
pub(crate) struct DamagedEnv {
    file: PathBuf,
    env: &'static str,
    pub(crate) class: EnvClass,
    cause: String,
    /// Which file it was ([`folder_identity`]): another process may have
    /// replaced it since.
    identity: Option<String>,
}

impl DamagedEnv {
    fn remedy(&self) -> &'static str {
        match (self.class, self.env) {
            (EnvClass::Derived, _) => {
                "It holds only what the memory files hold, and the vectors made from them. Run \
                 `engramdb reindex` in the project (`engramdb reindex --global` for the global \
                 store): it moves the file aside and builds the index again"
            }
            (EnvClass::Kept, "conversations") => {
                "It holds the curated conversation summaries, which are nowhere else, so \
                 engramdb leaves it alone. Restore it from a backup, or move the file away and \
                 run `engramdb reindex --archive-only`: that indexes the stored transcripts \
                 again, without the summaries"
            }
            (EnvClass::Kept, _) => {
                "It holds usage counts and hook and tool statistics, which are nowhere else, so \
                 engramdb leaves it alone. Restore it from a backup, or move the file away to \
                 start them again from zero"
            }
        }
    }
}

/// The [`StorageError`] of a failed LMDB call on the environment at `dir`:
/// damage names the file and the way out, and a reader-slot refusal its
/// cause.
fn env_error(
    op: &'static str,
    spec: &'static EnvSpec,
    dir: &Path,
    err: heed::Error,
) -> StorageError {
    let damaged = match &err {
        // Not `VersionMismatch`: that can be a newer LMDB's good file.
        heed::Error::Mdb(MdbError::Invalid | MdbError::Corrupted | MdbError::PageNotFound) => true,
        heed::Error::Decoding(source) => source.is::<super::file_length::CutShort>(),
        _ => false,
    };
    if damaged {
        return StorageError::index(op)(DamagedEnv {
            file: dir.join("data.mdb"),
            env: spec.dir,
            class: spec.class,
            cause: err.to_string(),
            identity: folder_identity(dir),
        });
    }
    #[cfg(unix)]
    if let heed::Error::Io(io) = &err {
        // A reader marks its slot with a lock at the offset of its PID
        // (`mdb_reader_pid`). The only other holder of that lock is a
        // process with the same PID in another PID namespace (LM-6).
        if io.raw_os_error() == Some(libc::EAGAIN) {
            return StorageError::index(op)(anyhow::Error::new(err).context(format!(
                "another process with this one's process id ({}) has {} open, which happens \
                 when two containers share one data volume; run the command inside the \
                 container that is already running (`docker exec`)",
                std::process::id(),
                dir.display()
            )));
        }
    }
    StorageError::index(op)(err)
}

#[cfg(test)]
/// The [`LayoutError`] behind a failed open, if that is why it failed.
pub(crate) fn layout_error(err: &StorageError) -> Option<&LayoutError> {
    match err {
        StorageError::Index { source, .. } => source.downcast_ref::<LayoutError>(),
        _ => None,
    }
}

/// The open tables of one environment.
#[derive(Debug)]
pub(crate) struct Tables {
    spec: &'static EnvSpec,
    meta: Option<Db>,
    dbs: Box<[Option<Db>]>,
}

impl Tables {
    fn empty(spec: &'static EnvSpec) -> Tables {
        Tables {
            spec,
            meta: None,
            dbs: vec![None; spec.tables.len()].into_boxed_slice(),
        }
    }

    /// `table`, or `None` when it does not exist (only on a read-only handle
    /// of an environment no writer has set up yet: read it as empty). A name
    /// that is not in the spec panics.
    pub(crate) fn get(&self, table: &str) -> Option<Db> {
        self.dbs[self.spec.position(table)]
    }

    /// The `meta` table.
    pub(crate) fn meta(&self) -> Option<Db> {
        self.meta
    }

    fn complete(&self) -> bool {
        self.meta.is_some() && self.dbs.iter().all(Option::is_some)
    }

    #[allow(dead_code)] // no layout step uses it yet; the first derived one will
    /// For a derived environment's [`Step::Rewrite`]: clears `tables` and
    /// records the rebuild the store then owes, in the migration's
    /// transaction. The tables it does not name are kept.
    pub(crate) fn clear_for_rebuild(
        &self,
        wtxn: &mut heed::RwTxn<'_>,
        tables: &[&str],
    ) -> heed::Result<()> {
        assert_eq!(self.spec.class, EnvClass::Derived, "{}", self.spec.dir);
        for table in tables {
            // `get` panics on a name that is not in the spec; a table that
            // is not created yet has nothing to clear.
            if let Some(db) = self.get(table) {
                db.clear(wtxn)?;
            }
        }
        let meta = self
            .meta
            .expect("a migration runs with every table created");
        meta.put(wtxn, REBUILD_PENDING_KEY, &[])
    }
}

/// The most tables an [`EnvSpec`] may list: a setup transaction opens them
/// into a fixed array, which heed makes `'static` on commit.
pub(crate) const MAX_TABLES: usize = 8;

/// The databases a setup transaction opens: `meta`, then the tables in spec
/// order (the rest of the array stays `None`).
type SetupDbs<'e> = (
    Option<Database<'e, Bytes, Bytes>>,
    [Option<Database<'e, Bytes, Bytes>>; MAX_TABLES],
);

/// Settings of an open; [`EnvOptions::default`] everywhere but in tests.
#[derive(Clone, Copy)]
pub(crate) struct EnvOptions {
    /// The smallest map the environment gets (a bigger stored one is kept).
    pub map_size: usize,
    /// Names the network file system `path` is on, if any (a writable open
    /// refuses one).
    pub network_check: fn(&Path) -> Option<&'static str>,
    /// An environment this open creates is owed a rebuild: the mark is
    /// written in the transaction that stamps the layout, so an open killed
    /// after creating it still leaves the rebuild owed.
    pub owes_rebuild_if_created: bool,
}

impl Default for EnvOptions {
    fn default() -> Self {
        EnvOptions {
            map_size: START_MAP_SIZE,
            network_check: crate::volume::network_filesystem,
            owes_rebuild_if_created: false,
        }
    }
}

/// One open environment, shared by every handle in the process.
pub(super) struct Shared {
    /// The registry key: the environment folder, canonical.
    key: PathBuf,
    spec: &'static EnvSpec,
    env: heed::Env<WithoutTls>,
    /// Read guard: one transaction. Write guard: a resize. See the module
    /// docs.
    gate: RwLock<()>,
    tables: RwLock<Arc<Tables>>,
    /// The writable setup ran in this process (tables created, layout
    /// checked). A mutex, so two writable opens in one process set up once.
    prepared: Mutex<bool>,
    /// The folder's identity when it was opened ([`folder_identity`]).
    identity: Option<String>,
    /// A shared lock on [`OPEN_LOCK`], held while this process has the
    /// environment open, so [`compact_alone`] can tell no other process
    /// maps it. `None` for a read-only open of a folder without the file.
    _open_lock: Option<std::fs::File>,
}

/// A folder's identity: inode and birth time on Unix, birth time elsewhere
/// (std has no inode on Windows). A folder deleted and created again at the
/// same path has another one. `None` when it cannot be read.
pub(super) fn folder_identity(path: &Path) -> Option<String> {
    let meta = std::fs::metadata(path).ok()?;
    let born = meta
        .created()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos());
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        // The data file's inode too: a file system with no birth time can
        // hand a freed folder inode to the next `mkdir`, rarely both.
        let data = std::fs::metadata(path.join("data.mdb"))
            .map(|m| m.ino())
            .unwrap_or(0);
        Some(format!(
            "{}.{}.{}.{}",
            meta.dev(),
            meta.ino(),
            data,
            born.unwrap_or(0)
        ))
    }
    #[cfg(not(unix))]
    {
        born.map(|b| b.to_string())
    }
}

/// Environment folders whose every transaction fails (test fixtures: an
/// index that breaks under an open handle, as a deleted LanceDB folder did).
#[cfg(any(test, feature = "test-support"))]
static BROKEN: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

/// Makes every later transaction on the environment at `dir` fail, in this
/// process, open handles included.
#[cfg(any(test, feature = "test-support"))]
pub(crate) fn break_for_test(dir: &Path) {
    let key = dir
        .canonicalize()
        .unwrap_or_else(|e| panic!("break_for_test: {}: {e}", dir.display()));
    BROKEN
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(key);
}

impl Shared {
    #[cfg(any(test, feature = "test-support"))]
    fn check_not_broken(&self, op: &'static str) -> Result<()> {
        let broken = BROKEN.lock().unwrap_or_else(PoisonError::into_inner);
        if broken.iter().any(|k| k == &self.key) {
            return Err(StorageError::index(op)(anyhow::anyhow!(
                "{} is broken (test fixture)",
                self.key.display()
            )));
        }
        Ok(())
    }

    /// Whether the folder this environment was opened in was deleted (or
    /// deleted and created again) since: its handles then read and write a
    /// file no path names any more.
    fn replaced(&self) -> bool {
        match &self.identity {
            Some(id) => folder_identity(&self.key).as_ref() != Some(id),
            None => !self.key.is_dir(),
        }
    }
}

static REGISTRY: LazyLock<Mutex<HashMap<PathBuf, Weak<Shared>>>> = LazyLock::new(Default::default);

impl Drop for Shared {
    fn drop(&mut self) {
        let mut map = REGISTRY.lock().unwrap_or_else(PoisonError::into_inner);
        if map
            .get(&self.key)
            .is_some_and(|weak| std::ptr::eq(weak.as_ptr(), self))
        {
            map.remove(&self.key);
        }
        // `self.env` closes after this body, outside the registry lock; an
        // open that finds heed still holding the path waits for that close.
    }
}

/// A transaction attempt that ends without a retry.
enum Halt {
    /// The caller's closure (or a migration) failed: return its error.
    Fail(heed::Error),
    /// The layout check refused.
    Layout(LayoutError),
}

/// One attempt of [`Shared::run`]: an outer error is LMDB's and may be
/// retried (map full, map resized by another process, reader table full); an
/// inner one ends the operation.
type Attempt<R> = heed::Result<std::result::Result<R, Halt>>;

/// A closure's error: `MDB_MAP_FULL` is retried after the map grows, anything
/// else ends the operation.
fn halt_unless_map_full<R>(err: heed::Error) -> Attempt<R> {
    match err {
        err @ heed::Error::Mdb(MdbError::MapFull) => Err(err),
        err => Ok(Err(Halt::Fail(err))),
    }
}

impl Shared {
    fn tables(&self) -> Arc<Tables> {
        self.tables
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Stores `tables`, keeping every handle already known: a slow
    /// read-only refresh that opened fewer tables must not undo a writable
    /// setup that finished meanwhile. A name's handle never changes, so
    /// keeping the old one is always right.
    fn set_tables(&self, mut tables: Tables) {
        let mut slot = self.tables.write().unwrap_or_else(PoisonError::into_inner);
        tables.meta = tables.meta.or(slot.meta);
        for (new, old) in tables.dbs.iter_mut().zip(slot.dbs.iter()) {
            *new = new.or(*old);
        }
        *slot = Arc::new(tables);
    }

    /// Runs `attempt` under a read guard, retrying what a retry can fix:
    /// `MDB_MAP_FULL` (grow the map), `MDB_MAP_RESIZED` (adopt the size
    /// another process set) and `MDB_READERS_FULL` (clear stale slots, once).
    fn run<R>(
        &self,
        op: &'static str,
        mut attempt: impl FnMut(&heed::Env<WithoutTls>) -> Attempt<R>,
    ) -> Result<R> {
        let failed = |err: heed::Error| env_error(op, self.spec, &self.key, err);
        let mut growths = 0;
        let mut adoptions = 0;
        let mut cleared = false;
        loop {
            let result = {
                let _txn = self.gate.read().unwrap_or_else(PoisonError::into_inner);
                attempt(&self.env)
            };
            let err = match result {
                Ok(Ok(value)) => return Ok(value),
                Ok(Err(Halt::Fail(err))) => return Err(failed(err)),
                Ok(Err(Halt::Layout(err))) => return Err(StorageError::index(op)(err)),
                Err(err) => err,
            };
            match err {
                heed::Error::Mdb(MdbError::MapFull) if growths < MAX_GROWTHS => {
                    growths += 1;
                    self.grow().map_err(failed)?;
                }
                heed::Error::Mdb(MdbError::MapResized) if adoptions < 3 => {
                    adoptions += 1;
                    self.adopt_map_size().map_err(failed)?;
                }
                heed::Error::Mdb(MdbError::ReadersFull) if !cleared => {
                    cleared = true;
                    self.env
                        .clear_stale_readers()
                        .map_err(StorageError::index(op))?;
                }
                err => return Err(failed(err)),
            }
        }
    }

    /// Doubles the map, unless another process already made it bigger than
    /// ours (then adopts that).
    fn grow(&self) -> heed::Result<()> {
        let _resize = self.gate.write().unwrap_or_else(PoisonError::into_inner);
        let current = self.env.info().map_size;
        // SAFETY: the gate's write guard is held, and every transaction of this
        // process is begun and ended under a read guard, so none is open: the
        // condition `mdb_env_set_mapsize` sets for an open environment. Zero
        // adopts the size the file records (at least its used pages).
        unsafe { self.env.resize(0)? };
        if self.env.info().map_size > current {
            return Ok(());
        }
        let next = current.saturating_mul(2).min(MAX_MAP_SIZE);
        if next <= current {
            return Err(heed::Error::Mdb(MdbError::MapFull));
        }
        // SAFETY: as above. `current` is a multiple of the page size (every
        // size we set is a power-of-two multiple of 1 GiB, or one LMDB
        // recorded), so its double is too; heed checks it anyway.
        unsafe { self.env.resize(next) }
    }

    /// `MDB_MAP_RESIZED`: another process grew the map past ours.
    fn adopt_map_size(&self) -> heed::Result<()> {
        let _resize = self.gate.write().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: as in `grow`; zero adopts the recorded size.
        unsafe { self.env.resize(0) }
    }

    /// The layout `meta` records, if any.
    fn stored_layout(
        &self,
        txn: &heed::RoTxn<'_>,
        meta: Database<'_, Bytes, Bytes>,
    ) -> heed::Result<std::result::Result<Option<u32>, LayoutError>> {
        Ok(match meta.get(txn, LAYOUT_KEY)? {
            None => Ok(None),
            Some(bytes) => match <[u8; 4]>::try_from(bytes) {
                Ok(b) => Ok(Some(u32::from_be_bytes(b))),
                Err(_) => Err(LayoutError::Unreadable { env: self.spec.dir }),
            },
        })
    }

    /// Refuses a layout this binary cannot read; `writable` accepts a behind
    /// one, which the setup then updates.
    fn check_layout(&self, found: u32, writable: bool) -> std::result::Result<(), LayoutError> {
        let spec = self.spec;
        if found > spec.layout {
            Err(LayoutError::Ahead {
                env: spec.dir,
                found,
                supported: spec.layout,
            })
        } else if found < spec.layout && !writable {
            Err(LayoutError::Behind {
                env: spec.dir,
                found,
                current: spec.layout,
            })
        } else {
            Ok(())
        }
    }

    /// Opens the tables that exist, in a read transaction; checks the layout
    /// when `meta` exists (`writable`: a behind one is accepted, the setup
    /// updates it). Creates nothing.
    fn open_existing_tables(&self, writable: bool) -> Result<()> {
        let (meta, dbs) = self.run("lmdb open", |env| {
            let rtxn = env.read_txn()?;
            let opened = env.open_databases_and_commit(rtxn, |dbo, rtxn| {
                let meta = dbo.open_database::<Bytes, Bytes>(rtxn, Some(META))?;
                if let Some(meta) = meta {
                    let checked = self
                        .stored_layout(rtxn, meta)?
                        .and_then(|found| match found {
                            Some(found) => self.check_layout(found, writable),
                            None => Ok(()),
                        });
                    if let Err(err) = checked {
                        return Ok(CommitOrAbort::Abort(err));
                    }
                }
                let mut dbs: [Option<Database<'_, Bytes, Bytes>>; MAX_TABLES] = [None; MAX_TABLES];
                for (slot, table) in dbs.iter_mut().zip(self.spec.tables) {
                    *slot = dbo.open_database::<Bytes, Bytes>(rtxn, Some(table))?;
                }
                let setup: SetupDbs<'_> = (meta, dbs);
                Ok::<_, heed::Error>(CommitOrAbort::Commit(setup))
            })?;
            Ok(match opened {
                CommitOrAbort::Commit(dbs) => Ok(dbs),
                CommitOrAbort::Abort(err) => Err(Halt::Layout(err)),
            })
        })?;
        self.set_tables(self.tables_from(meta, &dbs));
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn store_empty_tables_for_test(&self) {
        self.set_tables(Tables::empty(self.spec));
    }

    fn tables_from(&self, meta: Option<Db>, dbs: &[Option<Db>; MAX_TABLES]) -> Tables {
        Tables {
            spec: self.spec,
            meta,
            dbs: dbs[..self.spec.tables.len()].into(),
        }
    }

    /// The writable setup: check, create, then stamp / clear / migrate. Once
    /// per process.
    fn prepare_writable(&self, owes_rebuild_if_created: bool) -> Result<Opened> {
        let mut prepared = self.prepared.lock().unwrap_or_else(PoisonError::into_inner);
        if *prepared {
            return Ok(Opened::Existing);
        }
        // 1. Refuse a newer layout before creating anything in it (a newer
        //    layout may have dropped a table this binary would add back).
        self.open_existing_tables(true)?;
        // 2. Create meta and every table.
        let (meta, dbs) = self.run("lmdb open", |env| {
            let wtxn = env.write_txn()?;
            let created = env.create_databases_and_commit(wtxn, |dbo, wtxn| {
                // Check again inside this transaction: a newer binary may have
                // stamped a higher layout since step 1.
                if let Some(meta) = dbo.open_database::<Bytes, Bytes>(wtxn, Some(META))? {
                    let checked = self
                        .stored_layout(wtxn, meta)?
                        .and_then(|found| match found {
                            Some(found) => self.check_layout(found, true),
                            None => Ok(()),
                        });
                    if let Err(err) = checked {
                        return Ok(CommitOrAbort::Abort(err));
                    }
                }
                let meta = Some(dbo.create_database::<Bytes, Bytes>(wtxn, Some(META))?);
                let mut dbs: [Option<Database<'_, Bytes, Bytes>>; MAX_TABLES] = [None; MAX_TABLES];
                for (slot, table) in dbs.iter_mut().zip(self.spec.tables) {
                    *slot = Some(dbo.create_database::<Bytes, Bytes>(wtxn, Some(table))?);
                }
                let setup: SetupDbs<'_> = (meta, dbs);
                Ok::<_, heed::Error>(CommitOrAbort::Commit(setup))
            })?;
            Ok(match created {
                CommitOrAbort::Commit(dbs) => Ok(dbs),
                CommitOrAbort::Abort(err) => Err(Halt::Layout(err)),
            })
        })?;
        let tables = self.tables_from(meta, &dbs);
        let meta = tables.meta.expect("created above");
        // 3. Stamp, clear or migrate, in one write transaction; the layout is
        //    read again inside it, so two processes setting up at once agree.
        let opened = self.run("lmdb open", |env| {
            let mut wtxn = env.write_txn()?;
            let found = match self.stored_layout(&wtxn, meta)? {
                Ok(found) => found,
                Err(err) => return Ok(Err(Halt::Layout(err))),
            };
            let opened = match found {
                Some(found) if found == self.spec.layout => return Ok(Ok(Opened::Existing)),
                Some(found) => {
                    if let Err(err) = self.check_layout(found, true) {
                        return Ok(Err(Halt::Layout(err)));
                    }
                    // Layouts start at 1: a recorded 0 is not one this code
                    // wrote. With no rewrite for every step, a derived
                    // environment is cleared and a kept one refused.
                    let missing = (self.spec.layout - found) as usize;
                    let steps = (found as usize)
                        .checked_sub(1)
                        .and_then(|first| self.spec.migrations.get(first..))
                        .filter(|steps| {
                            steps.len() == missing
                                && steps.iter().all(|s| matches!(s, Step::Rewrite(_)))
                        });
                    let clear = |wtxn: &mut heed::RwTxn<'_>| -> heed::Result<Opened> {
                        for db in tables.dbs.iter().flatten() {
                            db.clear(wtxn)?;
                        }
                        meta.put(wtxn, REBUILD_PENDING_KEY, &[])?;
                        Ok(Opened::Cleared { from: found })
                    };
                    match (steps, self.spec.class) {
                        (Some(steps), class) => {
                            let mut failed = None;
                            for step in steps {
                                let Step::Rewrite(migrate) = step else {
                                    unreachable!("filtered above")
                                };
                                if let Err(err) = migrate(&mut wtxn, &tables) {
                                    failed = Some(err);
                                    break;
                                }
                            }
                            match failed {
                                None => Opened::Migrated { from: found },
                                Some(err @ heed::Error::Mdb(MdbError::MapFull)) => return Err(err),
                                // A derived environment whose rewrite fails
                                // (a record it cannot decode) is rebuilt
                                // from the files instead: refusing would
                                // refuse every writable open, for good.
                                Some(err) if class == EnvClass::Derived => {
                                    tracing::warn!(
                                        "the {} environment's layout {found} could not be \
                                         rewritten ({err}); clearing it for a rebuild",
                                        self.spec.dir
                                    );
                                    drop(wtxn);
                                    wtxn = env.write_txn()?;
                                    clear(&mut wtxn)?
                                }
                                Some(err) => return Ok(Err(Halt::Fail(err))),
                            }
                        }
                        (None, EnvClass::Derived) => clear(&mut wtxn)?,
                        (None, EnvClass::Kept) => {
                            return Ok(Err(Halt::Layout(LayoutError::Unreadable {
                                env: self.spec.dir,
                            })));
                        }
                    }
                }
                None => {
                    if owes_rebuild_if_created {
                        meta.put(&mut wtxn, REBUILD_PENDING_KEY, &[])?;
                    }
                    Opened::Created
                }
            };
            meta.put(&mut wtxn, LAYOUT_KEY, &self.spec.layout.to_be_bytes())?;
            bump_generation(&mut wtxn, meta)?;
            wtxn.commit()?;
            Ok(Ok(opened))
        })?;
        self.set_tables(tables);
        *prepared = true;
        Ok(opened)
    }
}

fn bump_generation(wtxn: &mut heed::RwTxn<'_>, meta: Db) -> heed::Result<()> {
    let next = read_generation(wtxn, meta)?.wrapping_add(1);
    meta.put(wtxn, GENERATION_KEY, &next.to_be_bytes())
}

pub(crate) fn read_generation(txn: &heed::RoTxn<'_>, meta: Db) -> heed::Result<u64> {
    Ok(match meta.get(txn, GENERATION_KEY)? {
        Some(bytes) => <[u8; 8]>::try_from(bytes).map_or(0, u64::from_be_bytes),
        None => 0,
    })
}

/// Refuses a `db/` folder on a network file system (Unix only: the check
/// names none on Windows, so an SMB share is not refused there).
fn refuse_network_fs(db_dir: &Path, options: &EnvOptions) -> Result<()> {
    match (options.network_check)(db_dir) {
        Some(fs) => Err(StorageError::index("lmdb open")(anyhow::anyhow!(
            "{} is on a network file system ({fs}); the store needs a local disk, \
             because LMDB's locks do not work across machines",
            db_dir.display()
        ))),
        None => Ok(()),
    }
}

/// The registry's open: the one `unsafe` open of an LMDB environment.
fn open_env(path: &Path, options: &EnvOptions) -> heed::Result<heed::Env<WithoutTls>> {
    let mut open = EnvOpenOptions::new().read_txn_without_tls();
    open.map_size(options.map_size)
        .max_dbs(MAX_DBS)
        .max_readers(MAX_READERS);
    // SAFETY: heed's contract for `open`. (1) Only `acquire` calls this, under
    // the registry lock, for a path no live handle of this process has open,
    // so this process maps the file once. (2) Nothing in this code base writes
    // `data.mdb` or `lock.mdb` other than through LMDB, and LMDB's own locks
    // order the other processes; the one exception, `compact_alone`, replaces
    // them only while it holds `OPEN_LOCK` exclusively, so no process (this
    // one included) has them mapped. (3) Every open refuses a network file (on Unix; Windows names none)
    // system, where those locks do not hold. (4) No `NO_LOCK` or other unsafe
    // flag is set: full sync, LMDB's lock file.
    let env = unsafe { open.open(path)? };
    // SAFETY: the environment was opened above and no transaction exists yet.
    // Zero adopts the size the file records, so a map another process grew is
    // kept; then never less than `map_size`.
    unsafe { env.resize(0)? };
    if env.info().map_size < options.map_size {
        // SAFETY: as above.
        unsafe { env.resize(options.map_size)? };
    }
    // Only the meta pages have been read so far, and the open refuses a file
    // without them. No transaction may read the map of a file that lacks
    // pages it uses. (Both calls below read the meta page alone.)
    super::file_length::check(
        &path.join("data.mdb"),
        env.info().last_page_number as u64,
        u64::from(env.unnamed_database_stat().page_size),
    )?;
    Ok(env)
}

/// The shared copy of the environment at `dir`, opening it if this process
/// has none.
fn acquire(
    dir: &Path,
    spec: &'static EnvSpec,
    options: &EnvOptions,
    writable: bool,
) -> Result<Arc<Shared>> {
    assert!(
        spec.tables.len() <= MAX_TABLES,
        "the {} environment lists more than {MAX_TABLES} tables",
        spec.dir
    );
    let key = dir.canonicalize()?;
    let deadline = std::time::Instant::now() + CLOSE_WAIT;
    let open_deadline = std::time::Instant::now() + OPEN_LOCK_WAIT;
    let mut evicted = false;
    loop {
        let mut map = REGISTRY.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(shared) = map.get(&key).and_then(Weak::upgrade) {
            drop(map);
            if shared.replaced() {
                // heed allows one open per path, so the new folder can be
                // opened only after every handle on the old one is gone. The
                // process's own caches let theirs go first; a handle someone
                // else still holds refuses the open.
                drop(shared);
                if !evicted {
                    evicted = true;
                    super::telemetry_api::evict_replaced();
                    continue;
                }
                // A call in flight may still hold the old copy for a moment.
                if std::time::Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(10));
                    continue;
                }
                return Err(StorageError::index("lmdb open")(anyhow::anyhow!(
                    "{} was deleted or replaced while this process held it open; it is \
                     opened again once the old handles are dropped",
                    key.display()
                )));
            }
            if shared.spec.dir != spec.dir || shared.spec.layout != spec.layout {
                return Err(StorageError::index("lmdb open")(anyhow::anyhow!(
                    "{} is open as the {} environment (layout {}), not {} (layout {})",
                    key.display(),
                    shared.spec.dir,
                    shared.spec.layout,
                    spec.dir,
                    spec.layout
                )));
            }
            return Ok(shared);
        }
        // No copy in this process: the one moment a compaction can run here
        // (under the registry lock, so no other open in this process races it).
        if writable
            && COMPACTION_ALLOWED.load(std::sync::atomic::Ordering::Relaxed)
            && key.join(COMPACT_WANTED).exists()
        {
            match compact_alone(&key, options) {
                Ok(Compacted::Done { before, after }) => {
                    tracing::info!("compacted {} from {before} to {after} bytes", key.display())
                }
                Ok(_) => {}
                Err(err) => tracing::warn!("could not compact {}: {err}", key.display()),
            }
        }
        let open_lock = match hold_open_lock(&key, writable)? {
            OpenLock::Held(lock) => lock,
            OpenLock::Busy if std::time::Instant::now() < open_deadline => {
                drop(map);
                std::thread::sleep(Duration::from_millis(50));
                continue;
            }
            OpenLock::Busy => {
                return Err(StorageError::index("lmdb open")(anyhow::anyhow!(
                    "{} is being compacted by another process; try again",
                    key.display()
                )))
            }
        };
        match open_env(&key, options) {
            Ok(env) => {
                let shared = Arc::new(Shared {
                    key: key.clone(),
                    spec,
                    env,
                    gate: RwLock::new(()),
                    tables: RwLock::new(Arc::new(Tables::empty(spec))),
                    prepared: Mutex::new(false),
                    identity: folder_identity(&key),
                    _open_lock: open_lock,
                });
                map.insert(key, Arc::downgrade(&shared));
                return Ok(shared);
            }
            // The last handle was dropped and heed is still closing the
            // previous copy: wait for the close, outside the registry lock.
            Err(heed::Error::EnvAlreadyOpened) if std::time::Instant::now() < deadline => {
                drop(map);
                match heed::env_closing_event(&key) {
                    Some(closing) => {
                        closing.wait_timeout(CLOSE_WAIT);
                    }
                    // No event under this spelling (heed keys Windows paths
                    // without the `\\?\` prefix): wait a little and look again.
                    None => std::thread::sleep(Duration::from_millis(5)),
                }
            }
            Err(err) => return Err(env_error("lmdb open", spec, &key, err)),
        }
    }
}

/// Opens [`OPEN_LOCK`] and takes a shared lock on it, waiting for a
/// compaction in another process to finish. A writable open creates the
/// file; a read-only one creates nothing and goes without when it is
/// missing (no compaction ever ran or was wanted there, see
/// [`compact_alone`]).
fn hold_open_lock(key: &Path, writable: bool) -> Result<OpenLock> {
    let path = key.join(OPEN_LOCK);
    let file = if writable {
        std::fs::File::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&path)?
    } else {
        match std::fs::File::open(&path) {
            Ok(file) => file,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Ok(OpenLock::Held(None))
            }
            Err(err) => return Err(err.into()),
        }
    };
    // Bounded: a compaction takes seconds, and an open that waited for
    // ever would hang a command behind a stuck process. The caller waits,
    // outside the registry lock: every open and every last-handle drop in
    // this process takes that lock, for every store.
    match file.try_lock_shared() {
        Ok(()) => Ok(OpenLock::Held(Some(file))),
        Err(std::fs::TryLockError::WouldBlock) => Ok(OpenLock::Busy),
        Err(std::fs::TryLockError::Error(err)) => Err(err.into()),
    }
}

/// What [`hold_open_lock`] found.
enum OpenLock {
    /// Held shared (`None`: a read-only open found no lock file).
    Held(Option<std::fs::File>),
    /// Another process holds it exclusively: a compaction is running.
    Busy,
}

/// Whether any process has the environment at `key` open by LMDB's own
/// lock: every LMDB process, of any version and whatever it does with
/// [`OPEN_LOCK`], holds a shared `fcntl` lock on byte 0 of `lock.mdb` while
/// it has the environment open (`mdb_env_excl_lock`). Called with no copy
/// open in this process: closing the probe's descriptor drops every
/// `fcntl` lock this process holds on the file. On Windows the removal of
/// `lock.mdb` in [`compact_alone`] fails while any process has it open,
/// which is the same proof.
#[cfg(unix)]
fn lmdb_lock_held_elsewhere(key: &Path) -> std::io::Result<bool> {
    use std::os::fd::AsRawFd;
    let file = match std::fs::File::options()
        .read(true)
        .write(true)
        .open(key.join("lock.mdb"))
    {
        Ok(file) => file,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(err) => return Err(err),
    };
    // SAFETY: `flock` is a plain C struct; zeroed is a valid value, and the
    // fields set below are the ones `F_SETLK` reads.
    let mut lock: libc::flock = unsafe { std::mem::zeroed() };
    lock.l_type = libc::F_WRLCK as _;
    lock.l_whence = libc::SEEK_SET as _;
    lock.l_start = 0;
    lock.l_len = 1;
    // SAFETY: a valid descriptor and a valid `flock` for the call.
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_SETLK, &lock) } == 0 {
        lock.l_type = libc::F_UNLCK as _;
        // SAFETY: as above.
        unsafe { libc::fcntl(file.as_raw_fd(), libc::F_SETLK, &lock) };
        return Ok(false);
    }
    let err = std::io::Error::last_os_error();
    match err.raw_os_error() {
        Some(code) if code == libc::EAGAIN || code == libc::EACCES => Ok(true),
        _ => Err(err),
    }
}

#[cfg(not(unix))]
fn lmdb_lock_held_elsewhere(_key: &Path) -> std::io::Result<bool> {
    Ok(false)
}

/// Renames `from` over `to`, retrying for up to 2 s while Windows refuses
/// (a scanner or an indexer holding the file for a moment).
fn rename_retrying(from: &Path, to: &Path) -> std::io::Result<()> {
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    loop {
        match std::fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(err)
                if cfg!(windows)
                    && err.kind() == std::io::ErrorKind::PermissionDenied
                    && std::time::Instant::now() < deadline =>
            {
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(err) => return Err(err),
        }
    }
}

/// Moves the damaged file out of the environment folder's way, as
/// [`DAMAGED_FILE`] beside it (one from an earlier repair is replaced), so
/// that the next writable open makes a new one. `Ok(None)` when the file is
/// no longer the one that was found damaged. Only for a derived
/// environment, and only while nobody has it open: refused otherwise. The
/// two locks are [`compact_alone`]'s.
pub(crate) fn set_damaged_aside(found: &FoundDamaged) -> Result<Option<PathBuf>> {
    let held = |by: &str| {
        StorageError::index("index repair")(anyhow::anyhow!(
            "{} is damaged and {by} still has it open. Run `engramdb daemon stop`, close the \
             agent sessions, the dashboard and the server that use it, then run `engramdb \
             reindex` again",
            found.file.display()
        ))
    };
    let Some(key) = found.file.parent() else {
        return Ok(None);
    };
    let deadline = std::time::Instant::now() + CLOSE_WAIT;
    let _registry = loop {
        let map = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        let open = map.get(key).is_some_and(|w| w.strong_count() > 0);
        let closing = heed::env_closing_event(key);
        if !open && closing.is_none() {
            break map;
        }
        drop(map);
        if std::time::Instant::now() > deadline {
            return Err(held("this process"));
        }
        match closing {
            Some(closing) if !open => {
                closing.wait_timeout(CLOSE_WAIT);
            }
            _ => std::thread::sleep(Duration::from_millis(20)),
        }
    };
    let lock = std::fs::File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(key.join(OPEN_LOCK))?;
    match lock.try_lock() {
        Ok(()) => {}
        Err(std::fs::TryLockError::WouldBlock) => return Err(held("another engramdb process")),
        Err(std::fs::TryLockError::Error(err)) => return Err(err.into()),
    }
    if lmdb_lock_held_elsewhere(key)? {
        return Err(held("another process"));
    }
    if folder_identity(key) != found.identity {
        return Ok(None);
    }
    // First: a new file restarts LMDB's transaction ids, which an old
    // reader table would contradict. On Windows this fails while any
    // process has the environment open.
    if let Err(err) = std::fs::remove_file(key.join("lock.mdb")) {
        if err.kind() != std::io::ErrorKind::NotFound {
            return Err(err.into());
        }
    }
    // Never over an earlier one: that may be the file with the readable rows.
    let mut aside = key.join(DAMAGED_FILE);
    let mut n = 2;
    while aside.try_exists()? {
        aside = key.join(format!("{DAMAGED_FILE}-{n}"));
        n += 1;
    }
    rename_retrying(&found.file, &aside)?;
    let _ = std::fs::remove_file(key.join(COMPACT_WANTED));
    Ok(Some(aside))
}

/// The name a damaged file is kept under, with `-2`, `-3`, … when an earlier
/// one is still there.
const DAMAGED_FILE: &str = "data.mdb.damaged";

/// The damaged derived file an error named.
#[derive(Debug, Clone)]
pub(crate) struct FoundDamaged {
    pub(crate) file: PathBuf,
    identity: Option<String>,
}

impl FoundDamaged {
    /// The derived index file under `db_dir`, for a caller who was told to
    /// give it up. Nothing in it is read: a file whose pages hold random
    /// bytes can end the process that reads it. `None` when there is none.
    pub(crate) fn unread_index(db_dir: &Path) -> std::io::Result<Option<FoundDamaged>> {
        let file = db_dir.join(super::spec::INDEX.dir).join("data.mdb");
        if !file.try_exists()? {
            return Ok(None);
        }
        // Canonical, like the path an open records.
        let file = file.canonicalize()?;
        let identity = file.parent().and_then(folder_identity);
        Ok(Some(FoundDamaged { file, identity }))
    }
}

impl DamagedEnv {
    /// What a repair needs; `None` for a kept environment.
    pub(crate) fn repairable(&self) -> Option<FoundDamaged> {
        (self.class == EnvClass::Derived).then(|| FoundDamaged {
            file: self.file.clone(),
            identity: self.identity.clone(),
        })
    }
}

/// What [`compact_alone`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Compacted {
    /// Another process has the environment open.
    Busy,
    /// Less than a quarter of the file is free: nothing to gain.
    NotNeeded,
    Done {
        before: u64,
        after: u64,
    },
}

/// The bytes the file holds and the bytes its tables use: every page of
/// every named table (read from the main table, so a table this binary does
/// not know is counted too), the main table and the two meta pages. The
/// rest is free pages LMDB keeps for reuse (the free list's own pages are
/// counted as free: a small over-report). The file is measured up to its
/// last page, since Windows grows it in steps past that.
fn space_of(env: &heed::Env<WithoutTls>) -> heed::Result<(u64, u64)> {
    let real = env.real_disk_size()?;
    let last_page = env.info().last_page_number as u64;
    let rtxn = env.read_txn()?;
    // Measured inside the opener and handed out through `Abort`: nothing
    // is committed, so no database handle outlives the transaction.
    let measured = env.open_databases_and_commit(rtxn, |dbo, rtxn| {
        let mut pages = 2u64;
        let mut page_size = 0u64;
        let Some(main) = dbo.open_database::<Bytes, Bytes>(rtxn, None)? else {
            return Ok::<_, heed::Error>(CommitOrAbort::<(), (u64, u64)>::Abort((pages, 0)));
        };
        let names: Vec<String> = main
            .iter(rtxn)?
            .filter_map(|kv| kv.ok())
            .filter_map(|(k, _)| std::str::from_utf8(k).ok().map(str::to_owned))
            .collect();
        let mut dbs = vec![main];
        for name in &names {
            // A key that is not a table (none here) fails to open: skipped.
            if let Ok(Some(db)) = dbo.open_database::<Bytes, Bytes>(rtxn, Some(name)) {
                dbs.push(db);
            }
        }
        for db in dbs {
            let stat = db.stat(rtxn)?;
            page_size = u64::from(stat.page_size);
            pages += (stat.branch_pages + stat.leaf_pages + stat.overflow_pages) as u64;
        }
        Ok(CommitOrAbort::Abort((pages, page_size)))
    })?;
    let CommitOrAbort::Abort((pages, page_size)) = measured else {
        unreachable!("the measurement never commits")
    };
    let file = if page_size == 0 {
        real
    } else {
        real.min((last_page + 1) * page_size)
    };
    Ok((file, (pages * page_size).min(file)))
}

/// Whether a quarter or more of a file worth compacting is free.
pub(super) fn worth_compacting(file: u64, used: u64) -> bool {
    file >= COMPACT_MIN_FILE && (file - used).saturating_mul(4) >= file
}

/// Rewrites the environment at `key` into a file with no free pages, when
/// no process has it open and a quarter of the file is free. Runs only
/// under the registry lock with no copy of the environment in this process.
///
/// Two locks prove that no other process holds the environment:
/// [`OPEN_LOCK`] taken exclusively (every open of this binary holds it
/// shared, the read-only ones once the file exists, and waits on it while a
/// compaction runs), and LMDB's own lock on `lock.mdb`
/// ([`lmdb_lock_held_elsewhere`]), which any LMDB process holds, so a
/// binary from before [`OPEN_LOCK`] or a read-only open that found no lock
/// file is seen too. Declared: a process that skips [`OPEN_LOCK`] and opens
/// the environment between that check and the rename writes to the old
/// file, and its writes are lost; only unreleased LMDB builds from before
/// compaction do that.
/// The copy is written beside `data.mdb` and renamed over it, after
/// `lock.mdb` is removed: a compacted copy restarts LMDB's transaction ids,
/// which an old reader table would contradict. A crash before the rename
/// leaves the old file (the copy is removed next time); after it, the new.
fn compact_alone(key: &Path, options: &EnvOptions) -> Result<Compacted> {
    let lock = std::fs::File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(key.join(OPEN_LOCK))?;
    match lock.try_lock() {
        Ok(()) => {}
        Err(std::fs::TryLockError::WouldBlock) => return Ok(Compacted::Busy),
        Err(std::fs::TryLockError::Error(err)) => return Err(err.into()),
    }
    if lmdb_lock_held_elsewhere(key)? {
        return Ok(Compacted::Busy);
    }
    let tmp = key.join("data.mdb.compact");
    let _ = std::fs::remove_file(&tmp);
    let env = open_env(key, options).map_err(StorageError::index("lmdb compact"))?;
    let (before, used) = space_of(&env).map_err(StorageError::index("lmdb compact"))?;
    if !worth_compacting(before, used) {
        env.prepare_for_closing().wait();
        let _ = std::fs::remove_file(key.join(COMPACT_WANTED));
        return Ok(Compacted::NotNeeded);
    }
    let copied = env
        .copy_to_path(&tmp, heed::CompactionOption::Enabled)
        .and_then(|file| Ok(file.sync_all()?));
    env.prepare_for_closing().wait();
    copied.map_err(StorageError::index("lmdb compact"))?;
    let after = std::fs::metadata(&tmp)?.len();
    if let Err(err) = std::fs::remove_file(key.join("lock.mdb")) {
        if err.kind() != std::io::ErrorKind::NotFound {
            let _ = std::fs::remove_file(&tmp);
            return Err(err.into());
        }
    }
    if let Err(err) = rename_retrying(&tmp, &key.join("data.mdb")) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err.into());
    }
    #[cfg(unix)]
    if let Ok(dir) = std::fs::File::open(key) {
        let _ = dir.sync_all();
    }
    let _ = std::fs::remove_file(key.join(COMPACT_WANTED));
    drop(lock);
    Ok(Compacted::Done { before, after })
}

/// A handle on one environment. Cheap to clone; the environment closes when
/// the last handle in the process is dropped.
#[derive(Clone)]
pub(crate) struct LmdbEnv {
    shared: Arc<Shared>,
    writable: bool,
}

impl std::fmt::Debug for LmdbEnv {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LmdbEnv")
            .field("path", &self.shared.key)
            .field("writable", &self.writable)
            .finish()
    }
}

impl LmdbEnv {
    /// Whether this environment's folder was deleted or replaced since it
    /// was opened. A handle kept for long (a cache) checks it before use.
    pub(crate) fn is_replaced(&self) -> bool {
        self.shared.replaced()
    }

    /// Opens (creating if needed) the `spec` environment under `db_dir` (a
    /// store's `db/` folder) for writing. See the module docs.
    pub(crate) fn open_writable(
        db_dir: &Path,
        spec: &'static EnvSpec,
    ) -> Result<(LmdbEnv, Opened)> {
        Self::open_writable_with(db_dir, spec, &EnvOptions::default())
    }

    pub(crate) fn open_writable_with(
        db_dir: &Path,
        spec: &'static EnvSpec,
        options: &EnvOptions,
    ) -> Result<(LmdbEnv, Opened)> {
        refuse_network_fs(db_dir, options)?;
        crate::paths::ensure_private_dir(db_dir)?;
        let dir = db_dir.join(spec.dir);
        crate::paths::ensure_private_dir(&dir)?;
        let shared = acquire(&dir, spec, options, true)?;
        // Every writable open: a killed reader's slot is freed here.
        if let Err(err) = shared.env.clear_stale_readers() {
            tracing::warn!(
                "could not clear stale LMDB readers in {}: {err}",
                dir.display()
            );
        }
        let opened = shared.prepare_writable(options.owes_rebuild_if_created)?;
        Ok((
            LmdbEnv {
                shared,
                writable: true,
            },
            opened,
        ))
    }

    /// Opens the `spec` environment under `db_dir` for reading, creating
    /// nothing. `None` when it does not exist.
    pub(crate) fn open_read_only(db_dir: &Path, spec: &'static EnvSpec) -> Result<Option<LmdbEnv>> {
        Self::open_read_only_with(db_dir, spec, &EnvOptions::default())
    }

    pub(crate) fn open_read_only_with(
        db_dir: &Path,
        spec: &'static EnvSpec,
        options: &EnvOptions,
    ) -> Result<Option<LmdbEnv>> {
        let dir = db_dir.join(spec.dir);
        // A reader takes a slot in `lock.mdb` too, so the same rule applies.
        refuse_network_fs(db_dir, options)?;
        match std::fs::metadata(dir.join("data.mdb")) {
            Ok(meta) if meta.is_file() => {}
            Ok(_) => return Ok(None),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(err.into()),
        }
        let shared = acquire(&dir, spec, options, false)?;
        if !shared.tables().complete() {
            shared.open_existing_tables(false)?;
        }
        Ok(Some(LmdbEnv {
            shared,
            writable: false,
        }))
    }

    #[cfg(test)]
    pub(super) fn shared_for_test(&self) -> &Shared {
        &self.shared
    }

    /// The environment folder (canonical).
    pub(crate) fn path(&self) -> &Path {
        &self.shared.key
    }

    /// Whether this handle may write.
    pub(crate) fn is_writable(&self) -> bool {
        self.writable
    }

    #[cfg(test)]
    /// The current map size in bytes (address space, not disk).
    pub(crate) fn map_size(&self) -> usize {
        // `info` reads the meta pages inside the map: never during a resize.
        let _txn = self
            .shared
            .gate
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        self.shared.env.info().map_size
    }

    #[cfg(test)]
    /// The highest page the file uses: how far `data.mdb` has grown, the same
    /// on every platform (the file length is not: Windows extends it in steps).
    pub(crate) fn last_page(&self) -> usize {
        let _txn = self
            .shared
            .gate
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        self.shared.env.info().last_page_number
    }

    #[cfg(test)]
    /// The page size of the file: 4 KiB on most machines, 16 KiB on Apple
    /// silicon.
    pub(crate) fn page_size(&self) -> u64 {
        let _txn = self
            .shared
            .gate
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        u64::from(self.shared.env.unnamed_database_stat().page_size)
    }

    /// Runs `f` in a read transaction. `f` must not call [`LmdbEnv::read`] or
    /// [`LmdbEnv::write`] (module docs). A table that does not exist is `None`
    /// in [`Tables`]: read it as empty.
    pub(crate) fn read<R>(
        &self,
        op: &'static str,
        f: impl FnOnce(&heed::RoTxn<'_>, &Tables) -> heed::Result<R>,
    ) -> Result<R> {
        let shared = &self.shared;
        #[cfg(any(test, feature = "test-support"))]
        shared.check_not_broken(op)?;
        // A read-only handle of an environment no writer had set up when it
        // opened: look for the tables again.
        if !self.writable && !shared.tables().complete() {
            shared.open_existing_tables(false)?;
        }
        let tables = shared.tables();
        let mut f = Some(f);
        shared.run(op, |env| {
            let rtxn = env.read_txn()?;
            let f = f.take().expect("a read closure runs once");
            Ok(f(&rtxn, &tables).map_err(Halt::Fail))
        })
    }

    /// Runs `f` in a write transaction and commits it, with the generation
    /// incremented. `f` may run more than once (after the map grew), so it
    /// must write the same thing each time; an error from it aborts the
    /// transaction. `f` must not call [`LmdbEnv::read`] or [`LmdbEnv::write`].
    pub(crate) fn write<R>(
        &self,
        op: &'static str,
        mut f: impl FnMut(&mut heed::RwTxn<'_>, &Tables) -> heed::Result<R>,
    ) -> Result<R> {
        if !self.writable {
            return Err(StorageError::index(op)(anyhow::anyhow!(
                "{} was opened read-only",
                self.shared.key.display()
            )));
        }
        let shared = &self.shared;
        #[cfg(any(test, feature = "test-support"))]
        shared.check_not_broken(op)?;
        let tables = shared.tables();
        let meta = tables.meta.expect("a writable handle has its tables");
        let spec = self.shared.spec;
        shared.run(op, |env| {
            let mut wtxn = env.write_txn()?;
            // A newer binary may have moved the layout on since this process
            // opened the environment: never write the old format over it.
            if let Some(bytes) = meta.get(&wtxn, LAYOUT_KEY)? {
                let found = <[u8; 4]>::try_from(bytes).map_or(u32::MAX, u32::from_be_bytes);
                if found > spec.layout {
                    return Ok(Err(Halt::Layout(LayoutError::Ahead {
                        env: spec.dir,
                        found,
                        supported: spec.layout,
                    })));
                }
            }
            let value = match f(&mut wtxn, &tables) {
                Ok(value) => value,
                Err(err) => return halt_unless_map_full(err),
            };
            bump_generation(&mut wtxn, meta)?;
            wtxn.commit()?;
            Ok(Ok(value))
        })
    }

    /// The generation counter: changes with every committed write, in any
    /// process.
    pub(crate) fn generation(&self) -> Result<u64> {
        self.read("lmdb generation", |txn, tables| match tables.meta {
            Some(meta) => read_generation(txn, meta),
            None => Ok(0),
        })
    }

    #[cfg(test)]
    /// The layout version the environment records (`None`: never set up).
    pub(crate) fn layout(&self) -> Result<Option<u32>> {
        self.read("lmdb layout", |txn, tables| match tables.meta {
            Some(meta) => Ok(match meta.get(txn, LAYOUT_KEY)? {
                Some(bytes) => <[u8; 4]>::try_from(bytes).ok().map(u32::from_be_bytes),
                None => None,
            }),
            None => Ok(None),
        })
    }

    /// The folder name of this environment's spec (`index`, …).
    pub(crate) fn spec_dir(&self) -> &'static str {
        self.shared.spec.dir
    }

    /// The bytes the file holds and the bytes its tables use ([`space_of`]).
    pub(crate) fn space(&self) -> Result<(u64, u64)> {
        let _txn = self
            .shared
            .gate
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        space_of(&self.shared.env).map_err(StorageError::index("lmdb space"))
    }

    /// Records whether a compaction is worth it ([`COMPACT_WANTED`]) and
    /// returns the file and used bytes. Maintenance calls it; the
    /// compaction itself waits for an open that finds the environment
    /// held by no other process.
    pub(crate) fn note_compaction(&self) -> Result<(u64, u64)> {
        let (file, used) = self.space()?;
        let marker = self.shared.key.join(COMPACT_WANTED);
        if worth_compacting(file, used) {
            if !marker.exists() {
                std::fs::write(&marker, b"")?;
            }
        } else if marker.exists() {
            let _ = std::fs::remove_file(&marker);
        }
        Ok((file, used))
    }

    /// Frees the reader slots of dead processes; returns how many. Writable
    /// opens do this; maintenance calls it too.
    pub(crate) fn clear_stale_readers(&self) -> Result<usize> {
        self.shared
            .env
            .clear_stale_readers()
            .map_err(StorageError::index("lmdb clear stale readers"))
    }
}
