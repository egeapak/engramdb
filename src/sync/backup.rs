//! `engramdb sync backup` and `sync restore` (server plan §10).
//!
//! A backup is a directory:
//!
//! - `manifest.json`: the format, when and by which version it was made, the
//!   stores, their dumped tables and the checkouts (see [`Manifest`]).
//! - `data/`: the data directory, without the index (`lancedb/`, or LMDB's
//!   `db/`) and without the servers' feeds. It holds every personal memory, op log and
//!   snapshot, harvest ledger of a hosted project, transcript copy, uploaded
//!   blob and custom model manifest.
//! - `tables/<store id>/<table>.<ext>`: each store's tables that cannot be
//!   rebuilt from its files (usage events and their rollup, hook calls, tool
//!   statistics, daemon metrics, the conversation index with its curated
//!   summaries). On LanceDB `<ext>` is `arrow` (Arrow IPC); on LMDB it is
//!   `jsonl.zst`, a logical export that also holds the memory vectors. See
//!   `engram_storage::backup_tables`.
//! - `config/`: the global config directory (`config.toml`, `registry.json`).
//! - `checkouts/<n>/`: the `.engramdb/` directory of each registered checkout
//!   (shared memories, the project config, the harvest ledger).
//!
//! Each store is copied under its write lock, so no memory write and no
//! applied op falls inside its copy. Appends that take no store lock can
//! still be cut at the end of a copied file: a hook's statistics line, a
//! ledger line, a telemetry record. Their readers skip a cut last line, so
//! the declared loss is that line. A transcript copy or an uploaded blob
//! installed during the backup takes no store lock either: it can be missed,
//! or its temporary file copied half-written (the install renames it later,
//! and a restored temporary file is never read). Stop the server for an
//! exact copy.
//!
//! Left out on purpose:
//!
//! - The `memories`, `chunks` and `edges` tables. A restore rebuilds them
//!   with `reindex`. On LanceDB that embeds every memory again; on LMDB the
//!   vectors are in the dump and every one whose embed digest still matches
//!   is kept.
//! - A server's numbered feed (`oplog/feed/`). A restored server starts a new
//!   feed with a new epoch; every device sees the new epoch, gets
//!   `snapshot_required` and bootstraps again from the restored state.
//! - The model cache. The models download again.
//! - Symbolic links and FIFOs. The data directory holds none; one that is
//!   found is named in the report and not followed. Files are opened with
//!   `O_NOFOLLOW | O_NONBLOCK`, so one swapped in after the listing is not
//!   followed either.
//! - Lock files (`*.lock`). They are empty, the lock code creates them again,
//!   and on Windows the store lock the backup holds blocks reading its file.
//! - When the config directory is the data directory or inside it (the
//!   default on macOS and Windows), everything but `config.toml` and
//!   `registry.json` is copied once, as data.
//!
//! A backup restores only on an engramdb of the index backend that wrote it
//! (the manifest's `index_backend`), with one exception: the LMDB build
//! restores a LanceDB backup (an older release's). It loads that backup's
//! Arrow tables into each store's `lancedb/` folder, as the older release
//! would have, and the restore's reindex opens each store, which imports
//! them into LMDB (`engram_storage`'s `lance_import`). A LanceDB backup holds
//! no vectors, so that reindex embeds every memory.
//!
//! The backup holds the device id (`sync/device_id`). Restore it onto the
//! machine it came from or a replacement, never onto a second device that
//! syncs at the same time.
//!
//! A restore goes into an empty machine. Before it writes anything, it
//! refuses a data directory that already holds a store, a registry file that
//! exists, and any file of the backup's `data/` that exists. It never
//! replaces a file. A restore that fails after that leaves a partial copy,
//! which the next restore refuses; its error says to empty the data
//! directory and delete the registry first.

use crate::ops::{ProviderCache, ReindexOptions};
use crate::storage::oplog::{self, OpLog};
use crate::storage::{
    backup_tables, paths, write_lock, MemoryStore, OpenMode, RegistryBackend, StoreTarget,
};
use anyhow::{bail, Context, Result};
use chrono::{DateTime, Utc};
use engram_types::sync::{DeviceId, Hlc, StoreKey};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// The newest backup format: 2 (0.11), written by the LMDB build, whose
/// tables are JSON Lines. A 0.10 binary reads only format 1, so it refuses
/// such a backup rather than restore it without its tables. The LanceDB
/// build still writes format 1 (Arrow tables, which 0.10 reads).
pub const FORMAT: u32 = 2;

/// The format this build writes.
pub fn writes_format() -> u32 {
    if crate::storage::INDEX_BACKEND == "lmdb" {
        FORMAT
    } else {
        1
    }
}

/// The backup formats this binary reads. Format 1 is a LanceDB backup of
/// 0.10 or earlier (no `index_backend`), or one from a pre-release LMDB
/// build (`index_backend` says so).
pub const READS_FORMATS: std::ops::RangeInclusive<u32> = 1..=FORMAT;

/// The top-level data directory entries that belong to stores and are
/// copied per store, under the store's lock.
const STORE_ROOTS: &[&str] = &["projects", "global", "groups", "hosted"];

/// What a backup holds, written as `manifest.json`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Manifest {
    pub format: u32,
    pub created_at: chrono::DateTime<chrono::Utc>,
    /// The `engramdb` version that wrote the backup.
    pub version: String,
    /// The index backend that wrote the tables (`lance` or `lmdb`,
    /// `engram_storage::INDEX_BACKEND`): each reads only its own dump
    /// format. Absent in a backup from before the field, which LanceDB wrote.
    #[serde(default)]
    pub index_backend: Option<String>,
    pub stores: Vec<StoreEntry>,
    pub checkouts: Vec<CheckoutEntry>,
}

/// One store in a backup.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StoreEntry {
    /// The store's id: a project id, a group id or the global store's id.
    pub id: String,
    /// The tables dumped under `tables/<id>/`.
    pub tables: Vec<String>,
}

/// A registered checkout's `.engramdb/`, copied to `checkouts/<dir>/`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CheckoutEntry {
    pub project_id: String,
    /// The checkout's directory on the machine that made the backup.
    pub path: PathBuf,
    /// The directory name under `checkouts/`.
    pub dir: String,
}

/// What a backup wrote.
#[derive(Debug, Clone, Default, Serialize)]
pub struct BackupReport {
    pub out: PathBuf,
    pub stores: usize,
    pub tables: usize,
    pub checkouts: usize,
    pub files: u64,
    pub bytes: u64,
    /// Paths that were not copied (a symbolic link, a checkout that went
    /// away), each with the reason.
    pub skipped: Vec<String>,
}

/// What a restore did.
#[derive(Debug, Clone, Default, Serialize)]
pub struct RestoreReport {
    pub files: u64,
    pub bytes: u64,
    pub tables: usize,
    /// Checkouts whose `.engramdb/` was written back.
    pub checkouts_restored: Vec<PathBuf>,
    /// Checkouts left alone, each with the reason.
    pub checkouts_skipped: Vec<String>,
    /// Stores that were reindexed, with the memories indexed.
    pub reindexed: Vec<(String, usize)>,
    /// With `until`: stores whose op log was rewound, with the memories
    /// whose file changed.
    pub rewound: Vec<(String, usize)>,
    /// Problems that did not stop the restore.
    pub warnings: Vec<String>,
}

#[derive(Default)]
struct CopyStats {
    files: u64,
    bytes: u64,
    skipped: Vec<String>,
    /// Keep a file that exists at the destination (and name it in
    /// `skipped`) instead of failing.
    keep_existing: bool,
}

/// The data, config and registry locations a backup reads and a restore
/// writes. [`Dirs::current`] is this machine's; tests pass their own.
#[derive(Debug, Clone)]
pub struct Dirs {
    pub data: PathBuf,
    pub config: PathBuf,
    pub registry_file: PathBuf,
}

impl Dirs {
    pub fn current() -> Result<Self> {
        Ok(Self {
            data: paths::global_data_dir()?,
            config: paths::global_config_dir()?,
            registry_file: paths::registry_path()?,
        })
    }

    /// The config directory is the data directory or inside it. On macOS
    /// and Windows both default to the same folder.
    fn config_in_data(&self) -> bool {
        let canon = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
        canon(&self.config).starts_with(canon(&self.data))
    }

    /// The data directory's top-level entry that holds the config directory
    /// when it is a subdirectory of the data directory.
    fn config_entry_in_data(&self) -> Option<std::ffi::OsString> {
        let canon = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
        let rel = canon(&self.config)
            .strip_prefix(canon(&self.data))
            .ok()?
            .to_path_buf();
        rel.components().next().map(|c| c.as_os_str().to_owned())
    }
}

/// The files of the config directory a backup keeps when that directory is
/// shared with the data directory.
const CONFIG_FILES: &[&str] = &["config.toml", "registry.json"];

/// Write a backup of this machine's stores into `out`, which must not exist
/// or be empty.
pub async fn backup(registry: &dyn RegistryBackend, out: &Path) -> Result<BackupReport> {
    backup_with(registry, out, &Dirs::current()?).await
}

/// [`backup`] with the given directories.
pub async fn backup_with(
    registry: &dyn RegistryBackend,
    out: &Path,
    dirs: &Dirs,
) -> Result<BackupReport> {
    prepare_out_dir(out)?;
    let data = dirs.data.clone();
    let reg = registry.load().await?;

    let ids = store_ids(&data)?;
    let mut stats = CopyStats::default();
    let mut manifest = Manifest {
        format: writes_format(),
        created_at: chrono::Utc::now(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        index_backend: Some(crate::storage::INDEX_BACKEND.to_string()),
        stores: Vec::new(),
        checkouts: Vec::new(),
    };

    // Checkouts by project id: the store lock covers their files too.
    let mut checkouts: Vec<(String, PathBuf)> = reg
        .projects
        .iter()
        .map(|e| (e.project_id.clone(), PathBuf::from(&e.project_path)))
        .collect();
    checkouts.sort();
    checkouts.dedup();

    let mut all_ids: BTreeSet<String> = ids.clone();
    for (id, _) in &checkouts {
        all_ids.insert(id.clone());
    }

    for id in &all_ids {
        // Decided before the lock, which creates `projects/<id>/`.
        let has_data = ids.contains(id);
        let mut store_checkouts = Vec::new();
        for (project_id, path) in checkouts.iter().filter(|(p, _)| p == id) {
            let src = paths::project_dir(path);
            match std::fs::symlink_metadata(&src) {
                Ok(m) if m.is_dir() => {
                    store_checkouts.push((project_id.clone(), path.clone(), src))
                }
                Ok(_) => stats.skipped.push(format!(
                    "{}: .engramdb is not a directory; not followed",
                    src.display()
                )),
                Err(_) => stats
                    .skipped
                    .push(format!("{}: no .engramdb/ there", path.display())),
            }
        }
        if !has_data && store_checkouts.is_empty() {
            continue;
        }
        // No memory write and no applied op while this store is copied.
        let _lock = write_lock::acquire_write_lock(id)
            .await
            .with_context(|| format!("locking store {id}"))?;
        let mut rels: Vec<PathBuf> = vec![PathBuf::from("projects").join(id)];
        if id == paths::GLOBAL_PROJECT_ID {
            rels.push(PathBuf::from("global"));
        }
        if paths::is_group_id(id) {
            rels.push(PathBuf::from("groups").join(id));
        }
        rels.push(PathBuf::from("hosted").join(id));
        let (data2, out2) = (data.clone(), out.to_path_buf());
        let s = tokio::task::spawn_blocking(move || -> Result<CopyStats> {
            let mut s = CopyStats::default();
            for rel in rels {
                let src = data2.join(&rel);
                if std::fs::symlink_metadata(&src).is_ok_and(|m| m.is_dir()) {
                    copy_tree(&src, &out2.join("data").join(&rel), &skip_in_store, &mut s)?;
                }
            }
            Ok(s)
        })
        .await??;
        merge(&mut stats, s);

        let tables_dir = out.join("tables").join(id);
        create_private_dir(&out.join("tables"))?;
        let tables = backup_tables::dump_tables(id, &tables_dir).await?;
        for (project_id, path, src) in store_checkouts {
            let dir = manifest.checkouts.len().to_string();
            let dst = out.join("checkouts").join(&dir);
            let s = tokio::task::spawn_blocking(move || -> Result<CopyStats> {
                let mut s = CopyStats::default();
                copy_tree(&src, &dst, &is_lock_file, &mut s)?;
                Ok(s)
            })
            .await??;
            merge(&mut stats, s);
            manifest.checkouts.push(CheckoutEntry {
                project_id,
                path,
                dir,
            });
        }
        manifest.stores.push(StoreEntry {
            id: id.clone(),
            tables,
        });
    }

    // Everything else in the data directory (uploaded blobs, the device id,
    // the custom model manifest), then the config directory.
    let (dirs2, out2) = (dirs.clone(), out.to_path_buf());
    let s = tokio::task::spawn_blocking(move || -> Result<CopyStats> {
        let mut s = CopyStats::default();
        let shared = dirs2.config_in_data();
        let config_entry = dirs2.config_entry_in_data();
        if dirs2.data.is_dir() {
            let mut entries: Vec<_> =
                std::fs::read_dir(&dirs2.data)?.collect::<std::io::Result<_>>()?;
            entries.sort_by_key(|e| e.file_name());
            for e in entries {
                let name = e.file_name();
                if STORE_ROOTS.iter().any(|r| name == *r) || is_lock_file(Path::new(&name)) {
                    continue;
                }
                // The config directory's files go to `config/`, once.
                if shared
                    && (CONFIG_FILES.iter().any(|f| name == *f)
                        || config_entry.as_ref() == Some(&name))
                {
                    continue;
                }
                copy_entry(
                    &e.path(),
                    &out2.join("data").join(&name),
                    &is_lock_file,
                    &mut s,
                )?;
            }
        }
        if shared {
            for f in CONFIG_FILES {
                let src = dirs2.config.join(f);
                if src.is_file() {
                    copy_entry(&src, &out2.join("config").join(f), &is_lock_file, &mut s)?;
                }
            }
        } else if dirs2.config.is_dir() {
            copy_tree(&dirs2.config, &out2.join("config"), &is_lock_file, &mut s)?;
        }
        Ok(s)
    })
    .await??;
    merge(&mut stats, s);

    let json = serde_json::to_vec_pretty(&manifest)?;
    write_new(&out.join("manifest.json"), &json)?;
    Ok(BackupReport {
        out: out.to_path_buf(),
        stores: manifest.stores.len(),
        tables: manifest.stores.iter().map(|s| s.tables.len()).sum(),
        checkouts: manifest.checkouts.len(),
        files: stats.files,
        bytes: stats.bytes,
        skipped: stats.skipped,
    })
}

/// Read a backup's manifest.
pub fn read_manifest(from: &Path) -> Result<Manifest> {
    let path = from.join("manifest.json");
    let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    let m: Manifest =
        serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", path.display()))?;
    if !READS_FORMATS.contains(&m.format) {
        bail!(
            "{} is backup format {}; this engramdb reads formats {} to {}",
            path.display(),
            m.format,
            READS_FORMATS.start(),
            READS_FORMATS.end()
        );
    }
    let backend = m.index_backend.as_deref().unwrap_or("lance");
    // An LMDB build reads a LanceDB backup too: its Arrow tables go into
    // each store's `lancedb/` folder, which the store's first writable open
    // imports. A LanceDB build cannot read an LMDB backup.
    let readable = backend == crate::storage::INDEX_BACKEND
        || (backend == "lance" && crate::storage::INDEX_BACKEND == "lmdb");
    if !readable {
        bail!(
            "{} was written by an engramdb with the {backend} index backend; this one uses \
             {}, which cannot read that backup's tables. Restore it with an engramdb of the \
             same backend",
            path.display(),
            crate::storage::INDEX_BACKEND
        );
    }
    Ok(m)
}

/// Whether a backup's tables are a LanceDB (Arrow IPC) dump, which this
/// build loads into the stores' `lancedb/` folders when it is the LMDB build
/// (the stores' opens import them).
fn arrow_tables(m: &Manifest) -> bool {
    m.index_backend.as_deref().unwrap_or("lance") == "lance"
}

/// What to do after a refused or failed restore.
const RESTORE_AGAIN: &str = "if a restore stopped partway, delete the contents of the data \
directory and the registry file, then run the restore again";

/// Restore the backup in `from` into this machine's (empty) data and config
/// directories, then rebuild every store's index. With `cache`, the rebuild
/// embeds every memory with each store's configured model; without it, it
/// rebuilds the rows only (tests, and a machine with no model).
///
/// Every destination is checked before anything is written, so a refused
/// restore writes nothing. A restore that fails after that (a crash, a full
/// disk, a table that does not load) leaves a partial state, which the next
/// restore refuses; the error says how to start again.
///
/// With `until`, every store's op log is then rewound to its state at that
/// time and its files rewritten from it, and the server started on this
/// data asks its devices to follow it (`follow: true` in its snapshots), so
/// they drop what came later instead of pushing it back. A store whose log
/// already folded ops after `until` into a snapshot cannot go back that
/// far: the restore stops before any log is rewound, naming the earliest
/// time. Declared: the harvest ledger file and the telemetry tables are
/// not rewound (they are local records, not memory state).
///
/// **Only what this restore wrote is opened, rewound and reindexed.** The
/// copied registry names the places of the machine that made the backup, and
/// that can be this machine: its live checkouts, and its live server's
/// hosted stores. A hosted project's entry is pointed at the copy in this
/// data directory, and a checkout that has its own `.engramdb/` is left as
/// it is, with a warning. `rewrite_checkouts` takes such a checkout in too:
/// the case of a new machine whose repositories were cloned, with their
/// committed memories, before the restore.
pub async fn restore(
    registry: &dyn RegistryBackend,
    from: &Path,
    cache: Option<&ProviderCache>,
    until: Option<DateTime<Utc>>,
    rewrite_checkouts: bool,
) -> Result<RestoreReport> {
    restore_with(
        registry,
        from,
        cache,
        until,
        rewrite_checkouts,
        &Dirs::current()?,
    )
    .await
}

/// [`restore`] with the given directories.
pub async fn restore_with(
    registry: &dyn RegistryBackend,
    from: &Path,
    cache: Option<&ProviderCache>,
    until: Option<DateTime<Utc>>,
    rewrite_checkouts: bool,
    dirs: &Dirs,
) -> Result<RestoreReport> {
    let manifest = read_manifest(from)?;
    let data = dirs.data.clone();
    if let Some(until) = until {
        check_until(&manifest, from, until)?;
    }
    for root in STORE_ROOTS {
        if non_empty_dir(&data.join(root)) {
            bail!(
                "{} already holds stores; restore into an empty data directory ({RESTORE_AGAIN})",
                data.display()
            );
        }
    }
    if dirs.registry_file.exists() {
        bail!(
            "{} exists; restore into an empty config directory ({RESTORE_AGAIN})",
            dirs.registry_file.display()
        );
    }
    let mut taken = Vec::new();
    if from.join("data").is_dir() {
        existing_destinations(&from.join("data"), &data, &mut taken)?;
    }
    if !taken.is_empty() {
        let shown: Vec<String> = taken
            .iter()
            .take(10)
            .map(|p| p.display().to_string())
            .collect();
        bail!(
            "{} file(s) of the backup already exist on this machine: {}{}; nothing was \
             written ({RESTORE_AGAIN})",
            taken.len(),
            shown.join(", "),
            if taken.len() > shown.len() {
                ", …"
            } else {
                ""
            }
        );
    }

    // Every store's tables are read and checked before anything is written:
    // a damaged, newer or other-backend dump refuses the restore here, not
    // after the files were copied.
    for s in &manifest.stores {
        let dump = from.join("tables").join(&s.id);
        let checked = if arrow_tables(&manifest) {
            backup_tables::lance::check_tables(&s.id, &dump, &s.tables).await
        } else {
            backup_tables::check_tables(&s.id, &dump, &s.tables).await
        };
        checked.with_context(|| {
            format!("checking the tables of store {}; nothing was written", s.id)
        })?;
    }

    let mut report = RestoreReport::default();
    let (from2, data2, config2) = (from.to_path_buf(), data.clone(), dirs.config.clone());
    let s = tokio::task::spawn_blocking(move || -> Result<CopyStats> {
        let mut s = CopyStats::default();
        if from2.join("data").is_dir() {
            create_private_dir(&data2)?;
            // Every store's `lancedb/` comes last, after its tables (see
            // below).
            copy_tree(&from2.join("data"), &data2, &in_lancedb, &mut s)?;
        }
        if from2.join("config").is_dir() {
            // A config.toml written for this machine wins over the backup's.
            create_private_dir(&config2)?;
            s.keep_existing = true;
            copy_tree(&from2.join("config"), &config2, &|_| false, &mut s)?;
        }
        Ok(s)
    })
    .await?
    .with_context(|| format!("copying the backup ({RESTORE_AGAIN})"))?;
    report.files = s.files;
    report.bytes = s.bytes;
    report.warnings.extend(s.skipped);

    point_hosted_entries_here(registry, &data)
        .await
        .with_context(|| format!("updating the registry ({RESTORE_AGAIN})"))?;

    for c in &manifest.checkouts {
        // A hosted project came back with the data directory. Its path here
        // is the backed-up machine's, which can be a live server's.
        if is_hosted_path(&c.path, &c.project_id) && hosted_copy(&data, &c.project_id).is_some() {
            continue;
        }
        // Only into a checkout that is here: a missing one (not cloned yet,
        // another home directory) gets no directory made for it.
        if !std::fs::symlink_metadata(&c.path).is_ok_and(|m| m.is_dir()) {
            report.checkouts_skipped.push(format!(
                "{}: no checkout there; clone it, then copy {} to {}",
                c.path.display(),
                from.join("checkouts").join(&c.dir).display(),
                paths::project_dir(&c.path).display()
            ));
            continue;
        }
        let dst = paths::project_dir(&c.path);
        if std::fs::symlink_metadata(&dst).is_ok() {
            report.checkouts_skipped.push(format!(
                "{}: .engramdb exists there; {}",
                c.path.display(),
                if rewrite_checkouts {
                    "its files are used, not the backup's copy"
                } else {
                    "left as it is"
                }
            ));
            continue;
        }
        let src = from.join("checkouts").join(&c.dir);
        let r = tokio::task::spawn_blocking(move || -> Result<CopyStats> {
            let mut s = CopyStats::default();
            copy_tree(&src, &dst, &|_| false, &mut s)?;
            Ok(s)
        })
        .await?;
        match r {
            Ok(s) => {
                report.files += s.files;
                report.bytes += s.bytes;
                report.checkouts_restored.push(c.path.clone());
            }
            Err(e) => report
                .checkouts_skipped
                .push(format!("{}: {e:#}", c.path.display())),
        }
    }

    for s in &manifest.stores {
        let dump = from.join("tables").join(&s.id);
        let loaded = if arrow_tables(&manifest) {
            backup_tables::lance::load_tables(&s.id, &dump, &s.tables).await
        } else {
            backup_tables::load_tables(&s.id, &dump, &s.tables).await
        };
        report.tables += loaded
            .with_context(|| format!("restoring the tables of store {} ({RESTORE_AGAIN})", s.id))?
            .len();
    }

    // A store's `lancedb/` is copied after its tables are loaded: a process
    // that opens the store in between (a hook of an open session) would
    // otherwise import it as never imported (the stamp comes with the
    // tables), and the load would then refuse a table that holds rows.
    let (from2, data2) = (from.to_path_buf(), data.clone());
    let s = tokio::task::spawn_blocking(move || -> Result<CopyStats> {
        let mut s = CopyStats::default();
        let src = from2.join("data");
        if src.is_dir() {
            let only_lancedb = |rel: &Path| !in_lancedb(rel) && src.join(rel).is_file();
            copy_tree(&src, &data2, &only_lancedb, &mut s)?;
        }
        Ok(s)
    })
    .await?
    .with_context(|| format!("copying the backup ({RESTORE_AGAIN})"))?;
    report.files += s.files;
    report.bytes += s.bytes;
    report.warnings.extend(s.skipped);

    // The restored checkouts' working trees are not the ones their logs last
    // scanned (a fresh clone at the same path keeps its own committed
    // `.engramdb/`): the first scan of each runs as a take-over, never
    // sending a missing file as a delete or an older file as a revert.
    for s in &manifest.stores {
        let Ok(key) = store_key_of(&s.id) else {
            continue;
        };
        let dir = oplog::oplog_dir_in(&dirs.data, &key);
        if dir.is_dir() {
            crate::storage::store::sync::mark_owner_replaced_in(&dir)
                .with_context(|| format!("store {} ({RESTORE_AGAIN})", s.id))?;
        }
    }

    // Decided once, for the rewind and the reindex.
    let mut places = Vec::new();
    for s in &manifest.stores {
        let place = match store_key_of(&s.id) {
            Ok(key) => {
                place_of(
                    &key,
                    &s.id,
                    registry,
                    &data,
                    &report.checkouts_restored,
                    rewrite_checkouts,
                )
                .await?
            }
            Err(e) => {
                report.warnings.push(format!("store {}: {e}", s.id));
                continue;
            }
        };
        if let Place::LeftAlone(dir) = &place {
            report.warnings.push(format!(
                "store {}: {} has its own .engramdb, which this restore did not write, so the \
                 store was not {}reindexed. If that checkout belongs to the restored data, run \
                 `engramdb reindex` there{}",
                s.id,
                dir.display(),
                if until.is_some() { "rewound or " } else { "" },
                if until.is_some() {
                    "; to rewind it too, start again with --rewrite-checkouts"
                } else {
                    ""
                }
            ));
        }
        places.push((s, place));
    }

    if let Some(until) = until {
        report.rewound = rewind_stores(&places, &dirs.data, until, &mut report.warnings).await?;
    }

    // Rebuild every index from the restored files.
    for (s, place) in &places {
        let target = match place {
            Place::Written(target) => target,
            Place::LeftAlone(_) => continue,
            Place::Missing => {
                report.warnings.push(format!(
                    "store {}: no checkout or hosted copy on this machine, not reindexed{}",
                    s.id,
                    if arrow_tables(&manifest) {
                        "; its tables wait in its lancedb/ folder until the store is first opened"
                    } else {
                        ""
                    }
                ));
                continue;
            }
        };
        let store = match MemoryStore::open_target(target, OpenMode::ReadWrite).await {
            Ok(store) => store,
            Err(e) => {
                report
                    .warnings
                    .push(format!("store {}: opening failed: {e}", s.id));
                continue;
            }
        };
        let engine = match cache {
            Some(cache) => Some(super::stores::engine_for(store.clone(), cache).await),
            None => None,
        };
        // When the dump put the memory vectors back, the reindex keeps every
        // one whose embed digest still matches instead of embedding again.
        // A LanceDB dump holds no vectors (`chunks` is derived there).
        let options = ReindexOptions {
            force: !backup_tables::RESTORES_VECTORS || arrow_tables(&manifest),
            ..ReindexOptions::default()
        };
        match crate::ops::reindex(&store, engine.as_ref(), options).await {
            Ok(r) => {
                for w in r.warnings.iter().chain(r.errors.iter()) {
                    report.warnings.push(format!("store {}: {w}", s.id));
                }
                report.reindexed.push((s.id.clone(), r.indexed));
            }
            Err(e) => report
                .warnings
                .push(format!("store {}: reindex failed: {e}", s.id)),
        }
        // The open imported the LanceDB tables loaded above; a table it
        // could not import is named here, not left to `doctor` (nothing
        // writes `lancedb/` after a restore, so it would not be read again).
        if arrow_tables(&manifest) {
            report.warnings.extend(
                not_imported(&store)
                    .await
                    .into_iter()
                    .map(|w| format!("store {}: {w}", s.id)),
            );
        }
    }
    Ok(report)
}

/// The LanceDB tables of `store` that its open did not import: read
/// failures, and tables not read (a vector width that does not match).
/// `memories` and `edges` are rebuilt from the files and never imported.
async fn not_imported(store: &MemoryStore) -> Vec<String> {
    let status = match store.storage_migration().await {
        Ok(Some(status)) => status,
        Ok(None) => return Vec::new(),
        Err(e) => {
            return vec![format!(
                "could not check the import of its LanceDB tables: {e}"
            )]
        }
    };
    status
        .tables
        .iter()
        .filter(|t| !matches!(t.name.as_str(), "memories" | "edges"))
        .filter(|t| t.failed || t.read_at.is_none())
        .map(|t| {
            format!(
                "LanceDB table {} was {} (it stays in lancedb/; `engramdb doctor` reports it)",
                t.name,
                if t.failed {
                    "restored but could not be imported"
                } else {
                    "restored but not imported"
                }
            )
        })
        .collect()
}

/// The sync key of a store id.
fn store_key_of(id: &str) -> std::result::Result<StoreKey, String> {
    if id == paths::GLOBAL_PROJECT_ID {
        Ok(StoreKey::global())
    } else if paths::is_group_id(id) {
        StoreKey::group(id)
    } else {
        StoreKey::project(id)
    }
}

/// Where a restored store's files are.
enum Place {
    /// Files this restore wrote (or was asked to take over).
    Written(StoreTarget),
    /// Only a checkout with a `.engramdb/` this restore did not write.
    LeftAlone(PathBuf),
    /// Neither a checkout nor a hosted copy on this machine.
    Missing,
}

async fn place_of(
    key: &StoreKey,
    id: &str,
    registry: &dyn RegistryBackend,
    data: &Path,
    written: &[PathBuf],
    rewrite_checkouts: bool,
) -> Result<Place> {
    if *key == StoreKey::global() {
        return Ok(Place::Written(StoreTarget::Global));
    }
    if paths::is_group_id(id) {
        return Ok(Place::Written(StoreTarget::Group(id.to_string())));
    }
    let canon = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    let hosted = hosted_copy(data, id).map(|p| canon(&p));
    let written: Vec<PathBuf> = written.iter().map(|p| canon(p)).collect();
    let mut left = None;
    // The registered checkout first, as `stores::target_for` picks it.
    for e in registry
        .load()
        .await?
        .projects
        .iter()
        .filter(|e| e.project_id == id)
    {
        let dir = PathBuf::from(&e.project_path);
        if !paths::project_dir(&dir).is_dir() {
            continue;
        }
        let real = canon(&dir);
        if rewrite_checkouts || written.contains(&real) || hosted.as_ref() == Some(&real) {
            return Ok(Place::Written(StoreTarget::project(&dir)));
        }
        left.get_or_insert(dir);
    }
    Ok(match (left, hosted) {
        (Some(dir), _) => Place::LeftAlone(dir),
        (None, Some(dir)) => Place::Written(StoreTarget::project(&dir)),
        (None, None) => Place::Missing,
    })
}

/// The hosted copy of project `id` in the data directory `data`.
fn hosted_copy(data: &Path, id: &str) -> Option<PathBuf> {
    let dir = data.join("hosted").join(id);
    paths::project_dir(&dir).is_dir().then_some(dir)
}

/// Whether `path` is `<some data directory>/hosted/<id>`.
fn is_hosted_path(path: &Path, id: &str) -> bool {
    path.ends_with(Path::new("hosted").join(id))
}

/// Point the copied registry's entries for hosted projects at the copies in
/// `data`. They hold the absolute path in the data directory that was backed
/// up, which on the machine that made the backup is the live store.
async fn point_hosted_entries_here(registry: &dyn RegistryBackend, data: &Path) -> Result<()> {
    let _guard = registry.lock_exclusive().await?;
    let mut reg = registry.load().await?;
    let mut changed = false;
    for e in &mut reg.projects {
        if !is_hosted_path(Path::new(&e.project_path), &e.project_id) {
            continue;
        }
        let Some(here) = hosted_copy(data, &e.project_id) else {
            continue;
        };
        let here = std::fs::canonicalize(&here).unwrap_or(here);
        let here = here.to_string_lossy();
        if e.project_path != here {
            e.project_path = here.into_owned();
            changed = true;
        }
    }
    if changed {
        registry.save(&reg).await?;
    }
    Ok(())
}

/// The HLC cut of `--until`: every op of that millisecond, from any device.
fn until_cut(until: DateTime<Utc>) -> Result<Hlc> {
    let ms = u64::try_from(until.timestamp_millis())
        .map_err(|_| anyhow::anyhow!("--until {until} is before 1970"))?;
    Ok(Hlc::new(ms, u16::MAX, DeviceId([0xff; 8])))
}

/// Refuse a `--until` the backup cannot reach, before anything is written:
/// a time after the backup was taken (devices sent changes after it that no
/// log here holds, and a server that is followed would lose them), or a
/// time before a store's log folded its ops into a snapshot.
fn check_until(manifest: &Manifest, from: &Path, until: DateTime<Utc>) -> Result<()> {
    if until > manifest.created_at {
        bail!(
            "--until {until} is after the backup was taken ({}); restore without --until",
            manifest.created_at
        );
    }
    let cut = until_cut(until)?;
    for s in &manifest.stores {
        let Ok(key) = store_key_of(&s.id) else {
            continue;
        };
        let dir = oplog::oplog_dir_in(&from.join("data"), &key);
        if let Some(c) = oplog::snapshot_cut_in(&dir)?.filter(|c| *c > cut) {
            bail!(
                "store {} cannot go back to {until}: its op log folded the ops up to {} into a \
                 snapshot; pick a later time",
                s.id,
                oplog::hlc_time(&c)
            );
        }
    }
    Ok(())
}

/// Rewind every restored store's op log, files and index to `until`
/// ([`OpLog::rewind_to`]), and ask each feed to be followed. A store with
/// no op log, or whose files are not on this machine (a project with no
/// checkout here) or were not written by the restore, is left as restored,
/// with a warning: rewinding its log alone would let a later scan send its
/// newer files again.
async fn rewind_stores(
    places: &[(&StoreEntry, Place)],
    data: &Path,
    until: DateTime<Utc>,
    warnings: &mut Vec<String>,
) -> Result<Vec<(String, usize)>> {
    let cut = until_cut(until)?;
    let device_path = data.join("sync").join("device_id");
    let mut out = Vec::new();
    for (s, place) in places {
        // Every placed store has a key.
        let Ok(key) = store_key_of(&s.id) else {
            continue;
        };
        let dir = oplog::oplog_dir_in(data, &key);
        if !dir.is_dir() {
            warnings.push(format!(
                "store {}: not rewound to {until}: it has no op log (sync was off)",
                s.id
            ));
            continue;
        }
        let target = match place {
            Place::Written(target) => target,
            // `restore_with` warned about it.
            Place::LeftAlone(_) => continue,
            Place::Missing => {
                warnings.push(format!(
                    "store {}: not rewound to {until}: its checkout is not on this machine",
                    s.id
                ));
                continue;
            }
        };
        let device = oplog::load_or_create_device_id(&device_path)?;
        let log = OpLog::open(&dir, key.clone(), device, oplog::OplogOptions::default())?;
        let sync = crate::storage::store::sync::StoreSync::shared(log);
        let store = MemoryStore::open_target(target, OpenMode::ReadWrite)
            .await
            .with_context(|| format!("opening store {} ({RESTORE_AGAIN})", s.id))?;
        let o = store
            .rewind_to(sync, cut)
            .await
            .with_context(|| format!("rewinding store {} ({RESTORE_AGAIN})", s.id))?;
        oplog::feed::request_follow(&dir)?;
        out.push((s.id.clone(), o.written.len() + o.deleted.len()));
    }
    Ok(out)
}

/// The store ids with a directory in the data directory.
fn store_ids(data: &Path) -> Result<BTreeSet<String>> {
    let mut ids = BTreeSet::new();
    if data.join("global").is_dir() {
        ids.insert(paths::GLOBAL_PROJECT_ID.to_string());
    }
    for root in ["projects", "groups", "hosted"] {
        let Ok(entries) = std::fs::read_dir(data.join(root)) else {
            continue;
        };
        for e in entries {
            let e = e?;
            if !e.file_type()?.is_dir() {
                continue;
            }
            if let Some(name) = e.file_name().to_str() {
                if paths::is_canonical_store_id(name) || name == paths::GLOBAL_PROJECT_ID {
                    ids.insert(name.to_string());
                }
            }
        }
    }
    Ok(ids)
}

/// Inside a store's directory: the index directory (`lancedb/` on LanceDB,
/// `db/` on LMDB; their tables are dumped apart), the index state that describes it (`index_state.toml`: the
/// restore rebuilds the derived tables, and the open that creates them
/// writes a new one; a copied one would claim vectors the restored machine
/// does not have), a server's numbered feed, and lock files (empty; the
/// backup holds the store's own `write.lock`, which Windows does not let
/// another handle read, and the lock code creates them again).
fn skip_in_store(rel: &Path) -> bool {
    if is_lock_file(rel) {
        return true;
    }
    let mut parts = rel.components().map(|c| c.as_os_str());
    match (parts.next(), parts.next(), parts.next()) {
        (Some(a), None, None) => {
            // `db/` is LMDB's: its tables go through the logical export. On
            // LMDB, `lancedb/` is copied as it is: a store not opened since
            // the upgrade has its data only there (the restored store's open
            // imports what its export lacks, `lance_import`, which fills only
            // what is missing), and nothing here writes it.
            (a == "lancedb" && crate::storage::INDEX_BACKEND == "lance")
                || a == "db"
                || a == paths::INDEX_STATE_FILE
        }
        (Some(a), Some(b), None) => a == "oplog" && b == "feed",
        _ => false,
    }
}

/// Every file under `src` whose place under `dst` is already taken.
fn existing_destinations(src: &Path, dst: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for e in std::fs::read_dir(src).with_context(|| format!("reading {}", src.display()))? {
        let e = e?;
        let target = dst.join(e.file_name());
        if e.file_type()?.is_dir() {
            match std::fs::symlink_metadata(&target) {
                Ok(m) if m.is_dir() => existing_destinations(&e.path(), &target, out)?,
                Ok(_) => out.push(target),
                Err(_) => {}
            }
        } else if std::fs::symlink_metadata(&target).is_ok() {
            out.push(target);
        }
    }
    Ok(())
}

/// `*.lock`, and the op log's and feed's lock files, which are named `lock`.
fn is_lock_file(rel: &Path) -> bool {
    rel.extension().is_some_and(|e| e == "lock") || rel.file_name().is_some_and(|n| n == "lock")
}

fn merge(into: &mut CopyStats, s: CopyStats) {
    into.files += s.files;
    into.bytes += s.bytes;
    into.skipped.extend(s.skipped);
}

fn non_empty_dir(dir: &Path) -> bool {
    std::fs::read_dir(dir)
        .map(|mut d| d.next().is_some())
        .unwrap_or(false)
}

fn prepare_out_dir(out: &Path) -> Result<()> {
    if out.exists() {
        if !out.is_dir() {
            bail!("{} is not a directory", out.display());
        }
        if non_empty_dir(out) {
            bail!(
                "{} is not empty; back up into a new directory",
                out.display()
            );
        }
    }
    create_private_dir(out)?;
    // The backup holds personal memories and conversations.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(out, std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

/// Create a missing directory (and its missing parents) 0700. An existing
/// directory keeps its mode.
#[cfg(unix)]
fn create_private_dir(dir: &Path) -> Result<()> {
    use std::os::unix::fs::DirBuilderExt;
    if dir.is_dir() {
        return Ok(());
    }
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)
        .with_context(|| format!("creating {}", dir.display()))
}

#[cfg(not(unix))]
fn create_private_dir(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))
}

/// Copy `src` into `dst`, which may exist (files in it are never replaced).
/// `skip` sees each path relative to `src`.
fn copy_tree(
    src: &Path,
    dst: &Path,
    skip: &dyn Fn(&Path) -> bool,
    stats: &mut CopyStats,
) -> Result<()> {
    walk(src, Path::new(""), dst, skip, stats)
}

fn copy_entry(
    src: &Path,
    dst: &Path,
    skip: &dyn Fn(&Path) -> bool,
    stats: &mut CopyStats,
) -> Result<()> {
    let meta = std::fs::symlink_metadata(src)?;
    if meta.is_dir() {
        copy_tree(src, dst, skip, stats)
    } else if meta.is_file() {
        if let Some(parent) = dst.parent() {
            create_private_dir(parent)?;
        }
        copy_file(src, dst, stats)
    } else {
        stats.skipped.push(format!(
            "{}: not a regular file or directory",
            src.display()
        ));
        Ok(())
    }
}

fn walk(
    root: &Path,
    rel: &Path,
    dst_root: &Path,
    skip: &dyn Fn(&Path) -> bool,
    stats: &mut CopyStats,
) -> Result<()> {
    let dir = root.join(rel);
    create_private_dir(&dst_root.join(rel))?;
    let mut entries: Vec<_> = std::fs::read_dir(&dir)
        .with_context(|| format!("reading {}", dir.display()))?
        .collect::<std::io::Result<_>>()?;
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let child = rel.join(e.file_name());
        if skip(&child) {
            continue;
        }
        let ty = e.file_type()?;
        if ty.is_dir() {
            walk(root, &child, dst_root, skip, stats)?;
        } else if ty.is_file() {
            copy_file(&root.join(&child), &dst_root.join(&child), stats)?;
        } else {
            stats.skipped.push(format!(
                "{}: not a regular file or directory",
                root.join(&child).display()
            ));
        }
    }
    Ok(())
}

/// Whether a path of the backup's `data/` is in a store's `lancedb/`
/// folder (or is that folder).
fn in_lancedb(rel: &Path) -> bool {
    rel.components().any(|c| c.as_os_str() == "lancedb")
}

/// Copy one file, refusing to replace one, keeping its permission bits.
fn copy_file(src: &Path, dst: &Path, stats: &mut CopyStats) -> Result<()> {
    let mut input = match open_no_follow(src) {
        Ok(f) => f,
        // Removed between the listing and the open (a rotated log).
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) if is_symlink_refusal(&e) => {
            stats
                .skipped
                .push(format!("{}: a symbolic link; not followed", src.display()));
            return Ok(());
        }
        Err(e) => return Err(e).with_context(|| format!("opening {}", src.display())),
    };
    let meta = input.metadata()?;
    // Swapped for something else between the listing and the open.
    if !meta.is_file() {
        stats.skipped.push(format!(
            "{}: not a regular file or directory",
            src.display()
        ));
        return Ok(());
    }
    let perms = meta.permissions();
    let mut output = match std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(dst)
    {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && stats.keep_existing => {
            stats
                .skipped
                .push(format!("{}: exists; kept as it is", dst.display()));
            return Ok(());
        }
        Err(e) => return Err(e).with_context(|| format!("creating {}", dst.display())),
    };
    let n = std::io::copy(&mut input, &mut output)
        .with_context(|| format!("copying {}", src.display()))?;
    output.sync_all()?;
    std::fs::set_permissions(dst, perms)?;
    stats.files += 1;
    stats.bytes += n;
    Ok(())
}

/// Open a file for reading without following a symbolic link at its last
/// component and without blocking on a FIFO, the way `state_file` opens the
/// files under `.engramdb/state/`.
#[cfg(unix)]
fn open_no_follow(path: &Path) -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
}

#[cfg(not(unix))]
fn open_no_follow(path: &Path) -> std::io::Result<std::fs::File> {
    if std::fs::symlink_metadata(path)?.file_type().is_symlink() {
        return Err(std::io::Error::other("a symbolic link"));
    }
    std::fs::File::open(path)
}

fn is_symlink_refusal(e: &std::io::Error) -> bool {
    #[cfg(unix)]
    {
        e.raw_os_error() == Some(libc::ELOOP)
    }
    #[cfg(not(unix))]
    {
        e.kind() == std::io::ErrorKind::Other
    }
}

/// Create a new file, owner-only on Unix.
fn create_new_private(path: &Path) -> std::io::Result<std::fs::File> {
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600);
    }
    o.open(path)
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    let mut f = create_new_private(path).with_context(|| format!("creating {}", path.display()))?;
    f.write_all(bytes)?;
    f.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests;
