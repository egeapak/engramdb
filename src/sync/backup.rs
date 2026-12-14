//! `engramdb sync backup` and `sync restore` (server plan §10).
//!
//! A backup is a directory:
//!
//! - `manifest.json`: the format, when and by which version it was made, the
//!   stores, their dumped tables and the checkouts (see [`Manifest`]).
//! - `data/`: the data directory, without the derived LanceDB tables and
//!   without the servers' feeds. It holds every personal memory, op log and
//!   snapshot, harvest ledger of a hosted project, transcript copy, uploaded
//!   blob and custom model manifest.
//! - `tables/<store id>/<table>.arrow`: each store's LanceDB tables that
//!   cannot be rebuilt from its files (usage events and their rollup, hook
//!   calls, tool statistics, daemon metrics, the conversation index with its
//!   curated summaries). See `engram_storage::backup_tables`.
//! - `config/`: the global config directory (`config.toml`, `registry.json`).
//! - `checkouts/<n>/`: the `.engramdb/` directory of each registered checkout
//!   (shared memories, the project config, the harvest ledger).
//!
//! Each store is copied under its write lock, so no memory write and no
//! applied op falls inside its copy. Appends that take no store lock can
//! still be cut at the end of a copied file: a hook's statistics line, a
//! ledger line, a telemetry record. Their readers skip a cut last line, so
//! the declared loss is that line. Stop the server for an exact copy.
//!
//! Left out on purpose:
//!
//! - The `memories`, `chunks` and `edges` tables. A restore rebuilds them
//!   with `reindex`, which embeds every memory again.
//! - A server's numbered feed (`oplog/feed/`). A restored server starts a new
//!   feed with a new epoch; every device sees the new epoch, gets
//!   `snapshot_required` and bootstraps again from the restored state.
//! - The model cache. The models download again.
//! - Symbolic links. The data directory holds none; one that is found is
//!   named in the report and not followed.
//!
//! A restore goes into an empty machine: it refuses a data directory that
//! already holds a store and a config directory that already holds a
//! registry, and it never replaces a file.

use crate::ops::{ProviderCache, ReindexOptions};
use crate::storage::{backup_tables, paths, write_lock, MemoryStore, OpenMode, RegistryBackend};
use anyhow::{bail, Context, Result};
use engram_types::sync::StoreKey;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// The backup format this binary writes and reads.
pub const FORMAT: u32 = 1;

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
    pub stores: Vec<StoreEntry>,
    pub checkouts: Vec<CheckoutEntry>,
}

/// One store in a backup.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StoreEntry {
    /// The store's id: a project id, a group id or the global store's id.
    pub id: String,
    /// The LanceDB tables dumped under `tables/<id>/`.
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

/// Write a backup of this machine's stores into `out`, which must not exist
/// or be empty.
pub async fn backup(registry: &dyn RegistryBackend, out: &Path) -> Result<BackupReport> {
    prepare_out_dir(out)?;
    let data = paths::global_data_dir()?;
    let config_dir = paths::global_config_dir()?;
    let reg = registry.load().await?;

    let ids = store_ids(&data)?;
    let mut stats = CopyStats::default();
    let mut manifest = Manifest {
        format: FORMAT,
        created_at: chrono::Utc::now(),
        version: env!("CARGO_PKG_VERSION").to_string(),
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

    let mut all_ids: BTreeSet<String> = ids;
    for (id, _) in &checkouts {
        all_ids.insert(id.clone());
    }

    for id in &all_ids {
        // No memory write and no applied op while this store is copied.
        let _lock = write_lock::acquire_write_lock(id)
            .await
            .with_context(|| format!("locking store {id}"))?;
        let mut dirs: Vec<PathBuf> = vec![PathBuf::from("projects").join(id)];
        if id == paths::GLOBAL_PROJECT_ID {
            dirs.push(PathBuf::from("global"));
        }
        if paths::is_group_id(id) {
            dirs.push(PathBuf::from("groups").join(id));
        }
        dirs.push(PathBuf::from("hosted").join(id));
        let (data2, out2) = (data.clone(), out.to_path_buf());
        let s = tokio::task::spawn_blocking(move || -> Result<CopyStats> {
            let mut s = CopyStats::default();
            for rel in dirs {
                let src = data2.join(&rel);
                if src.is_dir() {
                    copy_tree(&src, &out2.join("data").join(&rel), &skip_in_store, &mut s)?;
                }
            }
            Ok(s)
        })
        .await??;
        merge(&mut stats, s);

        let tables = backup_tables::dump_tables(id, &out.join("tables").join(id)).await?;
        for (project_id, path) in checkouts.iter().filter(|(p, _)| p == id) {
            let src = paths::project_dir(path);
            if !src.is_dir() {
                stats
                    .skipped
                    .push(format!("{}: no .engramdb/ there", path.display()));
                continue;
            }
            let dir = manifest.checkouts.len().to_string();
            let dst = out.join("checkouts").join(&dir);
            let s = tokio::task::spawn_blocking(move || -> Result<CopyStats> {
                let mut s = CopyStats::default();
                copy_tree(&src, &dst, &|_| false, &mut s)?;
                Ok(s)
            })
            .await??;
            merge(&mut stats, s);
            manifest.checkouts.push(CheckoutEntry {
                project_id: project_id.clone(),
                path: path.clone(),
                dir,
            });
        }
        if !tables.is_empty() || data.join("projects").join(id).is_dir() {
            manifest.stores.push(StoreEntry {
                id: id.clone(),
                tables,
            });
        }
    }

    // Everything else in the data directory (uploaded blobs, the custom
    // model manifest), then the config directory.
    let (data2, out2, config2) = (data.clone(), out.to_path_buf(), config_dir.clone());
    let s = tokio::task::spawn_blocking(move || -> Result<CopyStats> {
        let mut s = CopyStats::default();
        if data2.is_dir() {
            for e in std::fs::read_dir(&data2)? {
                let e = e?;
                let name = e.file_name();
                if STORE_ROOTS.iter().any(|r| name == *r) {
                    continue;
                }
                copy_entry(
                    &e.path(),
                    &out2.join("data").join(&name),
                    &|_| false,
                    &mut s,
                )?;
            }
        }
        if config2.is_dir() {
            copy_tree(&config2, &out2.join("config"), &is_lock_file, &mut s)?;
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
    if m.format != FORMAT {
        bail!(
            "{} is backup format {}; this engramdb reads format {FORMAT}",
            path.display(),
            m.format
        );
    }
    Ok(m)
}

/// Restore the backup in `from` into this machine's (empty) data and config
/// directories, then rebuild every store's index. With `cache`, the rebuild
/// embeds every memory with each store's configured model; without it, it
/// rebuilds the rows only (tests, and a machine with no model).
pub async fn restore(
    registry: &dyn RegistryBackend,
    from: &Path,
    cache: Option<&ProviderCache>,
) -> Result<RestoreReport> {
    let manifest = read_manifest(from)?;
    let data = paths::global_data_dir()?;
    let config_dir = paths::global_config_dir()?;
    for root in STORE_ROOTS {
        if non_empty_dir(&data.join(root)) {
            bail!(
                "{} already holds stores; restore into an empty data directory",
                data.display()
            );
        }
    }
    let registry_file = paths::registry_path()?;
    if registry_file.exists() {
        bail!(
            "{} exists; restore into an empty config directory",
            registry_file.display()
        );
    }

    let mut report = RestoreReport::default();
    let (from2, data2, config2) = (from.to_path_buf(), data.clone(), config_dir.clone());
    let s = tokio::task::spawn_blocking(move || -> Result<CopyStats> {
        let mut s = CopyStats::default();
        if from2.join("data").is_dir() {
            std::fs::create_dir_all(&data2)?;
            copy_tree(&from2.join("data"), &data2, &|_| false, &mut s)?;
        }
        if from2.join("config").is_dir() {
            // A config.toml written for this machine wins over the backup's.
            std::fs::create_dir_all(&config2)?;
            s.keep_existing = true;
            copy_tree(&from2.join("config"), &config2, &|_| false, &mut s)?;
        }
        Ok(s)
    })
    .await??;
    report.files = s.files;
    report.bytes = s.bytes;
    report.warnings.extend(s.skipped);

    for c in &manifest.checkouts {
        let dst = paths::project_dir(&c.path);
        if dst.exists() {
            report.checkouts_skipped.push(format!(
                "{}: .engramdb/ exists there; left as it is",
                c.path.display()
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
        report.tables += backup_tables::load_tables(&s.id, &dump)
            .await
            .with_context(|| format!("restoring the tables of store {}", s.id))?
            .len();
    }

    // Rebuild every index from the restored files.
    for s in &manifest.stores {
        let key = if s.id == paths::GLOBAL_PROJECT_ID {
            StoreKey::global()
        } else if paths::is_group_id(&s.id) {
            match StoreKey::group(&s.id) {
                Ok(k) => k,
                Err(e) => {
                    report.warnings.push(format!("store {}: {e}", s.id));
                    continue;
                }
            }
        } else {
            match StoreKey::project(&s.id) {
                Ok(k) => k,
                Err(e) => {
                    report.warnings.push(format!("store {}: {e}", s.id));
                    continue;
                }
            }
        };
        let Some(target) = super::stores::target_for(&key, registry).await? else {
            report.warnings.push(format!(
                "store {}: no checkout or hosted copy on this machine, not reindexed",
                s.id
            ));
            continue;
        };
        let store = match MemoryStore::open_target(&target, OpenMode::ReadWrite).await {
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
        let options = ReindexOptions {
            force: true,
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
    }
    Ok(report)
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

/// Inside a store's directory: the LanceDB directory (its tables are dumped
/// apart) and a server's numbered feed.
fn skip_in_store(rel: &Path) -> bool {
    let mut parts = rel.components().map(|c| c.as_os_str());
    match (parts.next(), parts.next(), parts.next()) {
        (Some(a), None, None) => a == "lancedb",
        (Some(a), Some(b), None) => a == "oplog" && b == "feed",
        _ => false,
    }
}

fn is_lock_file(rel: &Path) -> bool {
    rel.extension().is_some_and(|e| e == "lock")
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

/// Copy one file, refusing to replace one, keeping its permission bits.
fn copy_file(src: &Path, dst: &Path, stats: &mut CopyStats) -> Result<()> {
    let mut input = match std::fs::File::open(src) {
        Ok(f) => f,
        // Removed between the listing and the open (a rotated log).
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e).with_context(|| format!("opening {}", src.display())),
    };
    let perms = input.metadata()?.permissions();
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

fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("creating {}", path.display()))?;
    f.write_all(bytes)?;
    f.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests;
