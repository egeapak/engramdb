//! Op production at the write chokepoints (§6.5 of the server plan).
//!
//! When sync is on for a store, a writable open attaches its op log
//! ([`StoreSync`]). Every memory write then appends the ops that describe it
//! **before** the file is written, under the store's write lock:
//!
//! 1. diff the memory as it will be written against the fold
//!    ([`crate::oplog::convert::diff_ops`]),
//! 2. append the ops (one `fsync`),
//! 3. write the file and the index row, as without sync.
//!
//! A write whose memory already equals the fold appends nothing, so a
//! rewrite in another layout (`migrate`, `rollback`) or a consolidation of
//! an unchanged memory produces no op. Read-only opens (the dashboard) never
//! attach a log.
//!
//! A failed append fails the write before the file changes. The fold can
//! get ahead of the file (declared): by a crash after the append and before
//! the file write, by a batch write (`update_batch_with`,
//! `delete_batch_if`) whose ops are appended for the whole batch before one
//! of its file writes fails, and later by ops received from other devices.
//! The next write of that memory diffs its file's content against the
//! fold, so the file's values win again where they differ. The
//! external-change scan (server plan §6.6) reconciles files with the fold.
//! Files written outside these paths (`ops::repair`'s personal-file copy)
//! produce no ops until that scan sees them.
//!
//! The registry below keeps one fold per store for the life of the process,
//! and the first open's log options win until restart (declared).
//!
//! The fold is kept per log and per process ([`FoldCache`] in a process-wide
//! map), so a long-running process (MCP, the daemon) reads only the ops
//! added since its last write. A one-shot CLI process folds the log once.

use crate::error::Result;
use crate::oplog::{convert, FoldCache, OpLog, OplogOptions};
use crate::paths;
use engram_types::sync::{Op, OpBody, StoreKey};
use engram_types::Memory;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

/// One store's op log and its cached fold.
#[derive(Debug)]
pub struct StoreSync {
    log: OpLog,
    cache: Mutex<FoldCache>,
}

/// Process-wide: one [`StoreSync`] per log directory, so every
/// `MemoryStore` opened on a store in this process shares one fold.
fn registry() -> &'static Mutex<HashMap<PathBuf, Arc<StoreSync>>> {
    static MAP: OnceLock<Mutex<HashMap<PathBuf, Arc<StoreSync>>>> = OnceLock::new();
    MAP.get_or_init(Default::default)
}

impl StoreSync {
    /// The shared handle for `log`'s directory, creating it on first use.
    /// A second log handle for a directory already registered reuses the
    /// first one's fold (the options of the first handle win).
    pub fn shared(log: OpLog) -> Arc<StoreSync> {
        let mut map = registry().lock().unwrap_or_else(|e| e.into_inner());
        map.entry(log.dir().to_path_buf())
            .or_insert_with(|| {
                Arc::new(StoreSync {
                    log,
                    cache: Mutex::new(FoldCache::new()),
                })
            })
            .clone()
    }

    /// A handle with its own fold, not shared with other opens in this
    /// process (tests use it to stand in for another process).
    pub fn unshared(log: OpLog) -> Arc<StoreSync> {
        Arc::new(StoreSync {
            log,
            cache: Mutex::new(FoldCache::new()),
        })
    }

    pub fn log(&self) -> &OpLog {
        &self.log
    }

    /// Run `f` on the fold, refreshed from the log first.
    pub fn with_fold<T>(&self, f: impl FnOnce(&mut FoldCache) -> Result<T>) -> Result<T> {
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Err(e) = self.log.refresh(&mut cache) {
            cache.invalidate();
            return Err(e);
        }
        f(&mut cache)
    }

    /// Append the ops that make the fold equal `posts`. Caller holds the
    /// store's write lock.
    pub fn record_writes(&self, posts: &[Memory]) -> Result<Vec<Op>> {
        self.with_fold(|cache| {
            let mut bodies: Vec<OpBody> = Vec::new();
            // A batch may list one id twice (`create_batch`: the later
            // write wins). Only the last copy is the file, so only it is
            // diffed.
            let last: HashMap<&str, usize> = posts
                .iter()
                .enumerate()
                .map(|(i, p)| (p.id.as_str(), i))
                .collect();
            for (i, post) in posts.iter().enumerate() {
                if last.get(post.id.as_str()) != Some(&i) {
                    continue;
                }
                if let Some(at) = cache.state().deleted.get(&post.id) {
                    // Deletes are final (§6.8): the fold ignores every later
                    // op for this id, so the file stays local.
                    tracing::warn!(
                        "memory {} was deleted in the op log at {at}; this write stays \
                         on this machine and is not replicated",
                        post.id
                    );
                    continue;
                }
                bodies.extend(convert::diff_ops(
                    cache.state().memories.get(&post.id),
                    post,
                )?);
            }
            self.append(cache, bodies)
        })
    }

    /// Append a `delete` for each id the fold does not already hold as
    /// deleted. Caller holds the store's write lock.
    pub fn record_deletes(&self, ids: &[String]) -> Result<Vec<Op>> {
        self.with_fold(|cache| {
            let bodies = ids
                .iter()
                .filter(|id| !cache.state().deleted.contains_key(*id))
                .map(|id| OpBody::Delete { mem: id.clone() })
                .collect();
            self.append(cache, bodies)
        })
    }

    fn append(&self, cache: &mut FoldCache, bodies: Vec<OpBody>) -> Result<Vec<Op>> {
        if bodies.is_empty() {
            return Ok(Vec::new());
        }
        let ops = self.log.append_local(bodies)?;
        cache.apply_all(&ops);
        Ok(ops)
    }
}

/// The store key of a store with this id.
pub fn store_key(project_id: &str) -> Result<StoreKey> {
    let key = if project_id == paths::GLOBAL_PROJECT_ID {
        Ok(StoreKey::global())
    } else if paths::is_group_id(project_id) {
        StoreKey::group(project_id)
    } else {
        StoreKey::project(project_id)
    };
    key.map_err(crate::error::StorageError::Validation)
}

/// Whether the global settings turn sync on for this store, and the log
/// options to open it with. `None`: no log for this store.
///
/// Sync is on when `[sync] enabled` says so, else when `[remote] url` is
/// set, and always in a server process (it applies every device's ops).
/// Then a project store needs `[sync] shared` or `personal`, the global
/// store `[sync] global`, a group `[sync] groups`, and a project its
/// `[sync.projects."<id>"] enabled` (default on).
pub fn sync_options(project_id: &str, global: &engram_types::GlobalConfig) -> Option<OplogOptions> {
    let server = crate::config::security_profile() == engram_types::SecurityProfile::Server;
    let sync = &global.sync;
    if !server && !sync.is_enabled(&global.remote) {
        return None;
    }
    let kind_on = if project_id == paths::GLOBAL_PROJECT_ID {
        sync.global
    } else if paths::is_group_id(project_id) {
        sync.groups
    } else {
        (sync.shared || sync.personal) && sync.projects.get(project_id).is_none_or(|p| p.enabled)
    };
    if !kind_on {
        return None;
    }
    Some(OplogOptions {
        segment_bytes: sync.segment_bytes,
        keep_ops_days: sync.keep_ops_days,
        keep_unacked_local: !server && global.remote.url.is_some(),
    })
}

/// Open the op log of the store with this id, as this device, when the
/// global settings turn sync on for it.
pub fn open_for(
    project_id: &str,
    global: &engram_types::GlobalConfig,
) -> Result<Option<Arc<StoreSync>>> {
    let Some(opts) = sync_options(project_id, global) else {
        return Ok(None);
    };
    let key = store_key(project_id)?;
    let dir = crate::oplog::oplog_dir(&key)?;
    let device = crate::oplog::load_or_create_device_id(&crate::oplog::device_id_path()?)?;
    let log = OpLog::open(&dir, key, device, opts)?;
    Ok(Some(StoreSync::shared(log)))
}
