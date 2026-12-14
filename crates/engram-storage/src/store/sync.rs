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
use crate::oplog::{convert, FoldCache, OpLog, OplogOptions, StoreState};
use crate::paths;
use engram_types::sync::{Op, OpBody, StoreKey};
use engram_types::Memory;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};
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

    /// Append the ops that make the fold equal `posts`, and return the
    /// memories to write: each one as the fold now materializes it
    /// ([`convert::materialize`]), so the file this replica writes is the
    /// file every other replica writes from the same ops. A memory the fold
    /// holds as deleted is returned as given. Caller holds the store's
    /// write lock.
    ///
    /// A post that changes its memory's visibility can change the files of
    /// the memories linked with it (suppression and mirrors): those are in
    /// [`Recorded::neighbours`], for the caller to write too. Only then is
    /// the store scanned for them, so an ordinary write pays nothing.
    pub fn record_writes(&self, posts: &[Memory]) -> Result<Recorded> {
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
            let mut moved: BTreeSet<String> = BTreeSet::new();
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
                if let Some(v) = visibility_of(cache.state(), &post.id) {
                    if serde_json::to_value(post.visibility).ok().as_ref() != Some(&v) {
                        moved.insert(post.id.clone());
                    }
                }
                bodies.extend(convert::write_ops(cache.state(), post)?);
            }
            let neighbours = if moved.is_empty() {
                self.append(cache, bodies)?;
                Vec::new()
            } else {
                let written: BTreeSet<&str> = posts.iter().map(|p| p.id.as_str()).collect();
                changed_files(cache, moved, |cache| self.append(cache, bodies).map(|_| ()))?
                    .into_iter()
                    .filter(|a| !written.contains(a.id.as_str()))
                    .collect()
            };
            Ok(Recorded {
                posts: posts
                    .iter()
                    .map(|post| canonical(cache.state(), post))
                    .collect(),
                neighbours,
            })
        })
    }

    /// Fold ops received from another replica into the log and return what
    /// changed on disk: for every memory whose materialized file differs
    /// from before, its new content, or that it is gone. Caller holds the
    /// store's write lock.
    pub fn apply_received(&self, ops: &[Op]) -> Result<Vec<Applied>> {
        if ops.is_empty() {
            return Ok(Vec::new());
        }
        self.with_fold(|cache| {
            let touched: BTreeSet<String> = ops
                .iter()
                .filter_map(|o| o.body.mem().map(str::to_string))
                .collect();
            changed_files(cache, touched, |cache| {
                // A duplicate of an op already in the log is appended again
                // and folds to nothing (the fold is idempotent); reads drop
                // it.
                self.log.append_received(ops)?;
                cache.apply_all(ops);
                Ok(())
            })
        })
    }

    /// Append a `delete` for each id the fold does not already hold as
    /// deleted, and return the other memories whose files the deletes
    /// change (a mirror of a deleted owner, a shared memory's reference to
    /// a deleted one), for the caller to write. Caller holds the store's
    /// write lock.
    pub fn record_deletes(&self, ids: &[String]) -> Result<Vec<Applied>> {
        self.with_fold(|cache| {
            let bodies: Vec<OpBody> = ids
                .iter()
                .filter(|id| !cache.state().deleted.contains_key(*id))
                .map(|id| OpBody::Delete { mem: id.clone() })
                .collect();
            if bodies.is_empty() {
                return Ok(Vec::new());
            }
            let touched: BTreeSet<String> = ids.iter().cloned().collect();
            Ok(changed_files(cache, touched.clone(), |cache| {
                self.append(cache, bodies).map(|_| ())
            })?
            .into_iter()
            .filter(|a| !touched.contains(&a.id))
            .collect())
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

/// What [`StoreSync::record_writes`] returns.
#[derive(Debug)]
pub struct Recorded {
    /// The posts as the fold materializes them, in the order given.
    pub posts: Vec<Memory>,
    /// Other memories whose files the write changed.
    pub neighbours: Vec<Applied>,
}

/// Run `mutate` on the fold and return every memory whose materialized
/// file it changed, among `touched` and the memories linked with them.
///
/// A memory whose visibility changed can change the file of every memory
/// it is linked with (suppression and mirrors), so those are compared too;
/// that needs a scan of the store, done only for the memories linked
/// before the change and, when a visibility changed, after it.
fn changed_files(
    cache: &mut FoldCache,
    mut touched: BTreeSet<String>,
    mutate: impl FnOnce(&mut FoldCache) -> Result<()>,
) -> Result<Vec<Applied>> {
    // Neighbours before the change (a link the change removes is no longer
    // visible after it).
    let mut neighbours = neighbours_of(cache.state(), &touched);
    let mut views: BTreeMap<String, View> = touched
        .union(&neighbours)
        .map(|id| (id.clone(), view(cache.state(), id)))
        .collect();
    mutate(cache)?;
    // Neighbours after the change too: the target of a link the change
    // added (a mirror appears there), and every memory linked with one
    // whose visibility changed. A neighbour found only now has no "before"
    // view and is always rewritten: an unchanged file gets the same bytes,
    // where a missed one would keep a stale link.
    neighbours.extend(neighbours_of(cache.state(), &touched));
    touched.extend(neighbours);
    let mut out = Vec::new();
    for id in touched {
        let before = views.remove(&id).unwrap_or(View::Absent);
        let after = view(cache.state(), &id);
        if before == after {
            continue;
        }
        match after {
            View::Live(m) => out.push(Applied {
                id,
                memory: Some(*m),
            }),
            View::Deleted => out.push(Applied { id, memory: None }),
            // No create yet, or a field that does not parse: the file stays
            // as it is.
            View::Absent => {}
        }
    }
    Ok(out)
}

/// One memory whose file an apply changed.
#[derive(Debug)]
pub struct Applied {
    pub id: String,
    /// The memory to write, or `None`: the memory is deleted.
    pub memory: Option<Memory>,
}

/// A memory as the fold materializes it, compared by its JSON form (a
/// `Memory` has no `PartialEq`).
#[derive(Debug)]
enum View {
    /// Not in the fold, or not readable as a memory.
    Absent,
    Deleted,
    Live(Box<Memory>),
}

impl PartialEq for View {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (View::Absent, View::Absent) | (View::Deleted, View::Deleted) => true,
            (View::Live(a), View::Live(b)) => {
                serde_json::to_value(a).ok() == serde_json::to_value(b).ok()
            }
            _ => false,
        }
    }
}

fn view(state: &StoreState, id: &str) -> View {
    if state.deleted.contains_key(id) {
        return View::Deleted;
    }
    match convert::materialize(state, id) {
        Ok(m) => View::Live(Box::new(m)),
        Err(_) => View::Absent,
    }
}

fn visibility_of(state: &StoreState, id: &str) -> Option<Value> {
    state
        .memories
        .get(id)
        .and_then(|m| m.fields.get("visibility"))
        .map(|l| l.val.clone())
}

/// Memories whose materialized file can depend on one of `ids`: those
/// that name one of them (links, `supersedes`, `superseded_by`), and those
/// one of them names.
fn neighbours_of(state: &StoreState, ids: &BTreeSet<String>) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for (mid, st) in state.live() {
        let names = |t: &str| ids.contains(t);
        let mut hit = false;
        for (key, _) in st.present_links() {
            if key.store.is_none() {
                if names(&key.to) {
                    hit = true;
                }
                if ids.contains(mid) {
                    out.insert(key.to.clone());
                }
            }
        }
        for s in st.set_elems("supersedes") {
            if names(s) {
                hit = true;
            }
            if ids.contains(mid) {
                out.insert(s.to_string());
            }
        }
        if let Some(Value::String(s)) = st.fields.get("superseded_by").map(|l| &l.val) {
            if names(s) {
                hit = true;
            }
            if ids.contains(mid) {
                out.insert(s.clone());
            }
        }
        if hit {
            out.insert(mid.clone());
        }
    }
    for id in ids {
        out.remove(id);
    }
    out
}

/// The memory to write for `post` after its ops were appended.
fn canonical(state: &StoreState, post: &Memory) -> Memory {
    if state.deleted.contains_key(&post.id) {
        return post.clone();
    }
    match convert::materialize(state, &post.id) {
        Ok(m) => m,
        Err(e) => {
            tracing::warn!(
                "memory {}: the op log does not materialize it ({e}); writing it as given",
                post.id
            );
            post.clone()
        }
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
