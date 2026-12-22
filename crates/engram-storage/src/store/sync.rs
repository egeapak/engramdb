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
use crate::oplog::{convert, FoldCache, MemoryState, OpLog, OplogOptions, StoreState};
use crate::paths;
use crate::state_file;
use engram_types::sync::{Op, OpBody, StoreKey};
use engram_types::Memory;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// One store's op log and its cached fold.
#[derive(Debug)]
pub struct StoreSync {
    log: OpLog,
    cache: Mutex<FoldCache>,
    /// When the fold was last used, in ms since [`epoch`].
    used_ms: AtomicU64,
    /// The checkout (as its path was given) this process last saw stamped
    /// as the log's owner, with the stamp file's version then
    /// ([`StampVersion`], [`Self::owner_settled`]): a local write re-checks
    /// it with one stat.
    settled: Mutex<Option<(PathBuf, StampKey)>>,
}

/// The process's reference instant for [`StoreSync::used_ms`].
fn epoch() -> Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

fn now_ms() -> u64 {
    u64::try_from(epoch().elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// Drop the cached fold of every store whose fold was not used for `idle`,
/// and return how many were dropped. The next write to such a store folds
/// its log again from disk (a full read), which the log on disk makes
/// exact: the fold holds nothing the log does not. A fold in use (its lock
/// held) is skipped.
///
/// A long-running process that writes to many stores (the network server)
/// otherwise keeps every fold it ever built: about 9 KiB per memory,
/// measured on 20 stores × 1,000 memories (~190 MiB of heap).
pub fn release_idle_folds(idle: Duration) -> usize {
    let entries: Vec<Arc<StoreSync>> = registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .cloned()
        .collect();
    let now = now_ms();
    let idle_ms = u64::try_from(idle.as_millis()).unwrap_or(u64::MAX);
    let mut released = 0;
    for sync in entries {
        if now.saturating_sub(sync.used_ms.load(Ordering::Relaxed)) < idle_ms {
            continue;
        }
        let Ok(mut cache) = sync.cache.try_lock() else {
            continue;
        };
        if cache.is_primed() {
            cache.invalidate();
            released += 1;
        }
    }
    released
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
                    used_ms: AtomicU64::new(now_ms()),
                    settled: Mutex::new(None),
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
            used_ms: AtomicU64::new(now_ms()),
            settled: Mutex::new(None),
        })
    }

    pub fn log(&self) -> &OpLog {
        &self.log
    }

    /// Run `f` on the fold, refreshed from the log first.
    pub fn with_fold<T>(&self, f: impl FnOnce(&mut FoldCache) -> Result<T>) -> Result<T> {
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        self.used_ms.store(now_ms(), Ordering::Relaxed);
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
        // A memory whose received version could not be written to its file
        // (still pending after the repair): the file is behind the fold, and
        // diffing it would revert the received change on every replica.
        if let PendingRead::Found(p) = self.read_pending()? {
            if let Some(id) = posts
                .iter()
                .map(|m| &m.id)
                .find(|id| p.ids.contains(*id) || p.replaced.contains(*id))
            {
                return Err(crate::error::StorageError::Validation(format!(
                    "memory {id}: the op log's version of it could not be written to its file \
                     (see the earlier warning); fix that and run `engramdb sync` or \
                     `engramdb reindex` before changing it here"
                )));
            }
        }
        // Before this device ever pushed (or, on a server, before the feed
        // took any op of its own), a memory the fold does not know is one
        // found on disk (or written before the first sync): its ops are
        // stamped at its `updated_at` (§6.11), so an old copy does not beat
        // a newer edit of the same memory on another replica.
        let stamp_initial = self.log.cursors()?.acked_local.is_none();
        self.with_fold(|cache| {
            let mut bodies: Vec<(Option<u64>, OpBody)> = Vec::new();
            // A batch may list one id twice (`create_batch`: the later
            // write wins). Only the last copy is the file, so only it is
            // diffed.
            let last: HashMap<&str, usize> = posts
                .iter()
                .enumerate()
                .map(|(i, p)| (p.id.as_str(), i))
                .collect();
            let mut moved: BTreeSet<String> = BTreeSet::new();
            let mut baselined: BTreeSet<String> = BTreeSet::new();
            let mut rebased: BTreeSet<String> = BTreeSet::new();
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
                // A git-baselined memory (§6.7): the file is the branch's
                // version, so only what this write changed from it is sent.
                let target = match self.baseline(&post.id)? {
                    Some(Baseline::File(base)) => {
                        baselined.insert(post.id.clone());
                        match convert::materialize(cache.state(), &post.id) {
                            Ok(onto) => convert::rebase_edit(Some(&base), post, &onto)?,
                            // A memory only the branch has (the fold never
                            // saw it): nothing is sent while the file is
                            // the branch's. Once the user changes it, it is
                            // theirs and is sent whole.
                            Err(_) if same_memory(&base, post) => continue,
                            Err(_) => post.clone(),
                        }
                    }
                    Some(Baseline::Absent) => {
                        self.clear_baseline(&post.id)?;
                        post.clone()
                    }
                    // A file edited by hand while a received change to it
                    // was pending (the repair left it alone): only what the
                    // hand edit changed from the version it was made on is
                    // sent, so the received change is kept.
                    None => match self.edit_base(&post.id)? {
                        Some(base) => {
                            rebased.insert(post.id.clone());
                            match convert::materialize(cache.state(), &post.id) {
                                Ok(onto) => convert::rebase_edit(Some(&base), post, &onto)?,
                                Err(_) => post.clone(),
                            }
                        }
                        None => post.clone(),
                    },
                };
                if let Some(v) = visibility_of(cache.state(), &post.id) {
                    if serde_json::to_value(target.visibility).ok().as_ref() != Some(&v) {
                        moved.insert(post.id.clone());
                    }
                }
                let unknown = !cache
                    .state()
                    .memories
                    .get(&post.id)
                    .is_some_and(MemoryState::exists);
                let stamp = (stamp_initial && unknown)
                    .then(|| u64::try_from(post.updated_at.timestamp_millis()).ok())
                    .flatten();
                bodies.extend(
                    convert::write_ops(cache.state(), &target)?
                        .into_iter()
                        .map(|b| (stamp, b)),
                );
            }
            let neighbours = if moved.is_empty() {
                self.append_stamped(cache, bodies)?;
                Vec::new()
            } else {
                let written: BTreeSet<&str> = posts.iter().map(|p| p.id.as_str()).collect();
                changed_files(cache, moved, |cache, _| {
                    self.append_stamped(cache, bodies).map(|_| ())
                })?
                .into_iter()
                .filter(|a| !written.contains(a.id.as_str()))
                .collect()
            };
            for id in &rebased {
                self.clear_edit_base(id)?;
            }
            // A baselined memory's file stays the branch's version plus
            // this write, and becomes the new baseline.
            for post in posts {
                if baselined.contains(&post.id) {
                    let written = convert::strip_hidden(cache.state(), post.clone());
                    self.set_baseline(&post.id, &Baseline::File(Box::new(written)))?;
                }
            }
            Ok(Recorded {
                posts: posts
                    .iter()
                    .map(|post| {
                        if baselined.contains(&post.id) {
                            // The branch's file plus this write, without a
                            // name the shared file may not carry.
                            convert::strip_hidden(cache.state(), post.clone())
                        } else {
                            canonical(cache.state(), post)
                        }
                    })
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
            changed_files(cache, touched, |cache, views| {
                // Before the ops are durable, so is the list of files they
                // may change (SS-1): an apply cut short after the append is
                // finished by `MemoryStore::materialize_pending_locked`
                // before anything else reads the files against the fold.
                // Each memory's version before the change goes with it: a
                // file edited by hand before the repair is rebased on it.
                let pending = Pending {
                    ids: views.keys().cloned().collect(),
                    bases: views
                        .iter()
                        .filter_map(|(id, v)| match v {
                            View::Live(m) => Some((id.clone(), (**m).clone())),
                            _ => None,
                        })
                        .collect(),
                    ..Default::default()
                };
                self.mark_pending(&pending, cache.state())?;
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
            for id in ids {
                self.clear_baseline(id)?;
                self.clear_edit_base(id)?;
            }
            let touched: BTreeSet<String> = ids.iter().cloned().collect();
            Ok(changed_files(cache, touched.clone(), |cache, _| {
                self.append(cache, bodies).map(|_| ())
            })?
            .into_iter()
            .filter(|a| !touched.contains(&a.id))
            .collect())
        })
    }

    /// Change the memory `id` as the fold holds it, and return the memories
    /// whose file that changes. Caller holds the store's write lock.
    pub(super) fn record_change(
        &self,
        id: &str,
        f: impl FnOnce(&mut Memory),
    ) -> Result<Vec<Applied>> {
        self.with_fold(|cache| {
            let mut post = convert::materialize(cache.state(), id)?;
            f(&mut post);
            post.mark_updated();
            let bodies = convert::write_ops(cache.state(), &post)?;
            changed_files(cache, BTreeSet::from([id.to_string()]), |cache, _| {
                self.append(cache, bodies).map(|_| ())
            })
        })
    }

    fn baseline_path(&self, id: &str, ext: &str) -> Option<PathBuf> {
        self.per_memory_path("git_baseline", id, ext)
    }

    fn per_memory_path(&self, dir: &str, id: &str, ext: &str) -> Option<PathBuf> {
        let ok = !id.is_empty()
            && id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
        ok.then(|| self.log.dir().join(dir).join(format!("{id}.{ext}")))
    }

    /// The git baseline of a memory (§6.7), if the scan recorded one.
    pub fn baseline(&self, id: &str) -> Result<Option<Baseline>> {
        let (Some(file), Some(absent)) = (
            self.baseline_path(id, "json"),
            self.baseline_path(id, "absent"),
        ) else {
            return Ok(None);
        };
        if let Some(text) = state_file::read_state_file(&file)? {
            return Ok(Some(Baseline::File(Box::new(serde_json::from_str(&text)?))));
        }
        if state_file::read_state_bytes(&absent)?.is_some() {
            return Ok(Some(Baseline::Absent));
        }
        Ok(None)
    }

    /// The memories git took out of the checkout ([`Baseline::Absent`]) that
    /// are still live, by id. One whose file is back in `project_dir` since
    /// the last scan is left out.
    pub fn absent_memories(
        &self,
        project_dir: &Path,
        project_id: &str,
    ) -> Result<Vec<AbsentMemory>> {
        let entries = match std::fs::read_dir(self.log.dir().join("git_baseline")) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e.into()),
        };
        let mut ids = BTreeSet::new();
        for entry in entries {
            let name = entry?.file_name();
            let Some(id) = name.to_str().and_then(|n| n.strip_suffix(".absent")) else {
                continue;
            };
            if matches!(self.baseline(id)?, Some(Baseline::Absent)) {
                ids.insert(id.to_string());
            }
        }
        if !ids.is_empty() {
            let here = super::absent::ids_with_a_file(project_dir, project_id)?;
            ids.retain(|id| !here.contains(id));
        }
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        self.with_fold(|cache| {
            let state = cache.state();
            let live: std::collections::HashSet<&String> = state.live().map(|(id, _)| id).collect();
            Ok(ids
                .into_iter()
                .filter(|id| live.contains(id))
                .map(|id| AbsentMemory {
                    summary: convert::materialize(state, &id).ok().map(|m| m.summary),
                    id,
                })
                .collect())
        })
    }

    /// Record a memory's git baseline.
    pub fn set_baseline(&self, id: &str, baseline: &Baseline) -> Result<()> {
        let (Some(file), Some(absent)) = (
            self.baseline_path(id, "json"),
            self.baseline_path(id, "absent"),
        ) else {
            tracing::warn!("memory id {id:?} cannot name a baseline file; its change replicates");
            return Ok(());
        };
        if let Some(dir) = file.parent() {
            paths::ensure_private_dir(dir)?;
        }
        match baseline {
            Baseline::File(m) => {
                state_file::write_state_file(&file, &serde_json::to_string(m)?)?;
                self.clear_edit_base(id)?;
                remove_if_present(&absent)
            }
            Baseline::Absent => {
                state_file::write_state_file(&absent, "")?;
                remove_if_present(&file)
            }
        }
    }

    /// Forget a memory's git baseline: its file follows the fold again.
    pub fn clear_baseline(&self, id: &str) -> Result<()> {
        for ext in ["json", "absent"] {
            if let Some(p) = self.baseline_path(id, ext) {
                remove_if_present(&p)?;
            }
        }
        Ok(())
    }

    /// The version a file was edited by hand from while a received change
    /// to it was pending ([`MemoryStore::materialize_pending_locked`] left
    /// the file alone). The next write of the memory sends only what the
    /// file changed from it.
    pub fn edit_base(&self, id: &str) -> Result<Option<Memory>> {
        let Some(path) = self.per_memory_path("edit_base", id, "json") else {
            return Ok(None);
        };
        match state_file::read_state_file(&path)? {
            None => Ok(None),
            Some(text) => match serde_json::from_str(&text) {
                Ok(m) => Ok(Some(m)),
                Err(e) => {
                    tracing::warn!(
                        "{}: unreadable ({e}); the file's edit is sent whole",
                        path.display()
                    );
                    Ok(None)
                }
            },
        }
    }

    /// Record [`Self::edit_base`].
    pub fn set_edit_base(&self, id: &str, base: &Memory) -> Result<()> {
        let Some(path) = self.per_memory_path("edit_base", id, "json") else {
            return Ok(());
        };
        if let Some(dir) = path.parent() {
            paths::ensure_private_dir(dir)?;
        }
        state_file::write_state_file(&path, &serde_json::to_string(base)?)
    }

    /// Forget [`Self::edit_base`].
    pub fn clear_edit_base(&self, id: &str) -> Result<()> {
        match self.per_memory_path("edit_base", id, "json") {
            Some(p) => remove_if_present(&p),
            None => Ok(()),
        }
    }

    /// Forget what the previous owning checkout's scans recorded about its
    /// working tree (every memory's git baseline and edit base, and the
    /// reflog position).
    pub fn forget_checkout_state(&self) -> Result<()> {
        for dir in ["git_baseline", "edit_base"] {
            match std::fs::remove_dir_all(self.log.dir().join(dir)) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e.into()),
            }
        }
        remove_if_present(&self.log.dir().join("git_reflog.edits"))?;
        remove_if_present(&self.log.dir().join("git_stashes"))?;
        remove_if_present(&self.log.dir().join("git_reflog"))
    }

    /// [`Self::forget_checkout_state`] once per take-over: keyed on the
    /// stamp being replaced (`materialize_pending.forgot` holds the stamp it
    /// was run for). A take-over whose first scan stops before it stamps
    /// does not wipe, on its next try, what that scan already recorded for
    /// this checkout. Returns whether it forgot.
    pub fn forget_checkout_state_once(&self) -> Result<bool> {
        let stamp = state_file::read_state_file(&self.pending_era_path())?.unwrap_or_default();
        let marker = self.log.dir().join(FORGOT_FILE);
        if state_file::read_state_file(&marker)?.as_deref() == Some(stamp.as_str()) {
            return Ok(false);
        }
        self.forget_checkout_state()?;
        state_file::write_state_file(&marker, &stamp)?;
        Ok(true)
    }

    /// Where the HEAD reflog ended at the last scan that judged every
    /// missing file (its length and last line; see `git_rule::HeadLog`).
    pub fn reflog_position(&self) -> Result<Option<String>> {
        state_file::read_state_file(&self.log.dir().join("git_reflog"))
    }

    /// Record where the HEAD reflog ends, for the next scan.
    pub fn set_reflog_position(&self, position: &str) -> Result<()> {
        state_file::write_state_file(&self.log.dir().join("git_reflog"), position)
    }

    /// The stashes there were at the scan [`Self::reflog_position`] names,
    /// by commit. `None` before the first scan of a binary that records them.
    pub fn known_stashes(&self) -> Result<Option<std::collections::HashSet<String>>> {
        let text = state_file::read_state_file(&self.log.dir().join("git_stashes"))?;
        Ok(text.map(|t| t.lines().map(str::to_string).collect()))
    }

    pub fn set_known_stashes(&self, stashes: &std::collections::HashSet<String>) -> Result<()> {
        let mut lines: Vec<&str> = stashes.iter().map(String::as_str).collect();
        lines.sort_unstable();
        let path = self.log.dir().join("git_stashes");
        state_file::write_state_file(&path, &lines.join("\n"))
    }

    /// Where the HEAD reflog ended at the last scan, also one that held
    /// deletes back: the position changed files are judged from. `None`
    /// before the first scan of a binary that records it; the later of this
    /// and [`Self::reflog_position`] counts (an older binary moves only
    /// that one).
    pub fn edit_reflog_position(&self) -> Result<Option<String>> {
        state_file::read_state_file(&self.log.dir().join("git_reflog.edits"))
    }

    pub fn set_edit_reflog_position(&self, position: &str) -> Result<()> {
        state_file::write_state_file(&self.log.dir().join("git_reflog.edits"), position)
    }

    /// Which memories the fold holds live (with whether each is shared) and
    /// which as deleted.
    pub fn fold_summary(&self) -> Result<FoldSummary> {
        self.with_fold(|cache| {
            let state = cache.state();
            Ok(FoldSummary {
                live: state
                    .live()
                    .map(|(id, st)| (id.clone(), convert::is_shared(st)))
                    .collect(),
                deleted: state.deleted.keys().cloned().collect(),
            })
        })
    }

    /// [`Self::append`] with optional earlier stamps
    /// ([`OpLog::append_local_stamped`]).
    fn append_stamped(
        &self,
        cache: &mut FoldCache,
        bodies: Vec<(Option<u64>, OpBody)>,
    ) -> Result<Vec<Op>> {
        if bodies.iter().all(|(s, _)| s.is_none()) {
            return self.append(cache, bodies.into_iter().map(|(_, b)| b).collect());
        }
        let ops = self.log.append_local_stamped(bodies)?;
        cache.apply_all(&ops);
        Ok(ops)
    }

    /// Replace this device's log with the server's snapshot plus its own
    /// unacknowledged ops (`OpLog::rebootstrap`), and return every memory
    /// whose materialized file changed, and the ops to push. Caller holds
    /// the store's write lock, and writes the files.
    pub fn rebootstrap(
        &self,
        server: crate::oplog::Snapshot,
        pulled_seq: u64,
    ) -> Result<(Vec<Applied>, Vec<Op>)> {
        let (out, outcome) = self.replace_log(|log| log.rebootstrap(server, pulled_seq))?;
        Ok((out, outcome.unacked))
    }

    /// Rewind the log to its state at `cut` (`OpLog::rewind_to`), and
    /// return every memory whose materialized file changed. Caller holds
    /// the store's write lock, and writes the files.
    pub fn rewind(&self, cut: engram_types::sync::Hlc) -> Result<Vec<Applied>> {
        Ok(self.replace_log(|log| log.rewind_to(cut))?.0)
    }

    /// Run `change` on the log, which replaces its state, and return the
    /// memories whose materialized file differs from before.
    fn replace_log<T>(
        &self,
        change: impl FnOnce(&OpLog) -> Result<T>,
    ) -> Result<(Vec<Applied>, T)> {
        self.with_fold(|cache| {
            let ids_of = |st: &StoreState| -> BTreeSet<String> {
                st.memories
                    .keys()
                    .chain(st.deleted.keys())
                    .cloned()
                    .collect()
            };
            let before_ids = ids_of(cache.state());
            let mut views: BTreeMap<String, View> = before_ids
                .iter()
                .map(|id| (id.clone(), view(cache.state(), id)))
                .collect();
            // Every file may change (SS-1): see `apply_received`.
            self.mark_pending(
                &Pending {
                    replaced: before_ids.clone(),
                    ..Default::default()
                },
                cache.state(),
            )?;
            let outcome = change(&self.log)?;
            cache.invalidate();
            self.log.refresh(cache)?;
            let mut out = Vec::new();
            for id in before_ids.union(&ids_of(cache.state())) {
                let before = views.remove(id).unwrap_or(View::Absent);
                let after = view(cache.state(), id);
                if before == after {
                    continue;
                }
                let before = match before {
                    View::Live(m) => Some(*m),
                    _ => None,
                };
                match after {
                    View::Live(m) => out.push(Applied {
                        id: id.clone(),
                        before,
                        memory: Some(*m),
                    }),
                    View::Deleted => out.push(Applied {
                        id: id.clone(),
                        before,
                        memory: None,
                    }),
                    // A memory the new state has never heard of (created
                    // after a rewind's cut, or missing from a followed
                    // server): its file goes, or the next external-change
                    // scan would send it as new. One the state holds but
                    // cannot materialize (a field that does not parse)
                    // keeps its file.
                    View::Absent if !cache.state().memories.contains_key(id) => out.push(Applied {
                        id: id.clone(),
                        before,
                        memory: None,
                    }),
                    View::Absent => {}
                }
            }
            Ok((out, outcome))
        })
    }

    fn pending_path(&self) -> PathBuf {
        self.log.dir().join(PENDING_FILE)
    }

    /// Record, durably, that the files of `add`'s memories are about to be
    /// written from the fold, merged with a record an earlier apply left
    /// (whose bases are kept: they are older). A record that does not
    /// parse is replaced by one that names every memory of `state` (a full
    /// repair; warned). Caller holds the fold.
    fn mark_pending(&self, add: &Pending, state: &StoreState) -> Result<()> {
        let mut p = match self.read_pending()? {
            PendingRead::None => Pending::default(),
            PendingRead::Found(p) => p,
            PendingRead::Malformed => full_repair(state),
        };
        p.ids.extend(add.ids.iter().cloned());
        p.replaced.extend(add.replaced.iter().cloned());
        for (id, m) in &add.bases {
            p.bases.entry(id.clone()).or_insert_with(|| m.clone());
        }
        self.replace_pending(&p)
    }

    fn pending_era_path(&self) -> PathBuf {
        self.log.dir().join(PENDING_ERA_FILE)
    }

    /// How `checkout`'s next external-change scan runs, read from the
    /// stamp file every time ([`OwnerMode`]).
    pub fn owner_mode(&self, checkout: &Path) -> Result<OwnerMode> {
        let text = state_file::read_state_file(&self.pending_era_path())?;
        let stamped = text
            .as_deref()
            .map(|t| t.trim_end_matches('\n'))
            .filter(|t| !t.is_empty() && *t != "1");
        Ok(match stamped {
            None => OwnerMode::Upgrade,
            Some(p) if Path::new(p) == canonical_checkout(checkout) => OwnerMode::Settled,
            Some(_) => OwnerMode::TakeOver,
        })
    }

    /// Whether `checkout` is the checkout the log's last completed
    /// external-change scan ran for ([`Self::stamp_owner`]), for the local
    /// write path: answered from the cache while the stamp file's version
    /// (size, mtime, and on Unix inode and ctime) is unchanged (one stat),
    /// else from the file.
    pub fn owner_settled(&self, checkout: &Path) -> Result<bool> {
        let key = stamp_key(&self.pending_era_path());
        if let Some((path, k)) = self
            .settled
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            if path == checkout && key.is_some() && *k == key {
                return Ok(true);
            }
        }
        let settled = self.owner_mode(checkout)? == OwnerMode::Settled;
        if settled {
            *self.settled.lock().unwrap_or_else(|e| e.into_inner()) =
                Some((checkout.to_path_buf(), key));
        }
        Ok(settled)
    }

    /// Make the next scan of the checkout the stamp names a take-over
    /// ([`mark_owner_replaced_in`]): its working tree is not the one the
    /// log's git state describes.
    pub fn mark_owner_replaced(&self) -> Result<bool> {
        mark_owner_replaced_in(self.log.dir())
    }

    /// Record that an external-change scan of `checkout` ran to the end
    /// with this log attached: later scans there are not a new owner's.
    pub fn stamp_owner(&self, checkout: &Path) -> Result<()> {
        let canonical = canonical_checkout(checkout);
        state_file::write_state_file(
            &self.pending_era_path(),
            &format!("{}\n", canonical.to_string_lossy()),
        )?;
        let key = stamp_key(&self.pending_era_path());
        *self.settled.lock().unwrap_or_else(|e| e.into_inner()) =
            Some((checkout.to_path_buf(), key));
        Ok(())
    }

    /// Add `ids` to the pending record (a file write that failed): the
    /// repair retries them, and a scan leaves them alone meanwhile.
    pub fn add_pending(&self, ids: BTreeSet<String>) -> Result<()> {
        let mut p = self.pending()?.unwrap_or_default();
        p.ids.extend(ids);
        self.replace_pending(&p)
    }

    /// Replace the pending record by `p` (what is still to write).
    pub fn replace_pending(&self, p: &Pending) -> Result<()> {
        state_file::write_state_file(&self.pending_path(), &serde_json::to_string(p)?)
    }

    fn read_pending(&self) -> Result<PendingRead> {
        match state_file::read_state_file(&self.pending_path())? {
            None => Ok(PendingRead::None),
            Some(text) => match serde_json::from_str(&text) {
                Ok(p) => Ok(PendingRead::Found(p)),
                Err(e) => {
                    tracing::warn!(
                        "{}: does not parse ({e}); every memory is written from the op log \
                         where its file is unchanged since EngramDB wrote it",
                        self.pending_path().display()
                    );
                    Ok(PendingRead::Malformed)
                }
            },
        }
    }

    /// The memories an apply, re-bootstrap or rewind was writing when it
    /// stopped, if one did (SS-1). A record that does not parse names every
    /// memory of the fold (warned): a full repair, which leaves every file
    /// changed outside EngramDB alone, is safe where a guess is not.
    pub fn pending(&self) -> Result<Option<Pending>> {
        match self.read_pending()? {
            PendingRead::None => Ok(None),
            PendingRead::Found(p) => Ok(Some(p)),
            PendingRead::Malformed => self.with_fold(|c| Ok(Some(full_repair(c.state())))),
        }
    }

    /// Forget the pending record: every file it named was written.
    pub fn clear_pending(&self) -> Result<()> {
        remove_if_present(&self.pending_path())
    }

    /// What finishing `pending` writes: each named memory, and each memory
    /// linked with one now, as the fold materializes it (removed when the
    /// fold holds it as deleted, or when a replace named it and the new
    /// state has never heard of it). A memory with a git baseline is left
    /// as it is (its file is the branch's; declared), as is one whose id
    /// cannot name a file.
    pub fn pending_applied(&self, pending: &Pending) -> Result<Vec<Applied>> {
        self.with_fold(|cache| {
            let state = cache.state();
            let mut ids: BTreeSet<String> = pending.ids.union(&pending.replaced).cloned().collect();
            ids.extend(neighbours_of(state, &pending.ids));
            let mut out = Vec::new();
            for id in ids {
                if !engram_types::sync::is_path_safe_id(&id) || self.baseline(&id)?.is_some() {
                    continue;
                }
                let memory = match view(state, &id) {
                    View::Live(m) => Some(*m),
                    View::Deleted => None,
                    View::Absent
                        if pending.replaced.contains(&id) && !state.memories.contains_key(&id) =>
                    {
                        None
                    }
                    View::Absent => continue,
                };
                out.push(Applied {
                    id,
                    before: None,
                    memory,
                });
            }
            Ok(out)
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

/// The pending-materialization record, beside the op log (SS-1).
const PENDING_FILE: &str = "materialize_pending.json";

/// The checkout the log's last completed external-change scan ran for
/// ([`StoreSync::stamp_owner`]; `1` from the binary before it named one).
const PENDING_ERA_FILE: &str = "materialize_pending.since";

/// What [`mark_owner_replaced_in`] appends to the stamp, followed by the
/// time in nanoseconds: no canonical checkout path holds it, so the stamp
/// names no checkout, and each mark is new text, so the take-over it starts
/// forgets the previous working tree's state even when an earlier mark of
/// the same checkout already did (`materialize_pending.forgot`).
const REPLACED_MARK: &str = "\treplaced ";

/// Make the next external-change scan of the op log in `log_dir` a
/// take-over ([`OwnerMode::TakeOver`]) even in the checkout its stamp
/// names, because that checkout's working tree may not be the one the log
/// last scanned: it was cloned again at the same path, or restored from a
/// backup. A settled scan would read every file the new working tree lacks
/// as a delete and every older file as an edit, and send both to every
/// replica; a take-over writes the first from the fold and keeps git-clean
/// ones of the second as git baselines. Durable (the stamp file), so a
/// scan cut short runs as a take-over again; the scan's own stamp ends it.
/// An upgrade stamp (`1`) is marked too. Does nothing with no stamp (that
/// first scan is a new owner's already) or a stamp marked already. Returns
/// whether it changed the stamp.
pub fn mark_owner_replaced_in(log_dir: &Path) -> Result<bool> {
    let path = log_dir.join(PENDING_ERA_FILE);
    let Some(text) = state_file::read_state_file(&path)? else {
        return Ok(false);
    };
    let stamp = text.trim_end_matches('\n');
    if stamp.is_empty() || stamp.contains(REPLACED_MARK) {
        return Ok(false);
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    state_file::write_state_file(&path, &format!("{stamp}{REPLACED_MARK}{nanos}\n"))?;
    Ok(true)
}

/// The checkout `checkout` of this project is about to get a new, empty
/// `.engramdb/`: when its op log last scanned that very path, the next scan
/// is a take-over ([`mark_owner_replaced_in`]), which writes the memories
/// the new directory lacks from the fold. With sync off too: it may be
/// turned on again. A stamp that names another checkout is left alone.
pub fn checkout_made_again(project_id: &str, checkout: &Path) -> Result<()> {
    let log_dir = crate::oplog::oplog_dir(&store_key(project_id)?)?;
    let stamp = state_file::read_state_file(&log_dir.join(PENDING_ERA_FILE))?;
    let here = canonical_checkout(checkout);
    if stamp.is_some_and(|s| Path::new(s.trim_end_matches('\n')) == here) {
        mark_owner_replaced_in(&log_dir)?;
    }
    Ok(())
}

/// The owner stamp whose checkout state a take-over already dropped
/// ([`StoreSync::forget_checkout_state_once`]).
const FORGOT_FILE: &str = "materialize_pending.forgot";

/// How a checkout's next external-change scan runs ([`StoreSync::owner_mode`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OwnerMode {
    /// The stamp names this checkout: the usual rules.
    Settled,
    /// No stamp, or the one from before it named a checkout (`1`): an
    /// upgrade, or sync just turned on, in the same checkout. Its first
    /// scan only writes live memories with no file from the fold, never
    /// sends them as deletes.
    Upgrade,
    /// The stamp names another checkout: this one took the project over.
    /// Its first scan also keeps git-clean committed files that differ from
    /// the fold as git baselines.
    TakeOver,
}

/// What identifies one version of the stamp file: its size and mtime, and
/// on Unix its inode and ctime (a rewrite through a rename gets a new
/// inode, and an in-place rewrite of the same size within the mtime's
/// granularity still moves the ctime). `None` when it cannot be read.
type StampKey = Option<StampVersion>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StampVersion {
    len: u64,
    mtime: std::time::SystemTime,
    #[cfg(unix)]
    ino: u64,
    #[cfg(unix)]
    ctime: (i64, i64),
}

fn stamp_key(path: &Path) -> StampKey {
    let m = std::fs::symlink_metadata(path).ok()?;
    #[cfg(unix)]
    use std::os::unix::fs::MetadataExt;
    Some(StampVersion {
        len: m.len(),
        mtime: m.modified().ok()?,
        #[cfg(unix)]
        ino: m.ino(),
        #[cfg(unix)]
        ctime: (m.ctime(), m.ctime_nsec()),
    })
}

/// How a checkout's path is stamped and compared.
fn canonical_checkout(checkout: &Path) -> PathBuf {
    std::fs::canonicalize(checkout).unwrap_or_else(|_| checkout.to_path_buf())
}

enum PendingRead {
    None,
    Found(Pending),
    Malformed,
}

/// A pending record that names every memory of `state`.
fn full_repair(state: &StoreState) -> Pending {
    Pending {
        replaced: state
            .memories
            .keys()
            .chain(state.deleted.keys())
            .cloned()
            .collect(),
        ..Default::default()
    }
}

/// Memories whose files an apply, re-bootstrap or rewind was about to write
/// from the fold. Written durably before the ops (or the replaced log) are,
/// removed once every file is written; one left behind means the process
/// stopped in between, and the files are finished from the fold before any
/// scan or apply compares them with it.
#[derive(Debug, Default, Clone, serde::Serialize, serde::Deserialize)]
pub struct Pending {
    /// Memories an apply touched, and those linked with them before it.
    #[serde(default)]
    pub ids: BTreeSet<String>,
    /// Every memory of the fold before a re-bootstrap or rewind replaced it.
    #[serde(default)]
    pub replaced: BTreeSet<String>,
    /// Each memory's version before the change, where it was live: a file
    /// edited by hand before the repair is rebased on it
    /// ([`StoreSync::edit_base`]).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub bases: BTreeMap<String, Memory>,
}

/// Two memories with the same JSON form.
fn same_memory(a: &Memory, b: &Memory) -> bool {
    serde_json::to_value(a).ok() == serde_json::to_value(b).ok()
}

/// A memory's git baseline (§6.7): the version git put on disk, which the
/// scan skipped. Local edits are diffed against it and remote changes are
/// patched into the file by field, so neither side's branch content leaks
/// into the other.
#[derive(Debug, Clone)]
pub enum Baseline {
    /// The file as git left it.
    File(Box<Memory>),
    /// Git removed the file (a checkout to a branch without it): no
    /// tombstone was sent.
    Absent,
}

/// A memory that is live in sync and has no file in this checkout
/// ([`StoreSync::absent_memories`]).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct AbsentMemory {
    pub id: String,
    /// `None` when this binary cannot read the memory (a newer binary's).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

fn remove_if_present(path: &Path) -> Result<()> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}

/// [`StoreSync::fold_summary`].
#[derive(Debug, Default)]
pub struct FoldSummary {
    /// Live memories, with whether each is shared.
    pub live: HashMap<String, bool>,
    pub deleted: std::collections::HashSet<String>,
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
    mutate: impl FnOnce(&mut FoldCache, &BTreeMap<String, View>) -> Result<()>,
) -> Result<Vec<Applied>> {
    // Neighbours before the change (a link the change removes is no longer
    // visible after it).
    let mut neighbours = neighbours_of(cache.state(), &touched);
    let about: BTreeSet<String> = touched.union(&neighbours).cloned().collect();
    let mut views: BTreeMap<String, View> = about
        .iter()
        .map(|id| (id.clone(), view(cache.state(), id)))
        .collect();
    mutate(cache, &views)?;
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
        let before = match before {
            View::Live(m) => Some(*m),
            _ => None,
        };
        match after {
            View::Live(m) => out.push(Applied {
                id,
                before,
                memory: Some(*m),
            }),
            View::Deleted => out.push(Applied {
                id,
                before,
                memory: None,
            }),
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
    /// The memory as the fold materialized it before the change, when it
    /// was live: what a git-baselined file is patched from.
    pub before: Option<Memory>,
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
/// `[sync.projects."<id>"] enabled` (default on). On a device a project
/// store also needs both `shared` and `personal` and no `git-only`: its log
/// cannot replicate only some of its memories, so it stays off (warned).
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
        let project = sync.projects.get(project_id);
        let on = (sync.shared || sync.personal) && project.is_none_or(|p| p.enabled);
        // One store's log carries its shared and personal memories alike,
        // and a push does not filter by visibility, so a device cannot
        // honour "only one kind" or `git-only`: it keeps the store off
        // rather than send what the settings say to keep (fail closed).
        let git_only =
            project.is_some_and(|p| p.shared == engram_types::settings::SharedSync::GitOnly);
        if on && !server && (!(sync.shared && sync.personal) || git_only) {
            warn_partial_kinds_once(project_id, git_only);
            false
        } else {
            on
        }
    };
    if !kind_on {
        return None;
    }
    Some(OplogOptions {
        segment_bytes: sync.segment_bytes,
        keep_ops_days: sync.keep_ops_days,
        // Every device keeps its unsent ops, with or without a remote: a
        // remote attached later must still find them (compaction would
        // otherwise fold them into the snapshot, where nothing sends them).
        keep_unacked_local: !server,
    })
}

/// Warn, once per project and process, that a project store does not sync
/// because the settings ask for only some of its memories.
fn warn_partial_kinds_once(project_id: &str, git_only: bool) {
    static WARNED: OnceLock<Mutex<std::collections::HashSet<String>>> = OnceLock::new();
    let first = WARNED
        .get_or_init(Default::default)
        .lock()
        .map(|mut seen| seen.insert(project_id.to_string()))
        .unwrap_or(false);
    if first {
        let why = if git_only {
            format!("[sync.projects.\"{project_id}\"] shared = \"git-only\"")
        } else {
            "[sync] shared and personal differ".to_string()
        };
        tracing::warn!(
            "project {project_id} does not sync: {why}, and this version replicates a \
             project's shared and personal memories together or not at all"
        );
    }
}

/// Whether the "sync is off in this second checkout" warning has not been
/// given for this project and checkout in this process yet.
pub(crate) fn warn_second_checkout_once(project_id: &str, checkout: &Path) -> bool {
    static WARNED: OnceLock<Mutex<std::collections::HashSet<(String, PathBuf)>>> = OnceLock::new();
    WARNED
        .get_or_init(Default::default)
        .lock()
        .map(|mut seen| seen.insert((project_id.to_string(), checkout.to_path_buf())))
        .unwrap_or(false)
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
