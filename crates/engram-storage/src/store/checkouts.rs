//! The checkouts that share one project's index.
//!
//! Two clones of one git remote have one project id, so one index, one index
//! state and one personal directory, while each has its own
//! `.engramdb/memories/`. The index holds the union of both, and nothing in
//! a row says whose file it came from. A clone that rebuilt the index from
//! its own files alone therefore removed the other's memories from it, and
//! the other never noticed: the stamps that say "rebuilt" are shared (ST-1).
//!
//! So the index state records every checkout that opened the store for
//! writing ([`IndexState::checkouts`]), with whether the index holds rows
//! derived from its files:
//!
//! - a migration takes no memory out of the index and marks every other
//!   checkout as owed;
//! - a checkout that is owed, or not recorded, adds its rows at its next
//!   writable open ([`MemoryStore::settle_checkout`]) and removes nothing;
//! - an explicit reindex removes a row with no file here only when no other
//!   recorded checkout has the file, and removes none while one of them
//!   cannot be read (an unmounted drive).
//!
//! A checkout deleted from a path that looks like an unmounted drive stays
//! recorded until [`MemoryStore::forget_checkout`] (`engramdb projects
//! forget-checkout`). No age limit does it: forgetting a clone that is still
//! there releases the transcript copies its memories cite.
//!
//! **Declared limits.**
//!
//! - A clone no version from 0.12 on has opened yet is not recorded. An
//!   explicit reindex elsewhere removes its rows, unless it is the
//!   registered checkout; its first open puts them back (not the vectors).
//! - A `reindex` or a migration by a version before 0.12 in one clone removes
//!   the other clones' rows and leaves their entries here as they were, so no
//!   open puts them back. The staleness warning of each such clone names the
//!   missing memories and `engramdb reindex` there adds them. The pin check
//!   reads the files, so it misses nothing meanwhile.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use super::*;
use crate::backend::lmdb::rebuild::Keep;
use crate::bounded_read;
use crate::index::SourceSessionLink;
use crate::index_state::IndexState;

/// The other checkouts a store's index state and the registry name.
#[derive(Debug, Default)]
pub(super) struct Others {
    /// Readable, with this project id.
    live: Vec<PathBuf>,
    /// There or not, their files cannot be read now (an unmounted drive, a
    /// permission error).
    unreadable: Vec<PathBuf>,
    /// Deleted, or another project now ([`checkout_key`]s).
    gone: Vec<String>,
}

impl Others {
    fn is_empty(&self) -> bool {
        self.live.is_empty() && self.unreadable.is_empty()
    }
}

/// The memories other checkouts of a project may have files for.
#[derive(Debug, Default)]
pub struct HeldElsewhere {
    ids: HashSet<String>,
    /// A checkout cannot be read, so any memory may be its own.
    unknown: Vec<PathBuf>,
}

impl HeldElsewhere {
    /// Whether another checkout has, or may have, a file for `id`. A row
    /// with no file here is then not a leftover.
    pub fn covers(&self, id: &str) -> bool {
        !self.unknown.is_empty() || self.ids.contains(id)
    }

    /// Whether no other checkout is known, so [`Self::covers`] is always no.
    pub fn is_empty(&self) -> bool {
        self.unknown.is_empty() && self.ids.is_empty()
    }
}

/// What [`MemoryStore::forget_checkout`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub enum Forgotten {
    Done,
    /// Nothing: its memories are not all in the index, so forgetting it
    /// releases the transcript copies they cite at once.
    NeedsConsent,
}

/// One `.md` file of a memory directory.
struct FileOnDisk {
    path: PathBuf,
    id: String,
    len: u64,
}

/// The memory files directly in `dir`; none when it does not exist. Any
/// other failure is an error: a file that cannot be listed is not absent.
fn memory_files(dir: &Path) -> std::io::Result<Vec<FileOnDisk>> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    let mut out = Vec::new();
    for entry in entries {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()) != Some("md") {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let id = memory_file::extract_id_from_stem(stem).to_string();
        let len = match std::fs::symlink_metadata(&path) {
            Ok(meta) if meta.is_dir() => continue,
            // A link or a device too: it does not read, which is not "no
            // memory".
            Ok(meta) => meta.len(),
            // Deleted or renamed since the listing.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        out.push(FileOnDisk { path, id, len });
    }
    Ok(out)
}

/// The ids the files directly in `dir` are named after. Reads no file and
/// asks nothing about one: a reader pays for this on every query.
fn memory_file_ids(dir: &Path) -> std::io::Result<Vec<String>> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    let mut ids = Vec::new();
    for entry in entries {
        let name = entry?.file_name();
        let name = Path::new(&name);
        if name.extension().and_then(|e| e.to_str()) == Some("md") {
            ids.extend(stem_id(name).map(str::to_owned));
        }
    }
    Ok(ids)
}

/// Marks a key that holds a path's bytes as hex, because the path is not
/// UTF-8. A key is an absolute path otherwise, so the two cannot meet.
const RAW_KEY: &str = "path-bytes:";

/// The key of `path` in [`IndexState::checkouts`], from which [`key_path`]
/// gets the same path back. `None` (Windows only) for a path that is not
/// Unicode.
fn checkout_key(path: &Path) -> Option<String> {
    if let Some(path) = path.to_str() {
        return Some(path.to_owned());
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let hex: String = path
            .as_os_str()
            .as_bytes()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        Some(format!("{RAW_KEY}{hex}"))
    }
    #[cfg(not(unix))]
    {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            tracing::warn!(
                "the path {} is not Unicode, so other checkouts of this project cannot know \
                 of it: `engramdb reindex` in one of them can remove its memories from the \
                 index",
                path.display()
            )
        });
        None
    }
}

/// The path a [`checkout_key`] stands for.
fn key_path(key: &str) -> PathBuf {
    #[cfg(unix)]
    if let Some(hex) = key.strip_prefix(RAW_KEY) {
        use std::os::unix::ffi::OsStringExt;
        let bytes: Option<Vec<u8>> = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(hex.get(i..i + 2)?, 16).ok())
            .collect();
        if let Some(bytes) = bytes {
            return std::ffi::OsString::from_vec(bytes).into();
        }
    }
    PathBuf::from(key)
}

/// How long a look at another checkout may take. One on a mount that hangs
/// counts as unreadable, which removes nothing and warns about nothing.
const PROBE_WAIT: Duration = Duration::from_secs(2);

/// The same for the pin check, which asks for the size of every file and is
/// never on a read's way.
const LIST_WAIT: Duration = Duration::from_secs(30);

/// The looks at other checkouts that run now, by directory and start.
static PROBES: Mutex<Vec<(PathBuf, Instant)>> = Mutex::new(Vec::new());

/// Test hook: a look at this directory never returns.
#[cfg(test)]
static HANGING_DIR: Mutex<Option<PathBuf>> = Mutex::new(None);

/// [`bounded_for`] at most [`PROBE_WAIT`].
pub(super) async fn bounded<T: Send + 'static>(
    dir: &Path,
    look: impl FnOnce() -> T + Send + 'static,
) -> Option<T> {
    bounded_for(PROBE_WAIT, dir, look).await
}

/// Runs `look`, which reads `dir` of another checkout, for at most `wait`;
/// `None` past it, and at once while an earlier look at
/// `dir` is stuck. On a thread of its own: the end of a runtime waits for
/// its blocking pool, so a command would hang at exit instead.
async fn bounded_for<T: Send + 'static>(
    wait: Duration,
    dir: &Path,
    look: impl FnOnce() -> T + Send + 'static,
) -> Option<T> {
    struct Running(PathBuf, Instant);
    impl Drop for Running {
        fn drop(&mut self) {
            let mut running = PROBES.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(i) = running.iter().position(|r| r.0 == self.0 && r.1 == self.1) {
                running.swap_remove(i);
            }
        }
    }
    let running = {
        let mut running = PROBES.lock().unwrap_or_else(|e| e.into_inner());
        if running
            .iter()
            .any(|(d, start)| d == dir && start.elapsed() > wait)
        {
            return None;
        }
        let entry = (dir.to_path_buf(), Instant::now());
        running.push(entry.clone());
        Running(entry.0, entry.1)
    };
    let (tx, rx) = tokio::sync::oneshot::channel();
    std::thread::Builder::new()
        .name("engramdb-checkout".into())
        .spawn(move || {
            #[cfg(test)]
            while HANGING_DIR.lock().unwrap().as_ref() == Some(&running.0) {
                std::thread::sleep(Duration::from_millis(20));
            }
            let found = look();
            drop(running);
            let _ = tx.send(found);
        })
        .ok()?;
    tokio::time::timeout(wait, rx).await.ok()?.ok()
}

enum CheckoutState {
    Live,
    Unreadable,
    Gone,
}

fn checkout_state(project_id: &str, dir: &Path) -> CheckoutState {
    // A linked store is never opened, so nothing is read through the link
    // here either; what its files hold is unknown, which removes nothing.
    if refuse_linked_store(dir).is_err() {
        return CheckoutState::Unreadable;
    }
    match std::fs::metadata(paths::project_dir(dir)) {
        Ok(_) if project_id::compute_project_id(dir) == project_id => {
            match std::fs::read_dir(paths::memories_dir(dir)) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => CheckoutState::Unreadable,
                _ => CheckoutState::Live,
            }
        }
        // Its remote changed: its memories are another project's now.
        Ok(_) => CheckoutState::Gone,
        Err(e)
            if e.kind() == std::io::ErrorKind::NotFound
                && !crate::volume::on_unmounted_volume(dir) =>
        {
            CheckoutState::Gone
        }
        Err(_) => CheckoutState::Unreadable,
    }
}

/// Sorts recorded checkouts into live, unreadable and gone.
async fn classify(project_id: &str, keys: Vec<String>) -> Others {
    let mut others = Others::default();
    for key in keys {
        let dir = key_path(&key);
        let (id, probed) = (project_id.to_owned(), dir.clone());
        match bounded(&dir, move || checkout_state(&id, &probed)).await {
            Some(CheckoutState::Live) => others.live.push(dir),
            Some(CheckoutState::Gone) => others.gone.push(key),
            Some(CheckoutState::Unreadable) | None => others.unreadable.push(dir),
        }
    }
    others
}

/// Whether a checkout still uses a project's data directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataDirUse {
    /// A recorded checkout is there, or cannot be read.
    InUse,
    /// Every recorded checkout is gone.
    Gone,
    /// No checkout is recorded: engramdb 0.11 and older recorded none.
    Unknown,
}

/// Whether a checkout that uses the data directory `data_dir` of project
/// `project_id` is still there, by the checkouts its index state records.
///
/// For the sweeps that remove a data directory the registry does not name: a
/// missing registry row is no proof that nobody uses the directory (the row
/// names one checkout of the project, and an older binary dropped it for an
/// unplugged drive).
pub async fn data_dir_use(project_id: &str, data_dir: &Path) -> DataDirUse {
    let state = match crate::index_state::load(&data_dir.join(paths::INDEX_STATE_FILE)).await {
        Ok(Some(state)) => state,
        Ok(None) => return DataDirUse::Unknown,
        Err(_) => return DataDirUse::InUse,
    };
    if state.checkouts.is_empty() {
        return DataDirUse::Unknown;
    }
    let others = classify(project_id, state.checkouts.into_keys().collect()).await;
    if others.live.is_empty() && others.unreadable.is_empty() {
        DataDirUse::Gone
    } else {
        DataDirUse::InUse
    }
}

/// What to do about a checkout that cannot be read.
fn forget_hint(dir: &Path) -> String {
    format!(
        "if it is deleted for good, run `engramdb projects forget-checkout '{}'`",
        dir.display()
    )
}

async fn blocking<T: Send + 'static>(
    what: &'static str,
    f: impl FnOnce() -> T + Send + 'static,
) -> Result<T> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| StorageError::Validation(format!("{what}: {e}")))
}

impl MemoryStore {
    /// This checkout's key in [`IndexState::checkouts`]: its canonical path.
    /// `None` for a store only one directory has (global, groups) and for a
    /// linked git worktree, whose memories are the main checkout's.
    fn checkout_key(&self) -> Option<String> {
        if self.is_global()
            || self.is_group()
            || project_id::detect_worktree_main(&self.project_dir).is_some()
        {
            return None;
        }
        checkout_key(&std::fs::canonicalize(&self.project_dir).ok()?)
    }

    /// Whether the index may hold rows whose file is not here, so a query
    /// has to leave them out before it ranks ([`Self::local_file_ids`]).
    /// What the open read, or a query found since: free to ask.
    pub fn index_may_be_shared(&self) -> bool {
        self.index_shared.load(Ordering::Relaxed)
    }

    /// Makes [`Self::index_may_be_shared`] true for this handle: a query
    /// found a row without a file.
    pub fn note_row_without_file(&self) {
        self.index_shared.store(true, Ordering::Relaxed);
    }

    /// Sets [`Self::index_may_be_shared`] from the state an open read.
    pub(super) fn note_checkouts(&self, state: &IndexState) {
        if state.checkouts.is_empty() {
            return;
        }
        let me = self.checkout_key();
        if state.checkouts.keys().any(|key| Some(key) != me.as_ref()) {
            self.note_row_without_file();
        }
    }

    /// The ids that have a file here, in the shared or the personal
    /// directory. One listing of each; a directory that is there and does
    /// not list is an error, not "no files".
    pub async fn local_file_ids(&self) -> Result<HashSet<String>> {
        let mut ids = HashSet::new();
        collect_stems(&paths::memories_dir(&self.project_dir), &mut ids).await?;
        collect_stems(&paths::personal_memories_dir(&self.project_id)?, &mut ids).await?;
        Ok(ids)
    }

    /// [`Self::local_file_ids`] without the files that are no memory: a
    /// README or a note, which has no index row, does not parse and names no
    /// memory id in its text or its name. A file that cannot be read at all
    /// (a link, a device) stays in: what it is, is not known.
    pub async fn local_memory_ids(&self) -> Result<HashSet<String>> {
        let mut ids = self.local_file_ids().await?;
        let rows: HashSet<String> = self
            .index_digests()
            .await?
            .into_iter()
            .map(|row| row.memory_id)
            .collect();
        let in_doubt: HashSet<String> = ids.difference(&rows).cloned().collect();
        if in_doubt.is_empty() {
            return Ok(ids);
        }
        let dirs = [
            paths::memories_dir(&self.project_dir),
            paths::personal_memories_dir(&self.project_id)?,
        ];
        let memories = blocking("reading memory files", move || {
            let mut memories = HashSet::new();
            for dir in &dirs {
                for file in memory_files(dir)? {
                    if in_doubt.contains(&file.id) && !is_no_memory(&file.path) {
                        memories.insert(file.id);
                    }
                }
            }
            Ok::<_, StorageError>(memories)
        })
        .await??;
        ids.retain(|id| rows.contains(id) || memories.contains(id));
        Ok(ids)
    }

    /// The other checkouts recorded in `state`, and the registered one.
    pub(super) async fn other_checkouts(&self, state: Option<&IndexState>) -> Result<Others> {
        let me = self.checkout_key();
        let mut paths: Vec<String> = state
            .map(|s| s.checkouts.keys().cloned().collect())
            .unwrap_or_default();
        if let Some(registered) = self.checkout_conflict().await {
            paths.extend(checkout_key(&registered));
        }
        paths.retain(|p| Some(p) != me.as_ref());
        paths.sort();
        paths.dedup();
        if paths.is_empty() {
            return Ok(Others::default());
        }
        Ok(classify(&self.project_id, paths).await)
    }

    /// The memories other checkouts of this project may have files for. A
    /// reader that finds a row without a file here asks this before it calls
    /// the row stale. Creates nothing.
    pub async fn held_elsewhere(&self) -> Result<HeldElsewhere> {
        let state = self.index_state().await;
        self.held_by(self.other_checkouts(state.as_ref()).await?)
            .await
    }

    async fn held_by(&self, others: Others) -> Result<HeldElsewhere> {
        let mut held = HeldElsewhere {
            ids: HashSet::new(),
            unknown: others.unreadable,
        };
        for dir in others.live {
            let memories = paths::memories_dir(&dir);
            match bounded(&dir, move || memory_file_ids(&memories)).await {
                Some(Ok(ids)) => held.ids.extend(ids),
                Some(Err(_)) | None => held.unknown.push(dir),
            }
        }
        Ok(held)
    }

    /// The memories a readable checkout has whose rows the index state says
    /// are derived: the ones an adoption leaves alone. Not
    /// [`Self::held_elsewhere`]: another checkout that is owed its rows too,
    /// or cannot be read, derives nothing, and each would leave the row to
    /// the other for good.
    pub(super) async fn derived_elsewhere(&self) -> Result<HashSet<String>> {
        let (_, mut state) = self.index_state_for_update().await?;
        state.checkouts.retain(|_, current| *current);
        let me = self.checkout_key();
        let keys = state
            .checkouts
            .into_keys()
            .filter(|key| Some(key) != me.as_ref())
            .collect();
        let mut others = classify(&self.project_id, keys).await;
        others.unreadable.clear();
        Ok(self.held_by(others).await?.ids)
    }

    /// Forgets that the checkout at `dir` shares this index
    /// (`engramdb projects forget-checkout`): for one that was deleted from
    /// a path that looks like an unmounted drive, which is never forgotten
    /// on its own. Changes only the index state.
    ///
    /// The transcript copies that only this checkout's memories cite can be
    /// deleted afterwards. When its rows are all in the index, they keep the
    /// copies pinned until an explicit reindex removes the rows. When they
    /// are not, the pin check that refuses to answer is the only protection,
    /// and the next retention sweep deletes the copies: then nothing is
    /// changed and the answer is [`Forgotten::NeedsConsent`], unless
    /// `release_now`.
    ///
    /// Refused for a path that is not recorded, for this checkout, and for
    /// one that can be read: it is not gone, and its next open would record
    /// it again.
    pub async fn forget_checkout(&self, dir: &Path, release_now: bool) -> Result<Forgotten> {
        let refuse = |why: String| Err(StorageError::Validation(why));
        let _lock = self.write_lock().await?;
        let (path, mut state) = self.index_state_for_update().await?;
        let canonical = {
            let probed = dir.to_path_buf();
            bounded(dir, move || std::fs::canonicalize(probed).ok())
                .await
                .flatten()
        };
        let Some(key) = state
            .checkouts
            .keys()
            .find(|key| {
                let recorded = key_path(key);
                recorded == dir || Some(&recorded) == canonical.as_ref()
            })
            .cloned()
        else {
            let me = self.checkout_key();
            let known: Vec<String> = state
                .checkouts
                .keys()
                .filter(|key| Some(*key) != me.as_ref())
                .map(|key| key_path(key).display().to_string())
                .collect();
            return refuse(format!(
                "{} is not a recorded checkout of this project ({})",
                dir.display(),
                if known.is_empty() {
                    "no other one is".to_string()
                } else {
                    format!("recorded: {}", known.join(", "))
                }
            ));
        };
        if Some(&key) == self.checkout_key().as_ref() {
            return refuse(format!("{} is the checkout in use", dir.display()));
        }
        if !classify(&self.project_id, vec![key.clone()])
            .await
            .live
            .is_empty()
        {
            return refuse(format!(
                "the checkout at {} is there and can be read, so it is not forgotten: its next \
                 command would record it again",
                dir.display()
            ));
        }
        if state.checkouts.get(&key) != Some(&true) && !release_now {
            return Ok(Forgotten::NeedsConsent);
        }
        state.checkouts.remove(&key);
        crate::index_state::save(&path, &state).await?;
        Ok(Forgotten::Done)
    }

    /// What a reindex keeps of the rows it has no file for: `unparseable`,
    /// and the other checkouts' memories.
    pub(super) async fn keep_for_reindex(
        &self,
        state: &IndexState,
        unparseable: Vec<String>,
    ) -> Result<Keep> {
        let others = self.other_checkouts(Some(state)).await?;
        let held = self.held_by(others).await?;
        if !held.unknown.is_empty() {
            tracing::warn!(
                "another checkout of this project cannot be read ({}): no memory is removed \
                 from the index; {}",
                held.unknown
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", "),
                forget_hint(&held.unknown[0])
            );
            return Ok(Keep::All);
        }
        let mut ids = held.ids;
        ids.extend(unparseable);
        Ok(Keep::Ids(ids))
    }

    /// Records, under the write lock the caller holds, that every other
    /// checkout's rows must be derived again. Written before the rebuild
    /// that makes it true, so a kill in between owes too much, not too
    /// little.
    pub(super) async fn owe_other_checkouts(&self) -> Result<()> {
        let (path, mut state) = self.index_state_for_update().await?;
        if state.checkouts.values().all(|current| !current) {
            return Ok(());
        }
        state.checkouts.values_mut().for_each(|c| *c = false);
        crate::index_state::save(&path, &state).await
    }

    /// Records that the index holds this checkout's rows, and forgets the
    /// checkouts that are gone when `forget_gone`. The caller holds the
    /// write lock.
    pub(super) async fn checkout_is_current(&self, forget_gone: bool) -> Result<()> {
        let (path, mut state) = self.index_state_for_update().await?;
        let before: BTreeMap<String, bool> = state.checkouts.clone();
        if forget_gone && !state.checkouts.is_empty() {
            for gone in self.other_checkouts(Some(&state)).await?.gone {
                state.checkouts.remove(&gone);
            }
        }
        if let Some(me) = self.checkout_key() {
            state.checkouts.insert(me, true);
        }
        if state.checkouts == before {
            return Ok(());
        }
        crate::index_state::save(&path, &state).await
    }

    /// Adds this checkout's memories to the index when the index state does
    /// not say it holds them: another checkout migrated the store, or this
    /// one opens it for the first time. Never removes a row, and leaves the
    /// row of a memory another checkout also has. `state` is what the open
    /// read; it decides the common case without a lock or a listing.
    ///
    /// A failure is a warning: the store works, and the next open tries
    /// again.
    pub(super) async fn settle_checkout(&self, state: &IndexState) {
        let Some(me) = self.checkout_key() else {
            return;
        };
        if state.checkouts.keys().any(|key| *key != me) {
            self.note_row_without_file();
        }
        if state.checkouts.get(&me) == Some(&true) {
            return;
        }
        if let Err(e) = self.settle_checkout_now(&me).await {
            tracing::warn!(
                "could not bring this checkout's memories into the index it shares with other \
                 checkouts of the project ({e}); run `engramdb reindex` here"
            );
        }
    }

    async fn settle_checkout_now(&self, me: &str) -> Result<()> {
        let _lock = self.write_lock().await?;
        let (_, state) = self.index_state_for_update().await?;
        if state.checkouts.get(me) == Some(&true) {
            return Ok(());
        }
        let others = self.other_checkouts(Some(&state)).await?;
        // The usual store: one checkout, made or upgraded just now. Its rows
        // are the ones a check would find, so it is only recorded. (What it
        // lacks because of a `git pull` is the staleness check's to say.)
        if !others.is_empty() {
            self.note_row_without_file();
        }
        if others.is_empty() && !state.checkouts.contains_key(me) {
            return self.checkout_is_current(false).await;
        }
        let before = self.list_ids().await?.len();
        self.reindex_locked(Pass::Adopt).await?;
        let added = self.list_ids().await?.len().saturating_sub(before);
        if added > 0 {
            tracing::info!(
                "added {added} memories of this checkout to the index it shares with other \
                 checkouts of the project (`engramdb reindex` embeds them)"
            );
        }
        Ok(())
    }

    /// List every memory in this store that cites a source session (schema
    /// v0.7.0), complete or an error.
    ///
    /// The caller deletes the transcript copies nobody cites, so an answer
    /// that misses a citation destroys evidence. The index alone can miss
    /// one: a rebuild is owed, a file is newer than its row, another
    /// checkout's rows were not derived yet (ST-1, ST-3). So the rows are
    /// checked against the files of this checkout, the personal directory
    /// and every other known checkout, and a file whose row is missing or
    /// was built from another length is read. A file that does not read and
    /// has no row is an error, never "cites nothing". Writes nothing.
    ///
    /// Declared limits: an edit that swaps one session id for another of the
    /// same length and was not reindexed, and a clone this binary has never
    /// opened.
    pub async fn list_source_session_links(&self) -> Result<Vec<SourceSessionLink>> {
        let state = self.index_state().await;
        let others = self.other_checkouts(state.as_ref()).await?;
        if let Some(state) = &state {
            if let Some(owed) = others.unreadable.iter().find(|dir| {
                checkout_key(dir).is_none_or(|key| state.checkouts.get(&key) != Some(&true))
            }) {
                return Err(StorageError::Validation(format!(
                    "the checkout of this project at {} cannot be read and its memories are not \
                     all in the index, so which conversations they cite is unknown; {}",
                    owed.display(),
                    forget_hint(owed)
                )));
            }
        }
        let own = [
            paths::memories_dir(&self.project_dir),
            paths::personal_memories_dir(&self.project_id)?,
        ];
        // Files first, then rows: a memory written in between has both.
        let does_not_read = |dir: &Path, e: &str| {
            StorageError::Validation(format!("{} does not read: {e}", dir.display()))
        };
        let mut files = blocking("listing memory files", move || {
            let mut files = Vec::new();
            for dir in &own {
                files.extend(memory_files(dir).map_err(|e| does_not_read(dir, &e.to_string()))?);
            }
            Ok::<_, StorageError>(files)
        })
        .await??;
        for dir in &others.live {
            let memories = paths::memories_dir(dir);
            files.extend(
                bounded_for(LIST_WAIT, &memories.clone(), move || {
                    memory_files(&memories)
                })
                .await
                .ok_or_else(|| does_not_read(dir, "no answer"))?
                .map_err(|e| does_not_read(dir, &e.to_string()))?,
            );
        }
        let mut links = self
            .index
            .list_source_session_links()
            .await
            .map_err(StorageError::index("source-session scan"))?;
        let rows: HashMap<String, Option<u64>> = self
            .index_digests()
            .await?
            .into_iter()
            .map(|row| (row.memory_id, row.content_len))
            .collect();
        let unsettled: Vec<(FileOnDisk, bool)> = files
            .into_iter()
            .filter(|f| rows.get(&f.id) != Some(&Some(f.len)))
            .map(|f| {
                let has_row = rows.contains_key(&f.id);
                (f, has_row)
            })
            .collect();
        links.extend(blocking("reading memory files", move || read_links(unsettled)).await??);
        Ok(links)
    }
}

/// Whether the file at `path` is a README or a note among the memories. A
/// file that is gone is none either.
fn is_no_memory(path: &Path) -> bool {
    match bounded_read::read_memory(path) {
        // Any encoding: a README can be Latin-1.
        Ok(bytes) => {
            let parses = std::str::from_utf8(&bytes)
                .is_ok_and(|t| memory_file::parse_memory_file(t).is_ok());
            !parses && memory_file::recover_id(&String::from_utf8_lossy(&bytes), path).is_none()
        }
        Err(e) => e.kind() == std::io::ErrorKind::NotFound,
    }
}

/// The citations of files the index does not describe.
fn read_links(files: Vec<(FileOnDisk, bool)>) -> Result<Vec<SourceSessionLink>> {
    let mut links = Vec::new();
    for (file, has_row) in files {
        // Any encoding: a README can be Latin-1.
        let read = match bounded_read::read_memory(&file.path) {
            Ok(bytes) => {
                let parsed = match std::str::from_utf8(&bytes) {
                    Ok(text) => memory_file::parse_memory_file(text).map_err(|e| e.to_string()),
                    Err(e) => Err(e.to_string()),
                };
                // No memory: a README, a note. One that names a memory, in
                // its text or its name, is broken and must stop the caller.
                let text = String::from_utf8_lossy(&bytes);
                if parsed.is_err() && memory_file::recover_id(&text, &file.path).is_none() {
                    continue;
                }
                parsed
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => Err(e.to_string()),
        };
        match read {
            Ok(memory) if !memory.source_sessions.is_empty() => links.push(SourceSessionLink {
                memory_id: memory.id,
                sessions: memory.source_sessions,
            }),
            Ok(_) => {}
            // Its row still says what it cited.
            Err(e) if has_row => tracing::debug!(
                "{} does not parse ({e}); going by its index row",
                file.path.display()
            ),
            Err(e) => {
                return Err(StorageError::Validation(format!(
                    "{} does not parse ({e}) and is not in the index, so which conversations it \
                     cites is unknown; fix the file",
                    file.path.display()
                )))
            }
        }
    }
    Ok(links)
}

#[cfg(test)]
#[path = "checkouts_tests.rs"]
mod tests;
