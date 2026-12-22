//! The append-only JSONL log shared by hook call stats ([`super::hooks`]) and
//! per-memory usage events ([`super::usage`]).
//!
//! Both have the same shape: a short-lived process must record something
//! without paying for a LanceDB write, so it appends one line under
//! `.engramdb/state/` through [`crate::state_file`] (one `open` + `write`, no
//! lock), and a long-running process later moves the lines into a LanceDB
//! table. Everything about that life cycle that is not the line format lives
//! here, so the two logs cannot drift apart in their loss behavior:
//!
//! - **Rotation.** When the live file passes the caller's limit, the writer
//!   that noticed renames it to the rotated generation, replacing the previous
//!   one. Without a drainer, history is at most two generations.
//! - **Rotation race.** Two writers that both see the live file over the limit
//!   both rename. If a third process appended a fresh live file between the
//!   two renames, the second rename replaces the full generation with that
//!   near-empty file and one generation is lost. The window is the gap between
//!   two `rename(2)` calls.
//! - **Drain grace.** A writer that opened the live file just before a drain
//!   renamed it writes into the renamed file. The drain waits a grace period
//!   after renaming before it reads, which covers an `open` + `write`; a
//!   writer stalled for longer than that between the two calls loses its line.
//! - **No double counting.** Readers never read a file a drain has claimed.
//!   The other side of that: lines in a claimed file are missing from reads
//!   until a drain inserts them — for the length of a drain, or, after a drain
//!   that crashed or failed before its delete, until a drain succeeds.
//! - **A drain that keeps failing.** A drain that finds claimed files still
//!   pending retries only those and claims nothing new, so the backlog stays
//!   at what one failed drain claimed (at most two generations) and the live
//!   log keeps rotating and stays visible to reads. While the failure lasts,
//!   only the pending files' lines are missing from reads; new lines beyond
//!   two generations are lost to rotation, as without a drainer. Each failed
//!   retry warns with the number of pending files.
//! - **Size.** No writer here makes a file over [`MAX_LOG_BYTES`], but a
//!   repository can commit one. Reads skip it and a drain moves it aside as
//!   `too_large.<name>`, both with a warning; its lines are counted nowhere.
//!   One drain reads at most that many bytes of claimed files and leaves the
//!   rest to the next.

use std::path::{Path, PathBuf};
use std::time::Duration;

use chrono::Utc;

use crate::error::Result;
use crate::state_file::{
    append_state_file, is_too_large, read_state_file_max, remove_state_file, rename_state_file,
    state_dir_entries, MAX_LOG_BYTES,
};

/// The file names one log uses under `.engramdb/state/`, plus the name of its
/// drain lock in the store's global data dir.
#[derive(Debug, Clone, Copy)]
pub(crate) struct JsonlLog {
    pub live: &'static str,
    pub rotated: &'static str,
    pub draining_prefix: &'static str,
    pub lock_file: &'static str,
}

/// Whether `project_root` holds an initialized store — the same test the
/// SessionEnd hook uses (`manifest.toml` or `memories/`). The plugin
/// registers hooks machine-wide, and every directory Claude Code starts in
/// would otherwise collect a state folder.
pub(crate) fn is_initialized(project_root: &Path) -> bool {
    let engramdb = crate::paths::project_dir(project_root);
    engramdb.join("manifest.toml").is_file() || engramdb.join("memories").is_dir()
}

pub(crate) fn state_dir(project_root: &Path) -> PathBuf {
    crate::paths::project_dir(project_root).join("state")
}

impl JsonlLog {
    pub(crate) fn live_path(&self, project_root: &Path) -> PathBuf {
        state_dir(project_root).join(self.live)
    }

    /// Append `lines` (each already `\n`-terminated) in one write, then rotate
    /// when the live file is past `rotate_bytes`. The caller has already
    /// checked [`is_initialized`].
    pub(crate) fn append(&self, project_root: &Path, lines: &str, rotate_bytes: u64) -> Result<()> {
        let live = self.live_path(project_root);
        append_state_file(&live, lines)?;
        // `symlink_metadata` reads no content; the append above already
        // refused a symlink at this path. `rename` never dereferences its
        // source.
        if let Ok(meta) = std::fs::symlink_metadata(&live) {
            if meta.len() > rotate_bytes {
                let rotated = state_dir(project_root).join(self.rotated);
                // ENOENT here means another writer rotated first (the
                // rotation race in the module docs).
                let _ = rename_state_file(&live, &rotated);
            }
        }
        Ok(())
    }

    /// The text of both unclaimed generations, oldest first. Missing files
    /// are skipped, and so is one over the size limit (warned). Files a
    /// drain has claimed are never included.
    pub(crate) fn read_unclaimed(&self, project_root: &Path) -> Result<Vec<String>> {
        let dir = state_dir(project_root);
        let mut out = Vec::new();
        for name in [self.rotated, self.live] {
            match read_state_file_max(&dir.join(name), MAX_LOG_BYTES) {
                Ok(text) => out.extend(text),
                Err(e) if is_too_large(&e) => tracing::warn!("not counted: {e}"),
                Err(e) => return Err(e),
            }
        }
        Ok(out)
    }

    /// Move the log into a table.
    ///
    /// 1. Claim: rename the rotated and live files to
    ///    `<draining_prefix><pid>.<n>.<i>.jsonl`. New writers then start a
    ///    fresh live file. When files left by a drain that crashed or failed
    ///    are still pending, nothing new is claimed: this drain retries only
    ///    those (module docs, "A drain that keeps failing").
    /// 2. Wait `grace`, then read every claimed file.
    /// 3. Hand the texts to `ingest`, which inserts them idempotently.
    /// 4. Delete the claimed files — only after `ingest` succeeded. A crash or
    ///    an insert error leaves them for the next drain.
    ///
    /// Serialized per store by a lock file beside the store's `lancedb/`
    /// directory (never under `.engramdb/state/`, whose files only
    /// `state_file` may open). Does nothing, and creates nothing, when that
    /// directory's parent does not exist: the tables refuse to create
    /// scaffolding for a store without one, and a lock created first would
    /// defeat that check.
    ///
    /// Returns the number of claimed files deleted, or `None` when nothing
    /// was claimed (and `ingest` was not called).
    pub(crate) async fn drain<F, Fut, T>(
        &self,
        project_root: &Path,
        store_id: &str,
        grace: Duration,
        ingest: F,
    ) -> anyhow::Result<Option<(T, u64)>>
    where
        F: FnOnce(Vec<String>) -> Fut,
        Fut: std::future::Future<Output = anyhow::Result<T>>,
    {
        if !is_initialized(project_root) {
            return Ok(None);
        }
        let Some(store_data) = super::persistence::lancedb_root(store_id)?
            .parent()
            .map(Path::to_path_buf)
        else {
            return Ok(None);
        };
        if !store_data.is_dir() {
            return Ok(None);
        }
        let _guard = crate::write_lock::acquire_lock_file(store_data.join(self.lock_file)).await?;

        let dir = state_dir(project_root);
        let pending = self.claimed_files(&dir)?;
        let retrying = !pending.is_empty();
        let mut claimed_new = false;
        if !retrying {
            let stamp = format!(
                "{}.{}",
                std::process::id(),
                Utc::now().timestamp_nanos_opt().unwrap_or_default()
            );
            for (i, name) in [self.rotated, self.live].iter().enumerate() {
                let target = dir.join(format!("{}{stamp}.{i}.jsonl", self.draining_prefix));
                match rename_state_file(&dir.join(name), &target) {
                    Ok(()) => claimed_new = true,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e.into()),
                }
            }
        }
        let claimed = if retrying {
            pending
        } else {
            self.claimed_files(&dir)?
        };
        if claimed.is_empty() {
            return Ok(None);
        }
        if claimed_new {
            tokio::time::sleep(grace).await;
        }

        let mut texts = Vec::with_capacity(claimed.len());
        let mut read = Vec::with_capacity(claimed.len());
        let mut room = MAX_LOG_BYTES;
        for path in claimed {
            match read_state_file_max(&path, room) {
                Ok(text) => {
                    room -= text.as_ref().map_or(0, |t| t.len() as u64).min(room);
                    texts.extend(text);
                    read.push(path);
                }
                Err(e) if is_too_large(&e) => {
                    // Only too large for what is left of this drain's room:
                    // the next one takes it.
                    let len = std::fs::symlink_metadata(&path).map_or(0, |m| m.len());
                    if len > MAX_LOG_BYTES {
                        self.set_aside(&path);
                    }
                }
                Err(e) => return Err(e.into()),
            }
        }
        let claimed = read;
        if claimed.is_empty() {
            return Ok(None);
        }
        let out = match ingest(texts).await {
            Ok(out) => out,
            Err(e) => {
                if retrying {
                    tracing::warn!(
                        "{} claimed file(s) under {} still fail to drain; new lines stay \
                         in the live log until they do: {e}",
                        claimed.len(),
                        dir.display()
                    );
                }
                return Err(e);
            }
        };
        let mut files = 0;
        for path in &claimed {
            match remove_state_file(path) {
                Ok(true) => files += 1,
                Ok(false) => {}
                Err(e) => tracing::warn!("could not delete drained {}: {e}", path.display()),
            }
        }
        Ok(Some((out, files)))
    }

    /// Move a claimed file that is too large to read out of the drains' way,
    /// or it would stop every later one. Kept, never deleted.
    fn set_aside(&self, path: &Path) {
        let Some(name) = path.file_name() else {
            return;
        };
        let mut aside = std::ffi::OsString::from("too_large.");
        aside.push(name);
        let aside = path.with_file_name(aside);
        match rename_state_file(path, &aside) {
            Ok(()) => tracing::warn!(
                "{} is over the {MAX_LOG_BYTES}-byte limit and was not counted; it is kept as {}",
                path.display(),
                aside.display()
            ),
            Err(e) => tracing::warn!("{} is too large to drain: {e}", path.display()),
        }
    }

    /// Every file under `dir` a drain has claimed and not deleted, sorted.
    fn claimed_files(&self, dir: &Path) -> anyhow::Result<Vec<PathBuf>> {
        let mut claimed: Vec<PathBuf> = match state_dir_entries(dir) {
            Ok(rd) => rd
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with(self.draining_prefix))
                })
                .collect(),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(e) => return Err(e.into()),
        };
        claimed.sort();
        Ok(claimed)
    }
}
