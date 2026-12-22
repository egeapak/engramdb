//! Readers and writers shared by the small state files under a project's
//! `.engramdb/state/` ([`crate::harvest_state`], [`crate::task_state`]).
//!
//! Nothing under `state/` may be touched with bare `std::fs`: every open in
//! this module carries protections a plain `read_to_string` or `write` does
//! not, and a caller that goes around it re-opens whichever hole this file
//! exists to close.
//!
//! Both wrote through a *predictable* temp path (`<name>.json.tmp`) with a
//! plain `std::fs::write`, and that is reachable by an attacker who never
//! touches the machine: `.engramdb/` is designed to be committed, `init`
//! never overwrites an existing `.engramdb/.gitignore`, and a symlink
//! committed at the temp path is checked out verbatim by `git clone`
//! regardless of what is ignored. The unattended SessionEnd hook then writes
//! through it and `rename(2)` moves the symlink rather than its target,
//! leaving the victim file overwritten and no trace in the state dir.
//!
//! The temp is now a name nobody can plant ahead of time
//! (`.<name>.<pid>.<8 random hex>.tmp`) opened `O_CREAT|O_EXCL|O_NOFOLLOW`:
//! an existing path of any kind fails the open, and another name is tried.
//! A unique name is also what lets two writers of one state file (two
//! processes, or two hooks inside the daemon) run at once — with the fixed
//! name each truncated and renamed the other's half-written temp. The
//! `rename` needs no protection of its own — it never dereferences its
//! source. The temp is removed on every error path; a process killed between
//! the create and the rename leaves one behind, which nothing reads and
//! nothing reuses.
//!
//! [`append_state_file`] needs the same flag for a stronger reason: it opens
//! the *live* path rather than a temp, so a symlink planted there is followed
//! on every append, not just on the first write after a crash.
//!
//! **Reads need it too, and for a worse outcome.** A redirected write
//! overwrites a file the user can see; a redirected *read* copies whatever the
//! symlink points at into a store the harvest flow then hands to a model —
//! [`crate::harvest_state::adopt_ledger`] appends the bytes it reads verbatim
//! into the root project's ledger. Same delivery, same unattended hook, so
//! [`read_state_file`] carries the same `O_NOFOLLOW`.
//!
//! `O_NOFOLLOW` alone is not enough on the read side: it refuses a *symlink*
//! at the path, not a FIFO planted directly there, and a `read` on a FIFO with
//! no writer blocks forever — which is a hang in the SessionEnd hook, not an
//! error it can report. So every open here is `O_NONBLOCK` (a no-op on a
//! regular file, the difference between "returns" and "blocks" on a FIFO) and
//! every opened handle is checked to be a regular file before it is used.
//!
//! **The directories count as much as the file.** `O_NOFOLLOW` looks at the
//! last component only, and git stores a link to a *directory* as readily as
//! one to a file. With `.engramdb/state/bash_retry` committed as a link to
//! `~/.ssh`, the SessionEnd prune listed that directory and deleted what it
//! held. So every function here first refuses a path under `.engramdb/state/`
//! when `.engramdb`, `state` or any directory below it is a link
//! ([`refuse_links`]), and listing, renaming, deleting and pruning have their
//! own functions ([`state_dir_entries`], [`rename_state_file`],
//! [`remove_state_file`], [`prune_state_dir`]): `std::fs` on a path under
//! `state/` is a defect. Directories *above* `.engramdb` are the user's
//! (a linked checkout is normal) and are not looked at; neither are the data
//! directory's, whose files (op log, index state) also use this module and
//! whose stores (global, group, hosted) no repository can put a link in.
//!
//! **And the size.** A few megabytes in git can check out as gigabytes, and
//! the hooks read these files on every tool call. A read under
//! `.engramdb/state/` therefore stops at a limit ([`MAX_RECORD_BYTES`], or
//! the caller's with [`read_state_file_max`]) and refuses the file; the data
//! directory's files have none. A refused file is evidence, not garbage: a
//! caller must not replace, rename over or compact what it did not read
//! ([`is_too_large`]).
//!
//! Declared: the directories are checked by path just before the operation,
//! not held open across it, so a process that swaps one for a link in between
//! is not stopped. Such a process already runs as this user; a repository's
//! content, which this defends against, does not move by itself.

use crate::error::{Result, StorageError};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// Largest per-session record or other small file read under
/// `.engramdb/state/`. Their writers append a line per event of one session.
pub(crate) const MAX_RECORD_BYTES: u64 = 4 << 20;

/// Largest log read under `.engramdb/state/`: the harvest ledger, which
/// compaction keeps at a few lines per session of a year, and the JSONL
/// logs, which rotate at 4 MiB or less.
pub(crate) const MAX_LOG_BYTES: u64 = 32 << 20;

/// Whether `e` is the refusal of a file over its size limit.
pub(crate) fn is_too_large(e: &StorageError) -> bool {
    matches!(e, StorageError::Io(e) if e.kind() == std::io::ErrorKind::FileTooLarge)
}

/// The refusal [`is_too_large`] recognizes.
pub(crate) fn too_large(path: &Path, max: u64) -> StorageError {
    StorageError::Io(std::io::Error::new(
        std::io::ErrorKind::FileTooLarge,
        format!(
            "{} is larger than the {max}-byte limit; engramdb never writes one that large \
             (move it away)",
            path.display()
        ),
    ))
}

/// Whether `meta` (from `symlink_metadata`) is a link to somewhere else: a
/// symlink, and on Windows also a junction, which needs no privilege to
/// create (`is_symlink` answers for every name-surrogate reparse point).
pub(crate) fn is_link(meta: &std::fs::Metadata) -> bool {
    meta.file_type().is_symlink()
}

/// Refuse `path` when a directory from `.engramdb` down to its parent is a
/// link, for a path under `.engramdb/state/` (module docs). A directory that
/// does not exist yet is fine: whatever creates it creates a real one.
///
/// Off Unix there is no `O_NOFOLLOW`, so the last component is checked here
/// too, for every caller.
fn refuse_links(path: &Path) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        refuse_linked_dirs(parent)?;
    }
    #[cfg(not(unix))]
    if std::fs::symlink_metadata(path).is_ok_and(|m| is_link(&m)) {
        return Err(link_refused(path));
    }
    Ok(())
}

/// The innermost `.engramdb/state` at or above `dir`. `None` for the data
/// directory's own files.
fn state_root(dir: &Path) -> Option<&Path> {
    let is = |p: &Path, name: &str| p.file_name().is_some_and(|n| n == name);
    dir.ancestors()
        .find(|d| is(d, "state") && d.parent().is_some_and(|p| is(p, ".engramdb")))
}

/// [`refuse_links`] for a directory itself: `dir` is checked too.
fn refuse_linked_dirs(dir: &Path) -> std::io::Result<()> {
    // From `.engramdb/state` down; a path without one has nothing to check.
    let Some(state) = state_root(dir) else {
        return Ok(());
    };
    let below = dir
        .ancestors()
        .take_while(|d| *d != state)
        .chain([Some(state), state.parent()].into_iter().flatten());
    for d in below {
        if std::fs::symlink_metadata(d).is_ok_and(|m| is_link(&m)) {
            // Asked only now: the ordinary case has no link.
            if in_data_dir(state) {
                return Ok(());
            }
            return Err(link_refused(d));
        }
    }
    Ok(())
}

/// Whether `state` belongs to a store in the data directory: exactly
/// `global/`, `groups/<id>/` or `hosted/<id>/`. No repository can put a link
/// there, and a user who moved one of those directories elsewhere may have.
/// A checkout that happens to lie under the data directory is not one, and
/// neither is a path that leaves it again through `..`. Both paths are built
/// from [`crate::paths::global_data_dir`], so comparing them as text is
/// enough; another spelling only keeps the check on.
fn in_data_dir(state: &Path) -> bool {
    let Ok(data) = crate::paths::global_data_dir() else {
        return false;
    };
    let Some(rest) = state
        .strip_prefix(&data)
        .ok()
        .filter(|_| data.is_absolute())
    else {
        return false;
    };
    let names: Option<Vec<&str>> = rest
        .components()
        .map(|c| match c {
            std::path::Component::Normal(name) => name.to_str(),
            _ => None,
        })
        .collect();
    match names.as_deref() {
        Some(["global", ".engramdb", "state"]) => true,
        Some([kind, _, ".engramdb", "state"]) => {
            *kind == "groups" || *kind == crate::project_id::HOSTED_DIR_NAME
        }
        _ => false,
    }
}

fn link_refused(path: &Path) -> std::io::Error {
    std::io::Error::other(format!(
        "{} is a symlink; state files are never reached through one (remove the link)",
        path.display()
    ))
}

/// Create the directory a state file goes in, after [`refuse_links`].
fn prepare_parent(path: &Path) -> std::io::Result<()> {
    refuse_links(path)?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    Ok(())
}

/// Delete a state file. `Ok(false)` when there was none. A link at the path
/// itself is removed, never its target.
pub(crate) fn remove_state_file(path: &Path) -> std::io::Result<bool> {
    if let Some(parent) = path.parent() {
        refuse_linked_dirs(parent)?;
    }
    match std::fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

/// Undo a [`rename_state_file`]: give `aside` its old name `path` back.
/// Refused when something is at `path` again, which a plain rename would
/// replace.
pub(crate) fn restore_state_file(aside: &Path, path: &Path) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        refuse_linked_dirs(parent)?;
    }
    match std::fs::hard_link(aside, path) {
        Ok(()) => std::fs::remove_file(aside),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Err(e),
        // A file system with no hard links.
        Err(_) if std::fs::symlink_metadata(path).is_err() => std::fs::rename(aside, path),
        Err(e) => Err(e),
    }
}

/// Rename a state file within `state/`. `rename` never dereferences either
/// end itself, so only the directories need the check.
pub(crate) fn rename_state_file(from: &Path, to: &Path) -> std::io::Result<()> {
    if let Some(parent) = from.parent() {
        refuse_linked_dirs(parent)?;
    }
    if let Some(parent) = to.parent().filter(|p| Some(*p) != from.parent()) {
        refuse_linked_dirs(parent)?;
    }
    std::fs::rename(from, to)
}

/// List a directory under `state/`. `NotFound` when it does not exist.
pub(crate) fn state_dir_entries(dir: &Path) -> std::io::Result<std::fs::ReadDir> {
    refuse_linked_dirs(dir)?;
    std::fs::read_dir(dir)
}

/// Delete the regular files directly in `dir` that were not written to for
/// as long as `keep_for` answers for their name (`None`: never delete it).
/// Returns how many were deleted; a linked directory is refused with a
/// warning and nothing in it is touched.
pub(crate) fn prune_state_dir(
    dir: &Path,
    keep_for: impl Fn(&std::ffi::OsStr) -> Option<std::time::Duration>,
) -> usize {
    let entries = match state_dir_entries(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return 0,
        Err(e) => {
            tracing::warn!("not pruning {}: {e}", dir.display());
            return 0;
        }
    };
    let now = std::time::SystemTime::now();
    let mut removed = 0;
    for entry in entries.flatten() {
        let Some(keep) = keep_for(&entry.file_name()) else {
            continue;
        };
        // `DirEntry::metadata` does not follow a link.
        let stale = entry
            .metadata()
            .ok()
            .filter(|m| m.is_file())
            .and_then(|m| m.modified().ok())
            .and_then(|t| now.duration_since(t).ok())
            .is_some_and(|age| age > keep);
        if stale && std::fs::remove_file(entry.path()).is_ok() {
            removed += 1;
        }
    }
    removed
}

/// Write `contents` to a `.json` file under a state dir, atomically.
///
/// Creates the parent directory, writes a uniquely named sibling temp (see the
/// module docs), syncs it, renames it over `path` and syncs the directory.
pub(crate) fn write_state_json(path: &Path, contents: &str) -> Result<()> {
    write_via_temp(path, contents.as_bytes(), || true).map(|_| ())
}

/// Create a state file holding `contents` unless one exists, atomically:
/// the complete, synced temp is hard-linked into place, which fails when
/// the path exists (`O_EXCL` semantics, where a rename would replace).
/// `Ok(true)` when this call created it, `Ok(false)` when another writer
/// got there first (the caller reads that one).
pub(crate) fn create_state_file_exclusive(path: &Path, contents: &str) -> Result<bool> {
    prepare_parent(path)?;
    let (mut file, tmp) = create_temp(path)?;
    let linked = (|| -> std::io::Result<bool> {
        file.write_all(contents.as_bytes())?;
        file.sync_all()?;
        match std::fs::hard_link(&tmp, path) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(false),
            // A filesystem with no hard links: create-if-absent by rename,
            // which keeps the old race only there.
            Err(_) if std::fs::symlink_metadata(path).is_ok() => Ok(false),
            Err(_) => std::fs::rename(&tmp, path).map(|()| true),
        }
    })();
    drop(file);
    let _ = std::fs::remove_file(&tmp);
    let created = linked?;
    if created {
        sync_parent_dir(path);
    }
    Ok(created)
}

/// Replace a state file of any extension, atomically. Same discipline as
/// [`write_state_json`].
pub(crate) fn write_state_file(path: &Path, contents: &str) -> Result<()> {
    write_via_temp(path, contents.as_bytes(), || true).map(|_| ())
}

/// [`write_state_file`] for exact bytes, with a last check before the rename.
///
/// `still_current` runs after the temp is complete and synced, immediately
/// before the `rename`; when it answers `false` nothing is replaced, the temp
/// is removed and the result is `Ok(false)`. Ledger compaction uses it to
/// give up when the file it read is no longer the file at `path`.
pub(crate) fn replace_state_file_if(
    path: &Path,
    contents: &[u8],
    still_current: impl FnOnce() -> bool,
) -> Result<bool> {
    write_via_temp(path, contents, still_current)
}

/// Append to a state file, creating it if needed.
///
/// The write is a single `write_all` on a handle opened `O_APPEND`, which is
/// what makes concurrent writers safe without a lock: the kernel places each
/// record at the current end of file, so two processes appending at the same
/// moment interleave records rather than overwrite each other. Callers must
/// therefore hand over whole, newline-terminated records — a caller that
/// appends half a line at a time gets the interleaving it asked for.
///
/// An unterminated final byte gets a newline first. A crash mid-append leaves
/// one, and splicing the next record onto that fragment would make a torn line
/// cost *two* records instead of one — turning the format's whole crash story
/// ("a partial write costs the partial line") into a lie the very next time
/// anything is written.
pub(crate) fn append_state_file(path: &Path, contents: &str) -> Result<()> {
    append_state_bytes(path, contents.as_bytes())
}

/// [`append_state_file`] for exact bytes (a tail carried over verbatim may
/// hold a torn character).
pub(crate) fn append_state_bytes(path: &Path, contents: &[u8]) -> Result<()> {
    append_state_bytes_max(path, contents, u64::MAX)
}

/// [`append_state_file`], refused when the file would pass `max` bytes: for
/// a file whose readers refuse a larger one.
pub(crate) fn append_state_file_max(path: &Path, contents: &str, max: u64) -> Result<()> {
    append_state_bytes_max(path, contents.as_bytes(), max)
}

fn append_state_bytes_max(path: &Path, contents: &[u8], max: u64) -> Result<()> {
    if contents.is_empty() {
        return Ok(());
    }
    prepare_parent(path)?;
    // Named rather than inlined: a bare ELOOP reads like a broken filesystem
    // instead of a planted file.
    let mut file = open_append(path).map_err(|e| {
        StorageError::Validation(format!(
            "could not append to {} ({e}); if that path is a symlink, remove it — \
             state writes deliberately refuse to follow one",
            path.display()
        ))
    })?;
    if max < u64::MAX && file.metadata()?.len() + contents.len() as u64 >= max {
        return Err(too_large(path, max));
    }
    if ends_mid_line(&mut file).unwrap_or(false) {
        file.write_all(b"\n")?;
    }
    file.write_all(contents)?;
    Ok(())
}

/// [`append_state_bytes`] that also makes the record durable: the data is
/// synced before this returns, and so is the directory when the call created
/// the file. Returns the file's length after the append.
///
/// The op log's write-ahead order (§6.5 of the server plan) needs this: an
/// op must be on disk before the `.md` file it describes changes.
pub(crate) fn append_state_bytes_durable(path: &Path, contents: &[u8]) -> Result<u64> {
    prepare_parent(path)?;
    let existed = std::fs::symlink_metadata(path).is_ok();
    let mut file = open_append(path).map_err(|e| {
        StorageError::Validation(format!(
            "could not append to {} ({e}); if that path is a symlink, remove it — \
             state writes deliberately refuse to follow one",
            path.display()
        ))
    })?;
    if !contents.is_empty() {
        if ends_mid_line(&mut file).unwrap_or(false) {
            file.write_all(b"\n")?;
        }
        file.write_all(contents)?;
        file.sync_data()?;
    }
    if !existed {
        sync_parent_dir(path);
    }
    Ok(file.metadata()?.len())
}

/// Overwrite a small state file in place and make it durable: one write at
/// offset 0, then `sync_data`, with no temp file, rename or directory sync
/// (those cost about a millisecond, on every op-log append).
///
/// For a value that fits one disk sector, written under the caller's lock,
/// whose reader treats an unparseable file as absent: a power cut mid-write
/// can then cost the value, never produce a wrong one that parses. The
/// directory is synced only when the call created the file.
pub(crate) fn overwrite_state_bytes_durable(path: &Path, contents: &[u8]) -> Result<()> {
    use std::io::{Seek, SeekFrom};
    prepare_parent(path)?;
    let existed = std::fs::symlink_metadata(path).is_ok();
    let mut file = open_overwrite(path).map_err(|e| {
        StorageError::Validation(format!(
            "could not write {} ({e}); if that path is a symlink, remove it — \
             state writes deliberately refuse to follow one",
            path.display()
        ))
    })?;
    file.seek(SeekFrom::Start(0))?;
    file.write_all(contents)?;
    file.set_len(contents.len() as u64)?;
    file.sync_data()?;
    if !existed {
        sync_parent_dir(path);
    }
    Ok(())
}

/// Sync a directory after files in it were renamed or removed. Best-effort,
/// like the sync after a replace.
pub(crate) fn sync_dir(dir: &Path) {
    sync_parent_dir(&dir.join("x"));
}

/// Read a state file, refusing to follow a symlink or open a FIFO.
///
/// A missing file is `Ok(None)` — the same "reads as empty" every caller here
/// already relies on. Anything that exists but is not a plain regular file is
/// an error naming the cause, never a silent empty read: a planted path is a
/// deliberate act and the operator has to be told, and never a deletion
/// either: silently unlinking whatever sits there is how a *legitimate* file
/// gets destroyed.
///
/// **Lossy on invalid UTF-8.** Every file read here is line-oriented and
/// append-only, and a crash can tear a multibyte character in half. A strict
/// `read_to_string` then failed the whole read — one bad byte made a ledger
/// fold as empty and a claimed stats file fail every later drain. Invalid
/// sequences become U+FFFD (warned, with the count): the damaged line either
/// still parses (the damage was inside a string) or is skipped and counted
/// by its reader's malformed-line handling, and every other line survives.
/// Byte offsets into the file must come from [`read_state_bytes`], never from
/// this string (U+FFFD is three bytes).
///
/// At most [`MAX_RECORD_BYTES`] under `.engramdb/state/`, with no limit
/// anywhere else (the data directory's op log and index state).
pub(crate) fn read_state_file(path: &Path) -> Result<Option<String>> {
    read_state_file_max(path, default_max(path))
}

/// [`read_state_file`] with the caller's own limit.
pub(crate) fn read_state_file_max(path: &Path, max: u64) -> Result<Option<String>> {
    Ok(read_bytes_max(path, max)?.map(|bytes| lossy_text(bytes, path)))
}

/// The raw bytes behind [`read_state_file`], same refusals.
pub(crate) fn read_state_bytes(path: &Path) -> Result<Option<Vec<u8>>> {
    read_bytes_max(path, default_max(path))
}

fn default_max(path: &Path) -> u64 {
    if path.parent().and_then(state_root).is_some() {
        MAX_RECORD_BYTES
    } else {
        u64::MAX
    }
}

fn read_bytes_max(path: &Path, max: u64) -> Result<Option<Vec<u8>>> {
    let Some(file) = open_state_file_for_read(path)? else {
        return Ok(None);
    };
    if file.metadata()?.len() > max {
        return Err(too_large(path, max));
    }
    let mut out = Vec::new();
    // The file can grow after the check.
    file.take(max.saturating_add(1)).read_to_end(&mut out)?;
    if out.len() as u64 > max {
        return Err(too_large(path, max));
    }
    Ok(Some(out))
}

/// Decode state-file bytes, replacing invalid UTF-8 and saying so.
pub(crate) fn lossy_text(bytes: Vec<u8>, path: &Path) -> String {
    match String::from_utf8(bytes) {
        Ok(text) => text,
        Err(e) => {
            let bytes = e.into_bytes();
            let bad = bytes
                .utf8_chunks()
                .filter(|chunk| !chunk.invalid().is_empty())
                .count();
            tracing::warn!(
                "{} holds {bad} invalid UTF-8 sequence(s) (a torn write?); they are read as \
                 U+FFFD and the lines they are in may be skipped",
                path.display()
            );
            String::from_utf8_lossy(&bytes).into_owned()
        }
    }
}

/// Open (creating it) a lock file under a state dir for `flock`.
///
/// Same protections as every other open here: a symlink planted at the lock
/// path is refused rather than followed (opening it for write would create
/// or touch whatever it names), and so is anything that is not a regular
/// file. The caller decides what a refusal means; for advisory state that is
/// "proceed unlocked, with a warning".
pub(crate) fn open_lock_file(path: &Path) -> std::io::Result<std::fs::File> {
    prepare_parent(path)?;
    open_lock(path)
}

#[cfg(unix)]
fn open_lock(path: &Path) -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    ensure_regular(file)
}

#[cfg(not(unix))]
fn open_lock(path: &Path) -> std::io::Result<std::fs::File> {
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    ensure_regular(file)
}

/// The handle behind [`read_state_file`], for the one caller that reads a
/// state file incrementally (compaction re-reads the tail through a handle it
/// held across the rewrite).
pub(crate) fn open_state_file_for_read(path: &Path) -> Result<Option<std::fs::File>> {
    match refuse_links(path).and_then(|()| open_read(path)) {
        Ok(file) => Ok(Some(file)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(StorageError::Validation(format!(
            "could not read {} ({e}); if that path is a symlink, remove it — \
             state reads deliberately refuse to follow one",
            path.display()
        ))),
    }
}

/// Open for reading without following a symlink, and without blocking on a
/// FIFO.
///
/// The type check is on the *handle*, not on the path: a `symlink_metadata`
/// probe followed by an open is a TOCTOU race, while `fstat` on an already-open
/// descriptor describes the exact object the read will draw from.
#[cfg(unix)]
fn open_read(path: &Path) -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    ensure_regular(file)
}

#[cfg(not(unix))]
fn open_read(path: &Path) -> std::io::Result<std::fs::File> {
    ensure_regular(std::fs::File::open(path)?)
}

/// Reject a handle that is not a plain regular file.
///
/// A directory, a device or a FIFO at a state path is never something this
/// program wrote, and a FIFO in particular turns an ordinary read or append
/// into an unbounded wait inside an unattended hook.
fn ensure_regular(file: std::fs::File) -> std::io::Result<std::fs::File> {
    if file.metadata()?.file_type().is_file() {
        return Ok(file);
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        "not a regular file",
    ))
}

/// Is there a trailing fragment with no newline after it?
///
/// Reads through the same handle the append goes to; `O_APPEND` fixes the
/// *write* offset at the end regardless of where the read cursor is left, so
/// the seek here cannot misplace the record.
fn ends_mid_line(file: &mut std::fs::File) -> std::io::Result<bool> {
    use std::io::{Read, Seek, SeekFrom};
    let len = file.metadata()?.len();
    if len == 0 {
        return Ok(false);
    }
    file.seek(SeekFrom::Start(len - 1))?;
    let mut last = [0u8; 1];
    file.read_exact(&mut last)?;
    Ok(last[0] != b'\n')
}

/// How many fresh names to try before giving up. A collision needs the same
/// pid and the same 32 random bits, so the second attempt is already unheard
/// of; the bound only keeps a broken random source from looping.
const TEMP_NAME_ATTEMPTS: usize = 8;

/// `.<name>.<pid>.<8 random hex>.tmp` beside `path`.
fn temp_path_for(path: &Path) -> PathBuf {
    // The random tail of a v7 UUID: 32 of its 62 random bits.
    let random = uuid::Uuid::now_v7().as_u128() as u32;
    let mut name = std::ffi::OsString::from(".");
    name.push(path.file_name().unwrap_or_default());
    name.push(format!(".{}.{random:08x}.tmp", std::process::id()));
    path.with_file_name(name)
}

/// Create a fresh temp beside `path`. Never reuses and never follows.
fn create_temp(path: &Path) -> Result<(std::fs::File, PathBuf)> {
    let mut last = None;
    for _ in 0..TEMP_NAME_ATTEMPTS {
        let tmp = temp_path_for(path);
        match open_temp(&tmp) {
            Ok(file) => return Ok((file, tmp)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => last = Some(e),
            Err(e) => return Err(e.into()),
        }
    }
    Err(last
        .unwrap_or_else(|| std::io::Error::other("no temp name available"))
        .into())
}

fn write_via_temp(
    path: &Path,
    contents: &[u8],
    still_current: impl FnOnce() -> bool,
) -> Result<bool> {
    prepare_parent(path)?;
    let (mut file, tmp) = create_temp(path)?;
    let written = (|| -> std::io::Result<bool> {
        file.write_all(contents)?;
        // Before the rename: a rename that reaches the disk ahead of the data
        // it names leaves an empty or short state file after a power cut.
        file.sync_all()?;
        if !still_current() {
            return Ok(false);
        }
        std::fs::rename(&tmp, path)?;
        Ok(true)
    })();
    drop(file);
    match written {
        Ok(true) => {
            sync_parent_dir(path);
            Ok(true)
        }
        Ok(false) => {
            let _ = std::fs::remove_file(&tmp);
            Ok(false)
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e.into())
        }
    }
}

/// Make the rename itself durable. Best-effort: the new file is already in
/// place, and not every filesystem lets a directory be synced. The callers
/// have just checked the directories ([`prepare_parent`]).
fn sync_parent_dir(path: &Path) {
    #[cfg(unix)]
    if let Some(parent) = path.parent() {
        if let Ok(dir) = std::fs::File::open(parent) {
            let _ = dir.sync_all();
        }
    }
    #[cfg(not(unix))]
    let _ = path;
}

/// Mode at *creation*, matching [`crate::transcript_archive`]: the ledger
/// carries session ids and free-text review notes, and a `chmod` after the
/// fact would leave it `0644` for the whole write window. `O_EXCL` means the
/// path did not exist, so there is nothing to follow and nothing to reuse.
#[cfg(unix)]
fn open_temp(tmp: &Path) -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(tmp)
}

#[cfg(not(unix))]
fn open_temp(tmp: &Path) -> std::io::Result<std::fs::File> {
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(tmp)
}

/// The live path: never follow a symlink, never block on a FIFO.
#[cfg(unix)]
fn open_append(path: &Path) -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    let file = std::fs::OpenOptions::new()
        .read(true)
        .append(true)
        .create(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    ensure_regular(file)
}

#[cfg(not(unix))]
fn open_append(path: &Path) -> std::io::Result<std::fs::File> {
    let file = std::fs::OpenOptions::new()
        .read(true)
        .append(true)
        .create(true)
        .open(path)?;
    ensure_regular(file)
}

#[cfg(unix)]
fn open_overwrite(path: &Path) -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    ensure_regular(file)
}

#[cfg(not(unix))]
fn open_overwrite(path: &Path) -> std::io::Result<std::fs::File> {
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .open(path)?;
    ensure_regular(file)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use tempfile::TempDir;

    /// The temp name used to be fixed (`<name>.json.tmp`), so a symlink
    /// committed there redirected the write. It is now unpredictable and
    /// opened `O_EXCL`: the planted path is simply never opened.
    #[cfg(unix)]
    #[test]
    fn a_symlink_at_the_old_fixed_temp_path_is_never_written_through() {
        let tmp = TempDir::new().unwrap();
        let victim = tmp.path().join("victim.txt");
        std::fs::write(&victim, "do not touch").unwrap();

        let target = tmp.path().join("state").join("thing.json");
        std::fs::create_dir_all(target.parent().unwrap()).unwrap();
        let planted = target.with_extension("json.tmp");
        std::os::unix::fs::symlink(&victim, &planted).unwrap();

        write_state_json(&target, "{}").unwrap();
        assert_eq!(
            std::fs::read_to_string(&victim).unwrap(),
            "do not touch",
            "the write landed on the symlink's target"
        );
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "{}");
        assert!(
            std::fs::symlink_metadata(&target)
                .unwrap()
                .file_type()
                .is_file(),
            "the symlink was renamed over the target"
        );
        assert!(
            std::fs::symlink_metadata(&planted)
                .unwrap()
                .file_type()
                .is_symlink(),
            "the planted path was touched"
        );
    }

    fn temps_in(dir: &Path) -> Vec<String> {
        std::fs::read_dir(dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.ends_with(".tmp"))
            .collect()
    }

    /// With one fixed temp name, two writers of the same file truncated and
    /// renamed each other's half-written temp.
    #[test]
    fn temp_names_do_not_collide() {
        let tmp = TempDir::new().unwrap();
        let target = tmp.path().join("state").join("thing.jsonl");
        let names: std::collections::HashSet<PathBuf> =
            (0..256).map(|_| temp_path_for(&target)).collect();
        assert_eq!(names.len(), 256);
        let name = names
            .iter()
            .next()
            .unwrap()
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        assert!(
            name.starts_with(&format!(".thing.jsonl.{}.", std::process::id()))
                && name.ends_with(".tmp"),
            "{name}"
        );

        // 16 threads replacing one file: every write succeeds, the result is
        // one of the bodies in full, and no temp is left.
        std::thread::scope(|scope| {
            for i in 0..16 {
                let target = &target;
                scope.spawn(move || {
                    let body = format!("{i}\n").repeat(4096);
                    for _ in 0..8 {
                        write_state_file(target, &body).unwrap();
                    }
                });
            }
        });
        let text = std::fs::read_to_string(&target).unwrap();
        let first = text.lines().next().unwrap();
        assert_eq!(text.lines().count(), 4096);
        assert!(text.lines().all(|l| l == first), "two writers interleaved");
        assert!(temps_in(target.parent().unwrap()).is_empty());
    }

    #[test]
    fn a_failed_write_leaves_no_temp() {
        let tmp = TempDir::new().unwrap();
        let state = tmp.path().join("state");
        std::fs::create_dir_all(&state).unwrap();
        // The rename fails: a non-empty directory sits at the target.
        let target = state.join("thing.json");
        std::fs::create_dir_all(target.join("child")).unwrap();
        assert!(write_state_json(&target, "{}").is_err());
        assert!(temps_in(&state).is_empty(), "{:?}", temps_in(&state));

        // A refused replacement removes its temp too, and replaces nothing.
        let other = state.join("other.jsonl");
        std::fs::write(&other, "old").unwrap();
        assert!(!replace_state_file_if(&other, b"new", || false).unwrap());
        assert_eq!(std::fs::read_to_string(&other).unwrap(), "old");
        assert!(temps_in(&state).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn a_replaced_file_is_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = TempDir::new().unwrap();
        let target = tmp.path().join("thing.json");
        write_state_json(&target, "{}").unwrap();
        let mode = std::fs::metadata(&target).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }

    #[test]
    fn appends_land_at_the_end_and_create_the_file() {
        let tmp = TempDir::new().unwrap();
        let target = tmp.path().join("state").join("log.jsonl");
        append_state_file(&target, "one\n").unwrap();
        append_state_file(&target, "two\n").unwrap();
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "one\ntwo\n");
    }

    /// A crash leaves a fragment with no newline after it. Splicing the next
    /// record onto it would make one torn write cost two records.
    #[test]
    fn an_append_after_a_torn_write_starts_its_own_line() {
        let tmp = TempDir::new().unwrap();
        let target = tmp.path().join("log.jsonl");
        std::fs::write(&target, "whole\ntor").unwrap();

        append_state_file(&target, "next\n").unwrap();
        assert_eq!(
            std::fs::read_to_string(&target).unwrap(),
            "whole\ntor\nnext\n"
        );
    }

    /// An append opens the *live* path, so unlike the temp-then-rename writers
    /// a symlink planted there is followed on every single write.
    #[test]
    fn a_symlinked_target_cannot_redirect_an_append() {
        let tmp = TempDir::new().unwrap();
        let victim = tmp.path().join("victim.txt");
        std::fs::write(&victim, "do not touch").unwrap();

        let target = tmp.path().join("state").join("log.jsonl");
        std::fs::create_dir_all(target.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(&victim, &target).unwrap();

        let err = append_state_file(&target, "line\n").unwrap_err();
        assert_eq!(
            std::fs::read_to_string(&victim).unwrap(),
            "do not touch",
            "the append landed on the symlink's target"
        );
        assert!(
            err.to_string().contains("symlink"),
            "the refusal should name the cause: {err}"
        );
    }

    /// The read counterpart of the two write tests above. A followed read is
    /// the worse half of the same planted symlink: it hands the target's bytes
    /// to whatever consumes the state file.
    #[test]
    fn a_symlinked_target_cannot_redirect_a_read() {
        let tmp = TempDir::new().unwrap();
        let secret = tmp.path().join("secret.txt");
        std::fs::write(&secret, "top secret").unwrap();

        let target = tmp.path().join("state").join("log.jsonl");
        std::fs::create_dir_all(target.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(&secret, &target).unwrap();

        let err = read_state_file(&target).unwrap_err();
        assert!(
            err.to_string().contains("symlink"),
            "the refusal should name the cause: {err}"
        );
        assert_eq!(
            std::fs::read_to_string(&secret).unwrap(),
            "top secret",
            "a refused read must not delete what it refused"
        );
    }

    /// `O_NOFOLLOW` says nothing about a FIFO planted directly at the path,
    /// and `read` on one with no writer blocks forever. The `open` is where
    /// that has to be caught, because after it there is nothing to time out.
    #[test]
    fn a_fifo_is_refused_rather_than_read() {
        use std::os::unix::ffi::OsStrExt;
        let tmp = TempDir::new().unwrap();
        let target = tmp.path().join("log.jsonl");
        let c_path = std::ffi::CString::new(target.as_os_str().as_bytes()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);

        assert!(read_state_file(&target).is_err(), "a FIFO was read");
        assert!(
            append_state_file(&target, "line\n").is_err(),
            "a FIFO was appended to"
        );
    }

    #[test]
    fn a_missing_file_reads_as_nothing_rather_than_an_error() {
        let tmp = TempDir::new().unwrap();
        assert_eq!(
            read_state_file(&tmp.path().join("nope.jsonl")).unwrap(),
            None
        );
    }

    #[test]
    fn a_stale_temp_file_does_not_wedge_later_writes() {
        // A crash mid-write leaves a temp behind (under the old fixed name,
        // or a unique one). Neither may stop the next write.
        let tmp = TempDir::new().unwrap();
        let target = tmp.path().join("thing.json");
        std::fs::write(target.with_extension("json.tmp"), "leftover garbage").unwrap();
        std::fs::write(tmp.path().join(".thing.json.1.deadbeef.tmp"), "leftover").unwrap();

        write_state_json(&target, "{\"a\":1}").unwrap();
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "{\"a\":1}");
    }

    /// A crash can leave half of a multibyte character at the end of an
    /// append. The strict read failed the whole file on it.
    #[test]
    fn a_torn_multibyte_character_does_not_fail_the_read() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("state").join("log.jsonl");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut bytes = b"{\"a\":1}\n{\"b\":\"caf".to_vec();
        bytes.push(0xC3); // first half of U+00E9, never completed
        bytes.extend_from_slice(b"\n{\"c\":3}\n");
        std::fs::write(&path, &bytes).unwrap();

        let text = read_state_file(&path).unwrap().unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 3, "every line survives: {text:?}");
        assert_eq!(lines[0], "{\"a\":1}");
        assert!(lines[1].contains('\u{FFFD}'), "{:?}", lines[1]);
        assert_eq!(lines[2], "{\"c\":3}");
        // The byte reader is exact.
        assert_eq!(read_state_bytes(&path).unwrap().unwrap(), bytes);
    }

    #[cfg(unix)]
    #[test]
    fn a_lock_file_open_refuses_a_symlink() {
        let tmp = TempDir::new().unwrap();
        let victim = tmp.path().join("victim");
        let lock = tmp.path().join("state").join("x.lock");
        std::fs::create_dir_all(lock.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(&victim, &lock).unwrap();
        assert!(open_lock_file(&lock).is_err());
        assert!(!victim.exists(), "the open created the symlink's target");
    }
}

/// Links at a *directory* above a state file. Not Unix-only: on Windows the
/// link is a junction, which anyone may create.
#[cfg(test)]
pub(crate) mod link_tests {
    use super::*;
    use std::time::{Duration, SystemTime};
    use tempfile::TempDir;

    /// Make `link` a directory link to `target`.
    pub(crate) fn link_dir(target: &Path, link: &Path) {
        #[cfg(unix)]
        std::os::unix::fs::symlink(target, link).unwrap();
        #[cfg(windows)]
        {
            // `mklink` reads a `/` in a path as a switch.
            let native = |p: &Path| p.components().collect::<std::path::PathBuf>();
            let out = std::process::Command::new("cmd")
                .args(["/C", "mklink", "/J"])
                .arg(native(link))
                .arg(native(target))
                .output()
                .unwrap();
            assert!(out.status.success(), "mklink /J: {out:?}");
        }
    }

    /// Write a file last changed 40 days ago.
    pub(crate) fn write_old(path: &Path, text: &str) {
        std::fs::write(path, text).unwrap();
        std::fs::File::options()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(SystemTime::now() - Duration::from_secs(40 * 24 * 60 * 60))
            .unwrap();
    }

    /// Every file below `dir` with its bytes, sorted.
    pub(crate) fn tree(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
        let mut out = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.file_type().unwrap().is_dir() {
                out.push((e.path(), Vec::new()));
                out.extend(tree(&e.path()));
            } else {
                out.push((e.path(), std::fs::read(e.path()).unwrap()));
            }
        }
        out.sort();
        out
    }

    /// A project whose `linked` directory (relative to it) is a link to a
    /// victim directory that already holds everything a state operation
    /// could find there: the path of `file` below the link, last written 40
    /// days ago. Returns (tempdir, state file path, victim directory).
    fn planted(linked: &str, file: &str) -> (TempDir, PathBuf, PathBuf) {
        let tmp = TempDir::new().unwrap();
        let project = tmp.path().join("clone");
        let victim = tmp.path().join("victim");
        let link = project.join(linked);
        let path = project.join(file);
        let at_target = victim.join(path.strip_prefix(&link).unwrap());
        std::fs::create_dir_all(at_target.parent().unwrap()).unwrap();
        write_old(&at_target, "{\"mine\":1}\n");
        std::fs::create_dir_all(link.parent().unwrap()).unwrap();
        link_dir(&victim, &link);
        (tmp, path, victim)
    }

    /// No operation of this module reaches a file through a linked
    /// `.engramdb`, `state` or subdirectory.
    #[test]
    fn no_operation_follows_a_linked_state_directory() {
        const FILE: &str = ".engramdb/state/handoff/known_hosts";
        type Op = fn(&Path) -> bool;
        let refused: &[(&str, Op)] = &[
            ("read", |p| read_state_file(p).is_err()),
            ("read bytes", |p| read_state_bytes(p).is_err()),
            ("open", |p| open_state_file_for_read(p).is_err()),
            ("append", |p| append_state_file(p, "x\n").is_err()),
            ("append new", |p| {
                append_state_file(&p.with_file_name("new"), "x\n").is_err()
            }),
            ("durable append", |p| {
                append_state_bytes_durable(p, b"x\n").is_err()
            }),
            ("overwrite", |p| {
                overwrite_state_bytes_durable(p, b"x").is_err()
            }),
            ("replace", |p| write_state_file(p, "x").is_err()),
            ("write json", |p| write_state_json(p, "x").is_err()),
            ("create", |p| {
                create_state_file_exclusive(&p.with_file_name("new"), "x").is_err()
            }),
            ("create below", |p| {
                write_state_file(&p.with_file_name("sub").join("new"), "x").is_err()
            }),
            ("lock", |p| {
                open_lock_file(&p.with_file_name("new.lock")).is_err()
            }),
            ("remove", |p| remove_state_file(p).is_err()),
            ("rename", |p| {
                rename_state_file(p, &p.with_file_name("moved")).is_err()
            }),
            ("list", |p| state_dir_entries(p.parent().unwrap()).is_err()),
            ("prune", |p| {
                prune_state_dir(p.parent().unwrap(), |_| Some(Duration::ZERO)) == 0
            }),
        ];
        for linked in [".engramdb", ".engramdb/state", ".engramdb/state/handoff"] {
            for (name, op) in refused {
                let (_tmp, path, victim) = planted(linked, FILE);
                let before = tree(&victim);
                assert!(op(&path), "{name} was not refused through {linked}");
                assert_eq!(tree(&victim), before, "{name} through {linked}");
            }
        }
    }

    /// A rename out of, or into, a linked directory is refused too.
    #[test]
    fn a_rename_checks_both_directories() {
        let (_tmp, planted, victim) =
            planted(".engramdb/state/handoff", ".engramdb/state/handoff/a");
        let before = tree(&victim);
        let here = planted.parent().unwrap().with_file_name("b");
        std::fs::write(&here, "x").unwrap();
        assert!(rename_state_file(&here, &planted).is_err());
        assert!(rename_state_file(&planted, &here).is_err());
        assert_eq!(tree(&victim), before);
        assert_eq!(std::fs::read_to_string(&here).unwrap(), "x");
    }

    /// The three per-session records prune their folder at every session
    /// end; a linked one lost the user every file older than two days.
    #[test]
    fn pruning_session_records_never_deletes_through_a_link() {
        type Prune = fn(&Path) -> usize;
        let records: &[(&str, Prune)] = &[
            ("bash_retry", crate::bash_retry::prune_stale),
            ("hook_seen", crate::hook_seen::prune_stale),
            ("handoff", crate::handoff_state::prune_stale),
        ];
        for (dir, prune) in records {
            let folder = format!(".engramdb/state/{dir}");
            for linked in [".engramdb", ".engramdb/state", &folder] {
                let (tmp, _, victim) = planted(linked, &format!("{folder}/id_ed25519"));
                let before = tree(&victim);
                assert_eq!(prune(&tmp.path().join("clone")), 0, "{dir} via {linked}");
                assert_eq!(tree(&victim), before, "{dir} via {linked}");
            }

            // A real folder is still pruned, by age.
            let tmp = TempDir::new().unwrap();
            let real = tmp.path().join(&folder);
            std::fs::create_dir_all(&real).unwrap();
            write_old(&real.join("s-old"), "x");
            std::fs::write(real.join("s-new"), "x").unwrap();
            assert_eq!(prune(tmp.path()), 1, "{dir}");
            assert!(real.join("s-new").exists() && !real.join("s-old").exists());
        }
    }

    /// The checkout itself, and anything above it, may be a link.
    #[test]
    fn a_linked_checkout_still_works() {
        let tmp = TempDir::new().unwrap();
        let real = tmp.path().join("real");
        let link = tmp.path().join("link");
        std::fs::create_dir(&real).unwrap();
        link_dir(&real, &link);
        let path = link.join(".engramdb/state/log");
        append_state_file(&path, "one\n").unwrap();
        assert_eq!(read_state_file(&path).unwrap().as_deref(), Some("one\n"));
        // So may a data directory: only `.engramdb/state/` is checked.
        let data = tmp.path().join("data");
        link_dir(&real, &data);
        append_state_file(&data.join("oplog/seg"), "x\n").unwrap();
        assert!(real.join("oplog/seg").exists());
    }

    /// A file of `len` bytes that takes no disk space.
    pub(crate) fn sparse(path: &Path, len: u64) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::File::create(path).unwrap().set_len(len).unwrap();
    }

    /// A few megabytes in git can check out as gigabytes, and hooks read
    /// these files on every call.
    #[test]
    fn a_state_file_over_the_limit_is_refused_and_kept() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join(".engramdb/state/handoff/s-1");
        sparse(&path, MAX_RECORD_BYTES);
        assert!(read_state_bytes(&path).unwrap().is_some(), "at the limit");
        sparse(&path, MAX_RECORD_BYTES + 1);
        for e in [
            read_state_file(&path).unwrap_err(),
            read_state_bytes(&path).unwrap_err(),
        ] {
            assert!(is_too_large(&e), "{e}");
        }
        assert!(read_state_file_max(&path, MAX_LOG_BYTES).unwrap().is_some());
        let e = append_state_file_max(&path, "x\n", MAX_RECORD_BYTES).unwrap_err();
        assert!(is_too_large(&e), "{e}");
        assert_eq!(
            std::fs::metadata(&path).unwrap().len(),
            MAX_RECORD_BYTES + 1
        );

        // The data directory's files (op log, index state) have no limit.
        let log = tmp.path().join("oplog/seg");
        sparse(&log, MAX_RECORD_BYTES + 1);
        assert!(read_state_bytes(&log).unwrap().is_some());
        assert!(read_state_file(&log).unwrap().is_some());
    }

    /// A store in the data directory (global, group, hosted) is the user's
    /// own, whatever they linked: opening it follows such a link, so its
    /// state must too.
    #[test]
    fn a_linked_store_in_the_data_directory_still_works() {
        let elsewhere = TempDir::new().unwrap();
        for (store, linked) in [
            ("global", ".engramdb"),
            ("groups/__g_moved", ".engramdb/state"),
            ("hosted/00000000000000aa", ".engramdb/state/handoff"),
        ] {
            let store = crate::paths::global_data_dir().unwrap().join(store);
            let link = store.join(linked);
            std::fs::create_dir_all(link.parent().unwrap()).unwrap();
            let target = elsewhere.path().join(store.file_name().unwrap());
            std::fs::create_dir(&target).unwrap();
            link_dir(&target, &link);
            let path = store.join(".engramdb/state/handoff/s-1");
            append_state_file(&path, "one\n").unwrap();
            assert_eq!(read_state_file(&path).unwrap().as_deref(), Some("one\n"));
            assert_eq!(prune_state_dir(path.parent().unwrap(), |_| None), 0);
            assert!(remove_state_file(&path).unwrap());
        }
    }

    /// Only those stores: a checkout that lies under the data directory, or
    /// a path that leaves it through `..`, keeps the check.
    #[test]
    fn a_linked_checkout_under_the_data_directory_is_refused() {
        let elsewhere = TempDir::new().unwrap();
        let data = crate::paths::global_data_dir().unwrap();
        for (n, project) in [
            "checkouts/repo",
            "projects/00000000000000ab",
            "groups/__g_x/repo",
            "global/repo",
            "global/../sideways",
        ]
        .into_iter()
        .enumerate()
        {
            std::fs::create_dir_all(data.join("global")).unwrap();
            let project = data.join(project);
            std::fs::create_dir_all(&project).unwrap();
            let target = elsewhere.path().join(n.to_string());
            std::fs::create_dir_all(target.join("state")).unwrap();
            link_dir(&target, &project.join(".engramdb"));
            let path = project.join(".engramdb/state/seen");
            assert!(append_state_file(&path, "x").is_err(), "{}", path.display());
            assert!(!target.join("state/seen").exists());
        }
    }

    #[test]
    fn a_restored_file_never_replaces_a_newer_one() {
        let tmp = TempDir::new().unwrap();
        let (aside, path) = (tmp.path().join("log.adopted"), tmp.path().join("log"));
        std::fs::write(&aside, "old").unwrap();
        restore_state_file(&aside, &path).unwrap();
        assert!(!aside.exists());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "old");

        std::fs::rename(&path, &aside).unwrap();
        std::fs::write(&path, "new").unwrap();
        assert!(restore_state_file(&aside, &path).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "new");
        assert_eq!(std::fs::read_to_string(&aside).unwrap(), "old");
    }

    /// `std::fs` on a path under `state/` skips every check above, so the
    /// modules that keep files there must not list, rename or delete with it.
    #[test]
    fn the_state_modules_go_through_this_one() {
        for (name, src) in [
            ("bash_retry", include_str!("bash_retry.rs")),
            ("hook_seen", include_str!("hook_seen.rs")),
            ("handoff_state", include_str!("handoff_state.rs")),
            ("harvest_state", include_str!("harvest_state.rs")),
            ("task_state", include_str!("task_state.rs")),
            ("jsonl_log", include_str!("telemetry/jsonl_log.rs")),
        ] {
            let code = src.split("\nmod tests {").next().unwrap();
            for call in [
                "fs::read_dir(",
                "fs::rename(",
                "fs::remove_file(",
                "fs::remove_dir",
                "fs::write(",
                "fs::create_dir",
                "fs::read(",
                "File::open(",
                "File::create(",
                "OpenOptions",
            ] {
                assert!(!code.contains(call), "{name}.rs calls std::{call}");
            }
        }
    }
}
