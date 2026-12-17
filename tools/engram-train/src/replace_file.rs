//! Replace a file by renaming a finished temp file over it, on every
//! platform.
//!
//! On Unix `rename(2)` replaces the target whatever else has it open, so this
//! is exactly [`NamedTempFile::persist`].
//!
//! On Windows `persist` is `MoveFileExW(.., MOVEFILE_REPLACE_EXISTING)`, and
//! that refuses (`ERROR_ACCESS_DENIED`) while any other handle to the target
//! is open, even one opened with `FILE_SHARE_DELETE` (as every `std::fs` open
//! is). Our own lock-free readers hold such handles: the registry is read
//! without its lock on every command and hook (`FileRegistry::update_inner`'s
//! no-change fast path, `FileRegistry::load` in engram-storage), so a registration that ran
//! while another process or task was reading `registry.json` failed, and the
//! `update` that carried it was lost. So on Windows the rename goes through
//! [`std::fs::rename`] instead, which, when `MoveFileExW` is refused, renames
//! with `FileRenameInfoEx` and `FILE_RENAME_FLAG_POSIX_SEMANTICS`: that
//! replaces a target other handles hold open, as long as they share delete.
//! A holder that does not (antivirus, a search indexer, a filesystem without
//! POSIX rename) still refuses it, and only for a moment, so a refused rename
//! is retried with a short backoff for up to [`RETRY_FOR`]. The same race has
//! been seen reported as `ERROR_FILE_NOT_FOUND` while the temp file still
//! exists; that is retried too. Any other error, or one that outlasts the
//! budget, is returned with the temp file (which is removed when dropped).
//!
//! A copy of `crates/engram-storage/src/replace_file.rs` (this binary does
//! not depend on engram-storage); change both together. Here it guards the
//! custom-model `manifest.toml`, which every `engramdb` process reads without
//! a lock.

use std::fs::File;
use std::path::Path;
#[cfg(any(windows, test))]
use std::time::{Duration, Instant};

use tempfile::{NamedTempFile, PersistError};

/// How long a rename refused by another open handle is retried.
#[cfg(any(windows, test))]
const RETRY_FOR: Duration = Duration::from_secs(2);

/// The longest single wait between attempts.
#[cfg(any(windows, test))]
const MAX_DELAY: Duration = Duration::from_millis(50);

/// Rename `tmp` over `dest`, replacing it. The caller has written and, where
/// it needs durability, synced the temp file. Blocks (only on Windows, only
/// while the rename is refused) for up to two seconds; call it where a
/// blocking call is allowed.
pub fn persist_replacing(tmp: NamedTempFile, dest: &Path) -> Result<File, PersistError> {
    #[cfg(windows)]
    {
        persist_retrying(tmp, dest, RETRY_FOR, rename_over)
    }
    #[cfg(not(windows))]
    {
        tmp.persist(dest)
    }
}

/// One attempt on Windows: clear the temp file's `FILE_ATTRIBUTE_TEMPORARY`
/// (tempfile sets it, and [`NamedTempFile::persist`] clears it the same way;
/// a file left with it is one backup tools may skip), then
/// [`std::fs::rename`] it over `dest`. On failure the temp file comes back
/// whole, so the caller can retry or drop (remove) it.
#[cfg(windows)]
fn rename_over(tmp: NamedTempFile, dest: &Path) -> Result<File, PersistError> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{SetFileAttributesW, FILE_ATTRIBUTE_NORMAL};

    let (file, mut path) = tmp.into_parts();
    let wide: Vec<u16> = path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    // SAFETY: `wide` is a NUL-terminated UTF-16 path that outlives the call.
    // Best effort: a failure only leaves a caching hint on the file.
    unsafe { SetFileAttributesW(wide.as_ptr(), FILE_ATTRIBUTE_NORMAL) };
    match std::fs::rename(&path, dest) {
        Ok(()) => {
            // The name is gone; `TempPath::keep` would fail on it, and a drop
            // must not delete whatever reuses the name later.
            path.disable_cleanup(true);
            Ok(file)
        }
        Err(error) => Err(PersistError {
            error,
            file: NamedTempFile::from_parts(file, path),
        }),
    }
}

/// Whether a refused rename is worth another attempt: another handle on the
/// target (access denied, sharing or lock violation), or a "not found" while
/// the source is still there.
#[cfg(any(windows, test))]
fn is_transient(err: &std::io::Error, tmp: &NamedTempFile) -> bool {
    #[cfg(windows)]
    {
        // ERROR_ACCESS_DENIED, ERROR_SHARING_VIOLATION, ERROR_LOCK_VIOLATION.
        if matches!(err.raw_os_error(), Some(5 | 32 | 33)) {
            return true;
        }
    }
    match err.kind() {
        std::io::ErrorKind::PermissionDenied => true,
        std::io::ErrorKind::NotFound => tmp.path().exists(),
        _ => false,
    }
}

#[cfg(any(windows, test))]
fn persist_retrying(
    mut tmp: NamedTempFile,
    dest: &Path,
    budget: Duration,
    mut persist: impl FnMut(NamedTempFile, &Path) -> Result<File, PersistError>,
) -> Result<File, PersistError> {
    let deadline = Instant::now() + budget;
    let mut delay = Duration::from_millis(1);
    loop {
        match persist(tmp, dest) {
            Ok(file) => return Ok(file),
            Err(e) if Instant::now() < deadline && is_transient(&e.error, &e.file) => {
                tmp = e.file;
                std::thread::sleep(delay);
                delay = (delay * 2).min(MAX_DELAY);
            }
            Err(e) => return Err(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Error, ErrorKind, Write};

    fn temp_in(dir: &Path, text: &str) -> NamedTempFile {
        let mut tmp = NamedTempFile::new_in(dir).unwrap();
        tmp.write_all(text.as_bytes()).unwrap();
        tmp
    }

    fn refuse(tmp: NamedTempFile, kind: ErrorKind) -> Result<File, PersistError> {
        Err(PersistError {
            error: Error::new(kind, "refused"),
            file: tmp,
        })
    }

    #[test]
    fn replaces_an_existing_file() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("registry.json");
        std::fs::write(&dest, "old").unwrap();
        persist_replacing(temp_in(dir.path(), "new"), &dest).unwrap();
        assert_eq!(std::fs::read_to_string(&dest).unwrap(), "new");
    }

    #[test]
    fn a_rename_refused_while_another_handle_is_open_is_retried() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("registry.json");
        std::fs::write(&dest, "old").unwrap();
        let mut refusals = [ErrorKind::PermissionDenied, ErrorKind::NotFound].into_iter();
        persist_retrying(
            temp_in(dir.path(), "new"),
            &dest,
            RETRY_FOR,
            |t, d| match refusals.next() {
                Some(kind) => refuse(t, kind),
                None => t.persist(d),
            },
        )
        .unwrap();
        assert_eq!(std::fs::read_to_string(&dest).unwrap(), "new");
    }

    /// The case the module exists for: another handle (sharing delete, as
    /// every `std::fs` open does) holds the target while it is replaced.
    /// The reader stays open for the whole call, so only the POSIX-semantics
    /// rename can succeed: the retry would wait out its budget and fail.
    #[cfg(windows)]
    #[test]
    fn replaces_a_file_a_reader_keeps_open_without_waiting() {
        use std::io::Read;
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("registry.json");
        std::fs::write(&dest, "old").unwrap();
        let mut reader = File::open(&dest).unwrap();
        let started = std::time::Instant::now();
        persist_replacing(temp_in(dir.path(), "new"), &dest).unwrap();
        assert!(
            started.elapsed() < Duration::from_millis(500),
            "{:?}",
            started.elapsed()
        );
        let mut old = String::new();
        reader.read_to_string(&mut old).unwrap();
        assert_eq!(old, "old", "the open handle still reads the replaced file");
        drop(reader);
        assert_eq!(std::fs::read_to_string(&dest).unwrap(), "new");
    }

    #[cfg(windows)]
    #[test]
    fn replaces_a_file_another_handle_holds_open() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("registry.json");
        std::fs::write(&dest, "old").unwrap();
        let reader = File::open(&dest).unwrap();
        let holder = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            drop(reader);
        });
        persist_replacing(temp_in(dir.path(), "new"), &dest).unwrap();
        holder.join().unwrap();
        assert_eq!(std::fs::read_to_string(&dest).unwrap(), "new");
        let left: Vec<_> = std::fs::read_dir(dir.path()).unwrap().collect();
        assert_eq!(left.len(), 1, "no temp file may be left behind");
    }

    #[test]
    fn other_errors_and_an_exhausted_budget_are_returned() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("registry.json");
        let mut calls = 0;
        let err = persist_retrying(temp_in(dir.path(), "x"), &dest, RETRY_FOR, |t, _| {
            calls += 1;
            refuse(t, ErrorKind::InvalidInput)
        })
        .unwrap_err();
        assert_eq!((err.error.kind(), calls), (ErrorKind::InvalidInput, 1));

        let err = persist_retrying(
            temp_in(dir.path(), "x"),
            &dest,
            Duration::from_millis(20),
            |t, _| refuse(t, ErrorKind::PermissionDenied),
        )
        .unwrap_err();
        assert_eq!(err.error.kind(), ErrorKind::PermissionDenied);
        // The temp file comes back so the caller still owns its cleanup.
        assert!(err.file.path().exists());
    }
}
