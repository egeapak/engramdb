//! The one reader for files a repository can choose: the project config, the
//! manifest and the memory files under `.engramdb/`.
//!
//! `.engramdb/` is committed, and git stores symlinks, so any of these paths
//! can be a link to `/dev/zero` in a fresh clone. A plain `read_to_string`
//! follows it and reads until memory runs out, in a hook that runs on every
//! tool call or in the shared daemon. [`read`] therefore opens without
//! blocking (a FIFO), requires a regular file on the *opened* handle, and
//! stops at a size limit.
//!
//! A settings file may be a link to a regular file: a linked `config.toml` is
//! a user's choice. A memory file may not ([`read_memory`]): a repository
//! could commit a link to any file of the user, and its text would reach the
//! agent, the index and the sync server. A linked memory file is one that
//! does not read, never a missing one: its row and vectors stay, no delete is
//! sent, and `doctor` and `reindex` name it.

use std::io::Read;
use std::path::Path;

/// Largest `config.toml`, `manifest.toml` or other settings file read.
pub const MAX_CONFIG_BYTES: u64 = 1 << 20;

/// Largest memory file read, and written (`memory_file::write_memory_file`),
/// so no memory is saved that cannot be read back.
pub const MAX_MEMORY_FILE_BYTES: u64 = 64 << 20;

/// Most bytes of memory files one directory pass of a rebuild or a scan holds
/// at once: it parses every file before it writes any row. Past it the
/// largest files are left out and reported (`MemoryStore::scan_dir`). Unit
/// tests use a small one.
pub const MAX_SCAN_BYTES: u64 = if cfg!(test) { 8 << 20 } else { 256 << 20 };

/// The bytes of the regular file at `path`, at most `max` of them; a larger
/// file, or anything that is not a regular file, is an error.
pub fn read(path: &Path, max: u64) -> std::io::Result<Vec<u8>> {
    read_opened(open_regular(path, Links::Follow)?, max)
}

/// [`read`] for a memory file, up to [`MAX_MEMORY_FILE_BYTES`]: a link is an
/// error.
pub fn read_memory(path: &Path) -> std::io::Result<Vec<u8>> {
    read_opened(open_regular(path, Links::Refuse)?, MAX_MEMORY_FILE_BYTES)
}

/// [`read_memory`] as UTF-8 text.
pub fn read_memory_text(path: &Path) -> std::io::Result<String> {
    utf8(read_memory(path)?)
}

fn read_opened((file, len): (std::fs::File, u64), max: u64) -> std::io::Result<Vec<u8>> {
    let too_large = || {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("larger than the {max}-byte limit"),
        )
    };
    if len > max {
        return Err(too_large());
    }
    let mut out = Vec::with_capacity(len as usize);
    // The length can be wrong (a file that grows, or one in `/proc`).
    file.take(max.saturating_add(1)).read_to_end(&mut out)?;
    if out.len() as u64 > max {
        return Err(too_large());
    }
    Ok(out)
}

/// The first `len` bytes of the memory file at `path`, or all of a shorter
/// one.
pub fn read_memory_start(path: &Path, len: u64) -> std::io::Result<Vec<u8>> {
    let mut out = Vec::new();
    open_regular(path, Links::Refuse)?
        .0
        .take(len)
        .read_to_end(&mut out)?;
    Ok(out)
}

/// What to do when the last component of a path is a link.
#[derive(Clone, Copy, PartialEq)]
enum Links {
    Follow,
    Refuse,
}

/// Opens the regular file at `path` (links are followed) for a reader that
/// bounds itself, and gives its length. Anything else, such as a FIFO, whose
/// open or read would wait for ever, is an error.
pub(crate) fn open(path: &Path) -> std::io::Result<(std::fs::File, u64)> {
    open_regular(path, Links::Follow)
}

/// Open without blocking and require a regular file; also its length.
fn open_regular(path: &Path, links: Links) -> std::io::Result<(std::fs::File, u64)> {
    let refuse = links == Links::Refuse;
    // For the message, and the only check off Unix.
    if refuse && crate::state_file::is_link(&std::fs::symlink_metadata(path)?) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "it is a link, and a linked memory file is not read; replace the link with the file",
        ));
    }
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let nofollow = if refuse { libc::O_NOFOLLOW } else { 0 };
        options.custom_flags(libc::O_NONBLOCK | nofollow);
    }
    let file = options.open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "not a regular file",
        ));
    }
    Ok((file, meta.len()))
}

/// [`read`] as UTF-8 text.
pub fn read_text(path: &Path, max: u64) -> std::io::Result<String> {
    utf8(read(path, max)?)
}

fn utf8(bytes: Vec<u8>) -> std::io::Result<String> {
    String::from_utf8(bytes).map_err(|e| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("stream did not contain valid UTF-8 ({})", e.utf8_error()),
        )
    })
}

/// A settings file (`config.toml`, `manifest.toml`), off the async runtime.
pub async fn read_config_file(path: &Path) -> std::io::Result<String> {
    off_runtime(path, |p| read_text(p, MAX_CONFIG_BYTES)).await
}

/// A memory file's text, off the async runtime.
pub async fn read_memory_file(path: &Path) -> std::io::Result<String> {
    off_runtime(path, read_memory_text).await
}

/// A memory file's bytes, off the async runtime.
pub async fn read_memory_file_bytes(path: &Path) -> std::io::Result<Vec<u8>> {
    off_runtime(path, read_memory).await
}

async fn off_runtime<T: Send + 'static>(
    path: &Path,
    read: impl FnOnce(&Path) -> std::io::Result<T> + Send + 'static,
) -> std::io::Result<T> {
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || read(&path))
        .await
        .map_err(std::io::Error::other)?
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn a_file_is_read_up_to_the_limit() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("f");
        std::fs::write(&path, "12345").unwrap();
        assert_eq!(read_text(&path, 5).unwrap(), "12345");
        let err = read_text(&path, 4).unwrap_err();
        assert!(err.to_string().contains("4-byte limit"), "{err}");
        std::fs::write(&path, [0xff]).unwrap();
        assert_eq!(
            read_text(&path, 5).unwrap_err().kind(),
            std::io::ErrorKind::InvalidData
        );
        assert_eq!(
            read_text(&tmp.path().join("none"), 5).unwrap_err().kind(),
            std::io::ErrorKind::NotFound
        );
        assert!(read_text(tmp.path(), 5).is_err(), "a directory");
    }

    #[cfg(unix)]
    #[test]
    fn devices_and_fifos_are_refused_and_only_settings_may_be_linked() {
        use std::os::unix::ffi::OsStrExt;
        let tmp = TempDir::new().unwrap();
        let link = tmp.path().join("config.toml");
        std::os::unix::fs::symlink("/dev/zero", &link).unwrap();
        // A small limit, so that a read of the device fails this test on its
        // error and does not use up the machine's memory.
        let err = read(&link, 4096).unwrap_err();
        assert!(err.to_string().contains("not a regular file"), "{err}");

        let fifo = tmp.path().join("fifo");
        let c = std::ffi::CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: a valid NUL-terminated path.
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);
        assert!(read(&fifo, 5).is_err(), "a FIFO was read");
        // A transcript path comes from a hook's JSON: opening a FIFO there
        // would block until somebody writes to it.
        let opts = crate::transcripts::ParseOptions::default();
        assert!(crate::transcripts::parse_session(&fifo, opts).is_err());
        assert_eq!(crate::transcripts::last_assistant_text(&fifo, 5), None);
        assert!(crate::transcript_archive::archive_transcript("p1", "s-1", &fifo).is_err());

        let real = tmp.path().join("real");
        std::fs::write(&real, "ok").unwrap();
        let link = tmp.path().join("linked");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        assert_eq!(read_text(&link, 5).unwrap(), "ok");
        for linked in [link, tmp.path().join("dangling")] {
            let _ = std::os::unix::fs::symlink("nowhere", &linked);
            for err in [
                read_memory(&linked).unwrap_err(),
                read_memory_start(&linked, 5).unwrap_err(),
            ] {
                assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput, "{err}");
                assert!(err.to_string().contains("a link"), "{err}");
            }
        }
        assert_eq!(read_memory_text(&real).unwrap(), "ok");
    }

    /// Files with a plain read, and what they read. None of it is a file
    /// under a project's `.engramdb/`, which is all a clone brings along.
    const PLAIN_READS: &[(&str, &str)] = &[
        (
            "crates/engram-cli/src/commands/add.rs",
            "a file the user names, our temp file",
        ),
        (
            "crates/engram-cli/src/commands/handoff.rs",
            "a file the user names, our temp file",
        ),
        (
            "crates/engram-cli/src/commands/harvest.rs",
            "a file the user names, our temp file",
        ),
        (
            "crates/engram-cli/src/commands/setup.rs",
            "Claude Code's settings, run by hand",
        ),
        (
            "crates/engram-cli/src/commands/update.rs",
            "a file the user names",
        ),
        (
            "crates/engram-dashboard/src/assets.rs",
            "the developer's asset directory",
        ),
        (
            "crates/engram-storage/src/backend/lmdb/env.rs",
            "directories in the data dir",
        ),
        (
            "crates/engram-storage/src/backend/lmdb/file_length.rs",
            "index files in the data dir",
        ),
        (
            "crates/engram-storage/src/backup_tables.rs",
            "a backup's tables",
        ),
        (
            "crates/engram-storage/src/config.rs",
            "the global config file",
        ),
        ("crates/engram-storage/src/project_id.rs", "git's own files"),
        (
            "crates/engram-storage/src/registry.rs",
            "the registry in the data dir",
        ),
        (
            "crates/engram-storage/src/state_file.rs",
            "state files, by its own rules",
        ),
        (
            "crates/engram-storage/src/store/git_rule.rs",
            "git's own files",
        ),
        (
            "crates/engram-storage/src/store/mod.rs",
            "a directory, to sync it",
        ),
        (
            "crates/engram-storage/src/transcript_archive.rs",
            "transcripts and their copies",
        ),
        (
            "crates/engram-types/src/config.rs",
            "a file the caller names",
        ),
        ("src/daemon/logging.rs", "the daemon's log"),
        ("src/lib.rs", "a test over the sources"),
        ("src/ops/doctor.rs", "files in the home directory"),
        ("src/sync/backup.rs", "a backup"),
        ("src/sync/blobs.rs", "blobs in the data dir"),
        ("src/sync/client.rs", "the token file"),
    ];
    /// Crates that read model files only, and test code.
    const SKIPPED_CRATES: &[&str] = &[
        "engram-burn",
        "engram-infer",
        "engram-kernels",
        "engram-models",
        "engram-test-support",
    ];

    /// One plain read of a committed file is enough for a link to
    /// `/dev/zero`, so a file with one has to be in the list above.
    #[test]
    fn committed_files_are_only_read_through_this_module() {
        fn walk(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
            for e in std::fs::read_dir(dir).unwrap().flatten() {
                if e.file_type().unwrap().is_dir() {
                    walk(&e.path(), out);
                } else if e.path().extension().is_some_and(|x| x == "rs") {
                    out.push(e.path());
                }
            }
        }
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(2)
            .unwrap();
        let mut files = Vec::new();
        walk(&root.join("src"), &mut files);
        for krate in std::fs::read_dir(root.join("crates")).unwrap().flatten() {
            let name = krate.file_name();
            if !SKIPPED_CRATES.iter().any(|s| name == *s) {
                walk(&krate.path().join("src"), &mut files);
            }
        }
        assert!(files.len() > 100, "found only {} files", files.len());

        // Built from pieces so this file does not match itself.
        let calls = ["fs::read_to_string", "fs::read", "File::open"].map(|c| format!("{c}("));
        // `Handoffs::read(` is not a call of `fs::read`.
        let has = |line: &str, call: &str| {
            line.match_indices(call)
                .any(|(at, _)| !line[..at].ends_with(|c: char| c.is_alphanumeric()))
        };
        let mut plain = Vec::new();
        for file in files {
            let name = file.strip_prefix(root).unwrap().to_string_lossy();
            let name = name.replace('\\', "/");
            let stem = file.file_stem().unwrap().to_string_lossy();
            if name.contains("/tests/")
                || stem.ends_with("tests")
                || stem == "test_support"
                || stem == "testutil"
            {
                continue;
            }
            let text = std::fs::read_to_string(&file).unwrap();
            let code = text
                .lines()
                // The first test module ends a file's own code.
                .take_while(|l| !(l.starts_with("mod ") && l.ends_with("tests {")))
                .filter(|l| !l.trim_start().starts_with("//"));
            if code.into_iter().any(|l| calls.iter().any(|c| has(l, c))) {
                plain.push(name);
            }
        }
        plain.sort();
        let listed: Vec<&str> = PLAIN_READS.iter().map(|(f, _)| *f).collect();
        let new: Vec<&String> = plain
            .iter()
            .filter(|f| !listed.contains(&f.as_str()))
            .collect();
        assert!(
            new.is_empty(),
            "{new:?}: read files under .engramdb/ with bounded_read (or state_file); \
             for any other file, say in PLAIN_READS what it reads"
        );
        let gone: Vec<&&str> = listed
            .iter()
            .filter(|f| !plain.iter().any(|p| p == **f))
            .collect();
        assert!(gone.is_empty(), "no plain read any more: {gone:?}");
    }
}
