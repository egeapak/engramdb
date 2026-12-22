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
//! A link to a regular file is still followed: a linked `config.toml` is a
//! user's choice, and a refused memory file would drop out of the index. The
//! per-machine files under `state/` are stricter (`state_file`).

use std::io::Read;
use std::path::Path;

/// Largest `config.toml`, `manifest.toml` or other settings file read.
pub const MAX_CONFIG_BYTES: u64 = 1 << 20;

/// Largest memory file read, and written (`memory_file::write_memory_file`),
/// so no memory is saved that cannot be read back.
pub const MAX_MEMORY_FILE_BYTES: u64 = 64 << 20;

/// The bytes of the regular file at `path`, at most `max` of them; a larger
/// file, or anything that is not a regular file, is an error.
pub fn read(path: &Path, max: u64) -> std::io::Result<Vec<u8>> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NONBLOCK);
    }
    let file = options.open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "not a regular file",
        ));
    }
    let too_large = || {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("larger than the {max}-byte limit"),
        )
    };
    if meta.len() > max {
        return Err(too_large());
    }
    let mut out = Vec::with_capacity(meta.len() as usize);
    // The length can be wrong (a file that grows, or one in `/proc`).
    file.take(max.saturating_add(1)).read_to_end(&mut out)?;
    if out.len() as u64 > max {
        return Err(too_large());
    }
    Ok(out)
}

/// [`read`] as UTF-8 text.
pub fn read_text(path: &Path, max: u64) -> std::io::Result<String> {
    String::from_utf8(read(path, max)?).map_err(|e| {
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
    off_runtime(path, |p| read_text(p, MAX_MEMORY_FILE_BYTES)).await
}

/// A memory file's bytes, off the async runtime.
pub async fn read_memory_file_bytes(path: &Path) -> std::io::Result<Vec<u8>> {
    off_runtime(path, |p| read(p, MAX_MEMORY_FILE_BYTES)).await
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
    fn devices_and_fifos_are_refused_and_linked_files_are_not() {
        use std::os::unix::ffi::OsStrExt;
        let tmp = TempDir::new().unwrap();
        let link = tmp.path().join("config.toml");
        std::os::unix::fs::symlink("/dev/zero", &link).unwrap();
        assert!(read(&link, u64::MAX).is_err(), "/dev/zero was read");

        let fifo = tmp.path().join("fifo");
        let c = std::ffi::CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: a valid NUL-terminated path.
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);
        assert!(read(&fifo, 5).is_err(), "a FIFO was read");

        let real = tmp.path().join("real");
        std::fs::write(&real, "ok").unwrap();
        let link = tmp.path().join("linked");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        assert_eq!(read_text(&link, 5).unwrap(), "ok");
    }

    /// Every reader of a committed file in this crate goes through this
    /// module: one plain read is enough for a link to `/dev/zero`.
    #[test]
    fn committed_files_are_only_read_through_this_module() {
        for (name, src) in [
            ("manifest", include_str!("manifest.rs")),
            ("worktree", include_str!("worktree.rs")),
            ("store/mod", include_str!("store/mod.rs")),
            ("store/list", include_str!("store/list.rs")),
            ("store/chunks", include_str!("store/chunks.rs")),
            ("store/staleness", include_str!("store/staleness.rs")),
            ("store/apply", include_str!("store/apply.rs")),
            ("store/scan", include_str!("store/scan.rs")),
            ("store/reindex", include_str!("store/reindex.rs")),
            ("store/write", include_str!("store/write.rs")),
        ] {
            let code = src.split("\nmod tests {").next().unwrap();
            for call in ["fs::read_to_string(", "fs::read(", "File::open(&path"] {
                assert!(!code.contains(call), "{name}.rs calls {call}");
            }
        }
    }
}
