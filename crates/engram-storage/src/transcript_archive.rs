//! Compressed archives of Claude Code session transcripts.
//!
//! Claude Code prunes its own transcripts (there is a `~/.claude/.last-cleanup`
//! marker). Once a transcript is gone, the conversation is unrecoverable and
//! any memory derived from it has no evidence behind it. Archiving a copy when
//! a session *ends* is what makes it possible to harvest a conversation weeks
//! later, and what lets `harvest ledger export` show the source behind a
//! memory that was created months ago.
//!
//! Archiving at harvest time would protect nothing — you necessarily still
//! hold the transcript at that moment. The point of this module is the copy
//! taken at `SessionEnd`.
//!
//! ## Location
//!
//! Archives live at
//! `<global_data_dir>/projects/<root_id>/transcripts/<session-id>.jsonl.zst`,
//! **never** under the project's `.engramdb/`. See
//! [`paths::transcript_archive_dir`](crate::paths::transcript_archive_dir) for
//! why that distinction is load-bearing rather than cosmetic.
//!
//! ## Bounds
//!
//! Real transcripts compress about 4.5x — noticeably less than the ~10x one
//! might assume, because the bulk of a transcript is high-entropy tool output
//! rather than repetitive structure. A 2.9 MB session lands around 650 KB, so
//! the default 2 GiB budget holds on the order of a few thousand sessions.
//! Both an age limit and a total-size limit apply, with oldest-first eviction.

use crate::error::Result;
use crate::paths;
use chrono::{DateTime, Duration, Utc};
use engram_harness::HarnessId;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// Compression level. 3 is zstd's default: it runs at roughly gzip -1 speed
/// while compressing better than gzip -9. Session teardown must not stall, so
/// throughput matters more here than the last few percent of ratio.
const ZSTD_LEVEL: i32 = 3;

/// Extension used for archived transcripts.
pub const ARCHIVE_EXT: &str = "jsonl.zst";

/// A stored archive, as recorded in the harvest ledger.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArchiveRef {
    /// File name within the project's archive directory.
    pub file_name: String,
    /// Size of the compressed archive.
    pub bytes: u64,
    /// Size of the original transcript.
    pub original_bytes: u64,
    /// SHA-256 of the *uncompressed* transcript, so an export can be shown to
    /// round-trip intact.
    pub sha256: String,
    pub archived_at: DateTime<Utc>,
    /// SHA-256 of the *compressed* file: the blob the copy travels as
    /// between devices (`/sync/v1/blobs/{sha256}`). `None` in a reference
    /// written before copies replicated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blob_sha256: Option<String>,
    /// The harness that wrote the log. An id this build does not know is kept
    /// as it is.
    #[serde(default, skip_serializing_if = "HarnessId::is_default")]
    pub harness: HarnessId,
    /// Taken at the end of a turn, so the session may go on: sync announces
    /// the copy once it is quiet (`transcript_sync::announce_quiet`). Never
    /// cleared; the op log says what was announced.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub announce_when_quiet: bool,
}

impl ArchiveRef {
    /// Compression ratio achieved, for reporting.
    pub fn ratio(&self) -> f64 {
        if self.bytes == 0 {
            return 0.0;
        }
        self.original_bytes as f64 / self.bytes as f64
    }
}

/// Absolute path of an archive within a project's archive directory.
///
/// The single choke point for archiving, exporting, and removing, so the
/// session-id check lives here: ids come from hook event JSON and MCP tool
/// arguments, and `Path::join` would happily resolve `../..` out of the data
/// dir or let an absolute id replace the base outright.
pub fn archive_path(project_id: &str, session_id: &str) -> Result<PathBuf> {
    // The project id is the *other* half of the same join, and it is no more
    // trustworthy than the session id: it reaches here from
    // `resolve_root_project_id`, which returns `parent_project_id` verbatim
    // out of the user-writable `registry.json`. Unchecked, it is an
    // arbitrary-path write, read **and delete** primitive — `remove_archive`
    // and `prune_archives` both unlink through this function.
    //
    // Ids are 16 hex characters from `compute_project_id`, plus the
    // underscore-prefixed well-known global id, so the accepted set can be
    // narrow without excluding anything legitimate.
    if project_id.is_empty()
        || project_id.len() > 64
        || !project_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return Err(crate::error::StorageError::Validation(format!(
            "invalid project id {project_id:?}: expected a plain identifier \
             (letters, digits, '_', '-') that is not a path"
        )));
    }
    if !crate::transcripts::is_valid_session_id(session_id) {
        return Err(crate::error::StorageError::Validation(format!(
            "invalid session id {session_id:?}: expected a plain identifier \
             (letters, digits, '-', '_', '.') that is not a path"
        )));
    }
    Ok(paths::transcript_archive_dir(project_id)?.join(format!("{session_id}.{ARCHIVE_EXT}")))
}

/// Compress `transcript` into the project's archive directory.
///
/// Streams through a fixed buffer rather than reading the transcript into
/// memory: transcripts reach tens of megabytes, and this runs during session
/// teardown. Writes to a temp file and renames, so a crash mid-write cannot
/// leave a truncated archive that later reads as a valid-but-short session.
///
/// Re-archiving an existing session overwrites it, which makes the operation
/// idempotent for a hook that may fire more than once.
pub fn archive_transcript(
    project_id: &str,
    session_id: &str,
    transcript: &Path,
) -> Result<ArchiveRef> {
    let dest = archive_path(project_id, session_id)?;
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
        restrict_to_owner(parent, 0o700);
    }

    // A temp name unique per *call*, not per process: the daemon runs every
    // session's SessionEnd hook in one process, so a pid-derived name was
    // shared by two archives of one session and they interleaved into a
    // corrupt file that still renamed into place looking valid. `tempfile`
    // creates it 0600 and removes it when dropped, which covers every error
    // path below; a leftover would be invisible to `list_archives` (it does
    // not end in `.jsonl.zst`) and so to the size budget.
    let parent = dest.parent().unwrap_or_else(|| Path::new("."));
    let tmp = tempfile::Builder::new()
        .prefix(&format!(".{session_id}."))
        .suffix(".tmp")
        .tempfile_in(parent)?;
    let mut out = HashingWriter {
        inner: tmp.as_file(),
        hasher: Sha256::new(),
    };
    let (hasher, original_bytes) = compress_into(transcript, &mut out)?;
    let blob_hasher = out.hasher;
    // Before the rename: a rename that reaches the disk ahead of the data it
    // names is a truncated archive after a power cut, and the ledger would
    // record it as collected.
    tmp.as_file().sync_all()?;
    crate::replace_file::persist_replacing(tmp, &dest).map_err(|e| e.error)?;
    sync_dir(parent);
    restrict_to_owner(&dest, 0o600);
    let bytes = std::fs::metadata(&dest).map(|m| m.len()).unwrap_or(0);

    Ok(ArchiveRef {
        file_name: dest
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default(),
        bytes,
        original_bytes,
        sha256: hex_digest(hasher),
        archived_at: Utc::now(),
        blob_sha256: Some(hex_digest(blob_hasher)),
        harness: crate::harnesses::of_log(transcript)?.id(),
        announce_when_quiet: false,
    })
}

/// A writer that hashes what passes through it.
struct HashingWriter<W> {
    inner: W,
    hasher: Sha256,
}

impl<W: std::io::Write> std::io::Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// SHA-256 of bytes, lowercase hex.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex_digest(h)
}

/// What a replicated copy must be: the compressed blob's digest and size,
/// and the plaintext's digest and size (server plan §7.4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlobExpect<'a> {
    pub blob_sha256: &'a str,
    pub sha256: &'a str,
    pub original_bytes: u64,
}

/// Install a copy received from another replica as this project's copy of
/// the session. The compressed bytes must hash to `expect.blob_sha256`,
/// and they must decompress, within the recorded size, to bytes that hash
/// to `expect.sha256` (the bounded decoder of [`export_archive_bounded`]).
/// Written through a temp file and renamed, 0600 in a 0700 directory, like
/// [`archive_transcript`]. Returns the reference the ledger records.
pub fn install_blob(
    project_id: &str,
    session_id: &str,
    compressed: &[u8],
    expect: &BlobExpect<'_>,
) -> Result<ArchiveRef> {
    use std::io::{Read, Write};
    let invalid = |m: String| crate::error::StorageError::Validation(m);
    if sha256_hex(compressed) != expect.blob_sha256 {
        return Err(invalid(format!(
            "the copy of session {session_id} does not match its digest"
        )));
    }
    let limit = expect
        .original_bytes
        .saturating_add(64 * 1024)
        .min(MAX_RESTORED_BYTES);
    let mut decoder = zstd::stream::Decoder::new(compressed)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    let mut total: u64 = 0;
    loop {
        let n = decoder.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > limit {
            return Err(invalid(format!(
                "the copy of session {session_id} expands past {limit} bytes"
            )));
        }
        hasher.update(&buf[..n]);
    }
    if hex_digest(hasher) != expect.sha256 {
        return Err(invalid(format!(
            "the copy of session {session_id} does not decompress to its transcript"
        )));
    }
    let dest = archive_path(project_id, session_id)?;
    let parent = dest
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    std::fs::create_dir_all(&parent)?;
    restrict_to_owner(&parent, 0o700);
    let mut tmp = tempfile::Builder::new()
        .prefix(&format!(".{session_id}."))
        .suffix(".tmp")
        .tempfile_in(&parent)?;
    tmp.as_file_mut().write_all(compressed)?;
    tmp.as_file().sync_all()?;
    crate::replace_file::persist_replacing(tmp, &dest).map_err(|e| e.error)?;
    sync_dir(&parent);
    restrict_to_owner(&dest, 0o600);
    Ok(ArchiveRef {
        file_name: dest
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default(),
        bytes: compressed.len() as u64,
        original_bytes: total,
        sha256: expect.sha256.to_string(),
        archived_at: Utc::now(),
        blob_sha256: Some(expect.blob_sha256.to_string()),
        harness: HarnessId::default(),
        announce_when_quiet: false,
    })
}

/// Restrict a path to its owner, best-effort.
///
/// An archive is a verbatim conversation — shell output, pasted credentials,
/// another client's source — kept for a year by default. Default `0644` would
/// leave every one of them readable by any local account, so these get the
/// same treatment `daemon::transport` already gives its socket. No-op off
/// unix; a failure is not worth failing the archive over.
fn restrict_to_owner(path: &Path, mode: u32) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode));
    }
    #[cfg(not(unix))]
    let _ = (path, mode);
}

/// Make a rename in `dir` durable, best-effort (not every filesystem lets a
/// directory be synced, and the file is already in place).
fn sync_dir(dir: &Path) {
    #[cfg(unix)]
    if let Ok(handle) = std::fs::File::open(dir) {
        let _ = handle.sync_all();
    }
    #[cfg(not(unix))]
    let _ = dir;
}

/// Stream `src` through zstd into `out`, returning the plaintext hasher and
/// the original size.
///
/// Hashes as the bytes stream past, so integrity costs one pass rather than a
/// second read of a file that can be tens of megabytes. `out` is the caller's
/// temp file, created owner-only: the archive is a verbatim conversation and
/// must never be 0644, not even for the compression window.
fn compress_into(src: &Path, out: impl std::io::Write) -> Result<(Sha256, u64)> {
    use std::io::{Read, Write};

    let (mut input, _) = crate::bounded_read::open(src)?;
    let original_bytes = input.metadata().map(|m| m.len()).unwrap_or(0);
    let mut encoder = zstd::stream::Encoder::new(out, ZSTD_LEVEL)?;

    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = input.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        encoder.write_all(&buf[..n])?;
    }
    encoder.finish()?;
    Ok((hasher, original_bytes))
}

/// Decompress an archive to `dest`.
///
/// Returns the SHA-256 of the restored bytes so the caller can compare it
/// against the [`ArchiveRef`] recorded at archive time.
pub fn export_archive(project_id: &str, session_id: &str, dest: &Path) -> Result<String> {
    export_archive_bounded(project_id, session_id, dest, None)
}

/// Absolute ceiling on a restored transcript, for callers with no recorded
/// original size to check against.
///
/// zstd is a compression bomb like any other codec — a hand-crafted 8 KB
/// archive expands to 268 MB, measured. Without a ceiling, `export` and the
/// `harvest show` archive fallback fill the disk before the checksum that
/// would have caught the tampering is ever computed. This bound is generous
/// against `archive_max_transcript_bytes` (16 MiB) so it only ever fires on
/// something pathological.
pub const MAX_RESTORED_BYTES: u64 = 256 * 1024 * 1024;

/// [`export_archive`], with the expected plaintext size when the caller knows
/// it.
///
/// Every caller that reached here through the ledger *does* know it —
/// `ArchiveRef::original_bytes` was recorded at archive time — so passing it
/// turns a generous backstop into an exact check.
pub fn export_archive_bounded(
    project_id: &str,
    session_id: &str,
    dest: &Path,
    expected_bytes: Option<u64>,
) -> Result<String> {
    let src = archive_path(project_id, session_id)?;
    let input = std::fs::File::open(&src)?;
    let mut decoder = zstd::stream::Decoder::new(input)?;

    // Allow a little slack over the recorded size so a legitimate archive can
    // never trip the check, while still bounding a bomb to ~the real size.
    let limit = expected_bytes
        .map(|n| n.saturating_add(64 * 1024).min(MAX_RESTORED_BYTES))
        .unwrap_or(MAX_RESTORED_BYTES);

    let parent = match dest.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    std::fs::create_dir_all(parent)?;
    // Written beside `dest` and renamed only after the last read succeeded.
    // Writing `dest` directly left a partial file whenever the decoder failed
    // midway (a truncated or corrupt archive): a transcript that parses as a
    // valid-but-short session. The temp removes itself on every early return.
    let mut prefix = std::ffi::OsString::from(".");
    prefix.push(dest.file_name().unwrap_or_default());
    prefix.push(".");
    let mut tmp = tempfile::Builder::new()
        .prefix(&prefix)
        .suffix(".tmp")
        .tempfile_in(parent)?;

    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    let mut total: u64 = 0;
    loop {
        use std::io::{Read, Write};
        let n = decoder.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > limit {
            return Err(crate::error::StorageError::Validation(format!(
                "archive for session {session_id} expands past {limit} bytes; \
                 refusing to continue (the stored archive may be corrupt or crafted)"
            )));
        }
        hasher.update(&buf[..n]);
        tmp.as_file_mut().write_all(&buf[..n])?;
    }
    tmp.as_file().sync_all()?;
    crate::replace_file::persist_replacing(tmp, dest).map_err(|e| e.error)?;
    Ok(hex_digest(hasher))
}

/// Lowercase hex of a finished SHA-256.
///
/// sha2 0.11's `finalize` returns a `hybrid_array::Array` that no longer
/// implements `LowerHex`, so `{:x}` does not compile — same gotcha already
/// documented in `project_id::hash_to_id`.
fn hex_digest(hasher: Sha256) -> String {
    engram_types::hex::lower_hex(&hasher.finalize())
}

/// Remove one session's archive. Returns whether a file was deleted.
pub fn remove_archive(project_id: &str, session_id: &str) -> Result<bool> {
    let path = archive_path(project_id, session_id)?;
    if !path.exists() {
        return Ok(false);
    }
    std::fs::remove_file(&path)?;
    Ok(true)
}

/// One archive on disk, as discovered by a directory scan.
#[derive(Debug, Clone)]
pub struct StoredArchive {
    pub session_id: String,
    pub path: PathBuf,
    pub bytes: u64,
    pub modified: DateTime<Utc>,
}

/// List every archive for a project, oldest first.
///
/// A missing directory lists as empty: archiving may be disabled, or the
/// project may simply never have ended a session.
pub fn list_archives(project_id: &str) -> Result<Vec<StoredArchive>> {
    let dir = paths::transcript_archive_dir(project_id)?;
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let suffix = format!(".{ARCHIVE_EXT}");
    let mut out = Vec::new();
    for entry in std::fs::read_dir(&dir)? {
        let Ok(entry) = entry else { continue };
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        let Some(session_id) = name.strip_suffix(&suffix) else {
            continue;
        };
        let Ok(meta) = entry.metadata() else { continue };
        let modified = meta
            .modified()
            .ok()
            .map(DateTime::<Utc>::from)
            .unwrap_or_else(Utc::now);
        out.push(StoredArchive {
            session_id: session_id.to_string(),
            path,
            bytes: meta.len(),
            modified,
        });
    }
    out.sort_by_key(|a| a.modified);
    Ok(out)
}

/// Total bytes currently held by a project's archives.
pub fn total_bytes(project_id: &str) -> Result<u64> {
    Ok(list_archives(project_id)?.iter().map(|a| a.bytes).sum())
}

/// What an eviction pass did (or, in dry-run, would do).
#[derive(Debug, Clone, Default)]
pub struct PruneOutcome {
    /// Sessions whose copy is gone (in dry-run: would be). Never includes a
    /// copy whose removal failed — callers clear ledger references from this
    /// list, and clearing one for a file still on disk orphans the file.
    pub removed: Vec<String>,
    pub bytes_freed: u64,
    pub bytes_remaining: u64,
    /// Copies an eviction chose but could not delete: `(session id, error)`.
    /// Their bytes count as remaining, not freed.
    pub failed: Vec<(String, String)>,
    /// Bytes held by copies a memory cites as its evidence, and so exempt from
    /// both limits.
    pub pinned_bytes: u64,
    /// How many copies those bytes are spread over.
    pub pinned_count: usize,
}

/// Evict archives past the retention limits, oldest first, sparing pinned ones.
///
/// Age is applied before size, so an over-budget store first drops genuinely
/// stale archives and only then eats into recent ones. `max_bytes == 0`
/// disables the size limit; `retention_days == None` disables the age limit.
///
/// # Pinning
///
/// A copy whose session id is in `pinned` is never evicted by either limit.
/// The pin is what makes a memory's provenance mean something: a memory that
/// cites a conversation nobody can read any more is an assertion with no
/// evidence behind it, and the whole reason the copy is taken at session end is
/// that Claude Code will delete the original.
///
/// **The budget is therefore measured over the *unpinned* copies only.** The
/// alternative — counting pinned bytes toward the cap — would make a large
/// harvested history silently evict every unpinned copy to make room for files
/// it is not allowed to touch, which is a limit enforced against the user in
/// the guise of a limit they set. Over-budget pinned bytes are instead reported
/// ([`PruneOutcome::pinned_bytes`]) so `doctor` can show the state.
///
/// The caller supplies `pinned`; this module cannot compute it (it would have
/// to read memories, and storage does not depend on `ops`). A caller that
/// *cannot* determine the pinned set must not call this with an empty one — an
/// unknown pin is indistinguishable here from an absent one, and the difference
/// is a deleted transcript.
pub fn prune_archives(
    project_id: &str,
    retention_days: Option<u64>,
    max_bytes: u64,
    dry_run: bool,
    pinned: &std::collections::HashSet<String>,
) -> Result<PruneOutcome> {
    let archives = list_archives(project_id)?;
    let mut outcome = PruneOutcome::default();
    let mut keep: Vec<&StoredArchive> = Vec::new();
    for archive in &archives {
        if pinned.contains(&archive.session_id) {
            outcome.pinned_bytes += archive.bytes;
            outcome.pinned_count += 1;
        }
    }

    // Fallible throughout: `Duration::days` panics past ~1e11 days and
    // `DateTime - Duration` panics on underflow, and this runs inside the
    // SessionEnd hook whose fail-open backstop is `Result`-based and cannot
    // catch a panic. A `u64` past `i64::MAX` would also wrap *negative* under
    // `as i64`, putting the cutoff in the future and silently deleting every
    // archive — so an unrepresentable retention means "keep", never "evict".
    let cutoff = retention_days.and_then(|d| {
        i64::try_from(d)
            .ok()
            .and_then(Duration::try_days)
            .and_then(|delta| Utc::now().checked_sub_signed(delta))
    });
    for archive in &archives {
        let too_old = cutoff.is_some_and(|c| archive.modified < c);
        if too_old && !pinned.contains(&archive.session_id) {
            outcome.removed.push(archive.session_id.clone());
            outcome.bytes_freed += archive.bytes;
        } else {
            keep.push(archive);
        }
    }

    if max_bytes > 0 {
        // Measured over unpinned copies only — see the pinning note above.
        let mut unpinned: u64 = keep
            .iter()
            .filter(|a| !pinned.contains(&a.session_id))
            .map(|a| a.bytes)
            .sum();
        // `keep` is oldest-first, so walking from the front evicts the oldest
        // survivors until the budget is met; a pinned one is stepped over
        // rather than stopping the walk, or one ancient pinned copy would
        // shield every younger file behind it.
        let mut idx = 0;
        let mut evicted = Vec::new();
        while unpinned > max_bytes && idx < keep.len() {
            let archive = keep[idx];
            idx += 1;
            if pinned.contains(&archive.session_id) {
                continue;
            }
            outcome.removed.push(archive.session_id.clone());
            outcome.bytes_freed += archive.bytes;
            unpinned -= archive.bytes;
            evicted.push(archive.session_id.clone());
        }
        keep.retain(|a| !evicted.contains(&a.session_id));
    }
    outcome.bytes_remaining = keep.iter().map(|a| a.bytes).sum();

    if !dry_run {
        let sizes: std::collections::HashMap<&str, u64> = archives
            .iter()
            .map(|a| (a.session_id.as_str(), a.bytes))
            .collect();
        let chosen = std::mem::take(&mut outcome.removed);
        for session_id in chosen {
            // `Ok(false)` — already gone — is as removed as it gets.
            match remove_archive(project_id, &session_id) {
                Ok(_) => outcome.removed.push(session_id),
                Err(e) => {
                    let bytes = sizes.get(session_id.as_str()).copied().unwrap_or(0);
                    outcome.bytes_freed = outcome.bytes_freed.saturating_sub(bytes);
                    outcome.bytes_remaining += bytes;
                    tracing::warn!(
                        "transcript copy for session {session_id} could not be removed ({e}); \
                         it stays on disk and in the ledger"
                    );
                    outcome.failed.push((session_id, e.to_string()));
                }
            }
        }
    }
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    /// A project id no other test in this process uses: 16 hex characters
    /// from the pid and a counter (the format `archive_path` accepts).
    ///
    /// Every test runs against the armed per-process data dir and keys its
    /// copies by a fresh id, rather than moving `ENGRAMDB_DATA_DIR` per test,
    /// which raced every other test of a `cargo test` process.
    pub(super) fn unique_project_id() -> String {
        static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        format!("{:08x}{n:08x}", std::process::id())
    }

    /// Run `f` with a project id of its own (see [`unique_project_id`]).
    fn with_project<T>(f: impl FnOnce(&str) -> T) -> T {
        f(&unique_project_id())
    }

    /// No memory cites anything — the state of a store that has never
    /// harvested, and the control for every pinning test below.
    fn no_pins() -> std::collections::HashSet<String> {
        std::collections::HashSet::new()
    }

    fn pins(ids: &[&str]) -> std::collections::HashSet<String> {
        ids.iter().map(|s| (*s).to_string()).collect()
    }

    fn write_transcript(dir: &Path, name: &str, lines: usize) -> PathBuf {
        let path = dir.join(name);
        let body: String = (0..lines)
            .map(|i| {
                format!(
                    "{{\"type\":\"user\",\"n\":{i},\"pad\":\"{}\"}}\n",
                    "x".repeat(200)
                )
            })
            .collect();
        std::fs::write(&path, body).unwrap();
        path
    }

    #[test]
    fn archive_roundtrips_and_preserves_bytes() {
        with_project(|proj| {
            let src = TempDir::new().unwrap();
            let transcript = write_transcript(src.path(), "s1.jsonl", 500);
            let original = std::fs::read(&transcript).unwrap();

            let archived = archive_transcript(proj, "s1", &transcript).unwrap();
            assert_eq!(archived.original_bytes, original.len() as u64);
            assert!(archived.bytes > 0);
            assert!(
                archived.bytes < archived.original_bytes,
                "archive should be smaller than the source"
            );

            let out = src.path().join("restored.jsonl");
            let sha = export_archive(proj, "s1", &out).unwrap();
            assert_eq!(sha, archived.sha256, "export must round-trip byte-for-byte");
            assert_eq!(std::fs::read(&out).unwrap(), original);
        });
    }

    #[test]
    fn re_archiving_overwrites_rather_than_duplicating() {
        with_project(|proj| {
            let src = TempDir::new().unwrap();
            let transcript = write_transcript(src.path(), "s1.jsonl", 10);
            archive_transcript(proj, "s1", &transcript).unwrap();
            archive_transcript(proj, "s1", &transcript).unwrap();
            assert_eq!(list_archives(proj).unwrap().len(), 1);
        });
    }

    #[test]
    fn no_tmp_file_survives_a_successful_archive() {
        with_project(|proj| {
            let src = TempDir::new().unwrap();
            let transcript = write_transcript(src.path(), "s1.jsonl", 10);
            archive_transcript(proj, "s1", &transcript).unwrap();
            let dir = paths::transcript_archive_dir(proj).unwrap();
            // Assert on the whole directory rather than on a temp *name*
            // (`.<session>.<random>.tmp` today, `.tmp<pid>` before): a match
            // on the wrong pattern silently matches nothing and the test can
            // never fail. Anything that is not the finished archive is a
            // leak, whatever it is called.
            let names: Vec<String> = std::fs::read_dir(&dir)
                .unwrap()
                .flatten()
                .map(|e| e.file_name().to_string_lossy().to_string())
                .collect();
            assert_eq!(
                names,
                vec![format!("s1.{ARCHIVE_EXT}")],
                "only the finished archive may remain"
            );
        });
    }

    #[test]
    fn prune_by_size_evicts_oldest_first() {
        with_project(|proj| {
            let src = TempDir::new().unwrap();
            for (i, name) in ["a", "b", "c"].iter().enumerate() {
                let t = write_transcript(src.path(), &format!("{name}.jsonl"), 200);
                archive_transcript(proj, name, &t).unwrap();
                // Space the mtimes so ordering is deterministic.
                let path = archive_path(proj, name).unwrap();
                let when = std::time::SystemTime::now()
                    - std::time::Duration::from_secs(300 - i as u64 * 60);
                let f = std::fs::File::options().write(true).open(&path).unwrap();
                f.set_modified(when).unwrap();
            }
            let total = total_bytes(proj).unwrap();

            // Budget that fits roughly one archive: the two oldest must go.
            let outcome = prune_archives(proj, None, total / 3, false, &no_pins()).unwrap();
            assert!(!outcome.removed.is_empty());
            assert_eq!(outcome.removed[0], "a", "oldest must be evicted first");
            assert!(outcome.bytes_remaining <= total / 3);
            assert!(list_archives(proj)
                .unwrap()
                .iter()
                .any(|x| x.session_id == "c"));
        });
    }

    #[test]
    fn prune_by_age_drops_stale_archives() {
        with_project(|proj| {
            let src = TempDir::new().unwrap();
            let t = write_transcript(src.path(), "old.jsonl", 20);
            archive_transcript(proj, "old", &t).unwrap();
            let path = archive_path(proj, "old").unwrap();
            let f = std::fs::File::options().write(true).open(&path).unwrap();
            f.set_modified(
                std::time::SystemTime::now() - std::time::Duration::from_secs(86_400 * 40),
            )
            .unwrap();

            let t2 = write_transcript(src.path(), "new.jsonl", 20);
            archive_transcript(proj, "new", &t2).unwrap();

            let outcome = prune_archives(proj, Some(30), 0, false, &no_pins()).unwrap();
            assert_eq!(outcome.removed, vec!["old"]);
            let left = list_archives(proj).unwrap();
            assert_eq!(left.len(), 1);
            assert_eq!(left[0].session_id, "new");
        });
    }

    #[test]
    fn dry_run_reports_without_deleting() {
        with_project(|proj| {
            let src = TempDir::new().unwrap();
            let t = write_transcript(src.path(), "s.jsonl", 50);
            archive_transcript(proj, "s", &t).unwrap();

            let outcome = prune_archives(proj, None, 1, true, &no_pins()).unwrap();
            assert_eq!(outcome.removed, vec!["s"]);
            assert!(outcome.bytes_freed > 0);
            assert_eq!(list_archives(proj).unwrap().len(), 1, "dry run deleted");
        });
    }

    /// Age eviction spares a pinned copy. The unpinned run in
    /// `prune_by_age_drops_stale_archives` is the control: same fixture, same
    /// window, and there the file goes.
    #[test]
    fn age_eviction_spares_a_pinned_copy() {
        with_project(|proj| {
            let src = TempDir::new().unwrap();
            let t = write_transcript(src.path(), "old.jsonl", 20);
            archive_transcript(proj, "old", &t).unwrap();
            let path = archive_path(proj, "old").unwrap();
            let f = std::fs::File::options().write(true).open(&path).unwrap();
            f.set_modified(
                std::time::SystemTime::now() - std::time::Duration::from_secs(86_400 * 40),
            )
            .unwrap();

            let outcome = prune_archives(proj, Some(30), 0, false, &pins(&["old"])).unwrap();
            assert!(
                outcome.removed.is_empty(),
                "a cited conversation was evicted by the age window"
            );
            assert_eq!(list_archives(proj).unwrap().len(), 1);
            assert_eq!(outcome.pinned_count, 1);
            assert!(outcome.pinned_bytes > 0);
        });
    }

    /// The size budget is measured over *unpinned* bytes, and the walk steps
    /// over a pinned copy rather than stopping at it — otherwise one ancient
    /// pinned file would shield every younger one behind it and the budget
    /// would never be met.
    #[test]
    fn size_eviction_skips_pins_and_budgets_only_unpinned() {
        with_project(|proj| {
            let src = TempDir::new().unwrap();
            for (i, name) in ["a", "b", "c"].iter().enumerate() {
                let t = write_transcript(src.path(), &format!("{name}.jsonl"), 200);
                archive_transcript(proj, name, &t).unwrap();
                let path = archive_path(proj, name).unwrap();
                let when = std::time::SystemTime::now()
                    - std::time::Duration::from_secs(300 - i as u64 * 60);
                let f = std::fs::File::options().write(true).open(&path).unwrap();
                f.set_modified(when).unwrap();
            }
            let total = total_bytes(proj).unwrap();

            // "a" is the oldest and would go first unpinned; pinned, the walk
            // must move on to "b".
            let outcome = prune_archives(proj, None, total / 3, false, &pins(&["a"])).unwrap();
            assert!(
                !outcome.removed.contains(&"a".to_string()),
                "a cited conversation was evicted to meet the budget"
            );
            assert!(
                outcome.removed.contains(&"b".to_string()),
                "the walk stopped at the pin instead of stepping over it"
            );
            let left: Vec<String> = list_archives(proj)
                .unwrap()
                .into_iter()
                .map(|a| a.session_id)
                .collect();
            assert!(left.contains(&"a".to_string()));
            // The budget is measured over the *unpinned* copies, so evicting
            // `b` alone satisfies it. Counting the pinned `a` toward the cap
            // would take `c` down as well — an unpinned copy deleted to make
            // room for a file the sweep is not allowed to touch.
            assert!(
                left.contains(&"c".to_string()),
                "the budget was measured over total bytes, not unpinned ones"
            );

            // Pinned bytes are reported, not enforced: what remains is over the
            // cap precisely because the pin is exempt from it.
            assert_eq!(outcome.pinned_count, 1);
            assert!(outcome.bytes_remaining > total / 3);
        });
    }

    /// Every copy pinned ⇒ nothing is evicted however small the budget, and the
    /// over-budget state is reported instead of enforced.
    #[test]
    fn an_all_pinned_store_evicts_nothing_and_reports_the_overrun() {
        with_project(|proj| {
            let src = TempDir::new().unwrap();
            for name in ["a", "b"] {
                let t = write_transcript(src.path(), &format!("{name}.jsonl"), 200);
                archive_transcript(proj, name, &t).unwrap();
            }
            let total = total_bytes(proj).unwrap();

            let outcome = prune_archives(proj, None, 1, false, &pins(&["a", "b"])).unwrap();
            assert!(outcome.removed.is_empty());
            assert_eq!(outcome.bytes_freed, 0);
            assert_eq!(outcome.pinned_count, 2);
            assert_eq!(outcome.pinned_bytes, total);
            assert_eq!(outcome.bytes_remaining, total);
            assert_eq!(list_archives(proj).unwrap().len(), 2);
        });
    }

    #[test]
    fn missing_archive_dir_lists_empty() {
        with_project(|proj| {
            assert!(list_archives(proj).unwrap().is_empty());
            assert_eq!(total_bytes(proj).unwrap(), 0);
            assert!(!remove_archive(proj, "nope").unwrap());
        });
    }

    /// The daemon runs every session's SessionEnd hook in one process, so a
    /// pid-derived temp name was shared by two archives of the same session.
    #[test]
    fn two_archives_of_one_session_in_one_process_do_not_collide() {
        with_project(|proj| {
            let src = TempDir::new().unwrap();
            let transcript = write_transcript(src.path(), "s1.jsonl", 20_000);
            let expected = std::fs::read(&transcript).unwrap();

            std::thread::scope(|scope| {
                for _ in 0..16 {
                    scope.spawn(|| {
                        archive_transcript(proj, "s1", &transcript).unwrap();
                    });
                }
            });

            let out = src.path().join("restored.jsonl");
            export_archive(proj, "s1", &out).unwrap();
            assert_eq!(
                std::fs::read(&out).unwrap(),
                expected,
                "concurrent archives interleaved"
            );
            let dir = paths::transcript_archive_dir(proj).unwrap();
            let names: Vec<String> = std::fs::read_dir(&dir)
                .unwrap()
                .flatten()
                .map(|e| e.file_name().to_string_lossy().to_string())
                .collect();
            assert_eq!(names, vec![format!("s1.{ARCHIVE_EXT}")]);
        });
    }

    /// A decoder error midway used to leave the bytes written so far at
    /// `dest`: a transcript that parses as a valid-but-short session.
    #[test]
    fn a_failed_export_leaves_no_file() {
        with_project(|proj| {
            let src = TempDir::new().unwrap();
            // Incompressible enough to span several zstd blocks.
            let transcript = src.path().join("big.jsonl");
            let mut body = String::new();
            for i in 0..40_000u64 {
                body.push_str(&format!(
                    "{{\"n\":{},\"h\":\"{:016x}\"}}\n",
                    i,
                    i.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ));
            }
            std::fs::write(&transcript, &body).unwrap();
            archive_transcript(proj, "s1", &transcript).unwrap();

            // Truncate the stored archive in the middle.
            let stored = archive_path(proj, "s1").unwrap();
            let bytes = std::fs::read(&stored).unwrap();
            assert!(
                bytes.len() > 128 * 1024,
                "fixture too small: {}",
                bytes.len()
            );
            std::fs::write(&stored, &bytes[..bytes.len() / 2]).unwrap();

            let out_dir = TempDir::new().unwrap();
            let out = out_dir.path().join("restored.jsonl");
            assert!(export_archive(proj, "s1", &out).is_err());
            let left: Vec<String> = std::fs::read_dir(out_dir.path())
                .unwrap()
                .flatten()
                .map(|e| e.file_name().to_string_lossy().to_string())
                .collect();
            assert!(
                left.is_empty(),
                "a partial export was left behind: {left:?}"
            );
        });
    }

    /// `let _ = remove_archive(..)` reported a copy as removed when the unlink
    /// failed; the caller then cleared its ledger reference and the file was
    /// orphaned on disk.
    #[test]
    fn a_failed_unlink_is_not_reported_as_removed() {
        with_project(|proj| {
            let src = TempDir::new().unwrap();
            let transcript = write_transcript(src.path(), "ok.jsonl", 10);
            archive_transcript(proj, "ok", &transcript).unwrap();
            // Something `remove_file` cannot unlink whoever runs the test (a
            // read-only directory would not stop root): a directory under an
            // archive's name.
            let stuck = archive_path(proj, "stuck").unwrap();
            std::fs::create_dir_all(stuck.join("child")).unwrap();
            let stuck_bytes = std::fs::metadata(&stuck).unwrap().len();
            std::thread::sleep(std::time::Duration::from_millis(20));

            // Retention 0 days: everything is too old.
            let outcome = prune_archives(proj, Some(0), 0, false, &no_pins()).unwrap();

            assert_eq!(outcome.removed, vec!["ok"]);
            assert_eq!(outcome.failed.len(), 1, "{:?}", outcome.failed);
            assert_eq!(outcome.failed[0].0, "stuck");
            assert_eq!(outcome.bytes_remaining, stuck_bytes);
            assert!(stuck.exists());
            assert!(!archive_path(proj, "ok").unwrap().exists());
        });
    }
}

#[cfg(test)]
mod hardening_tests {
    use super::*;

    #[test]
    fn archive_path_rejects_a_traversing_project_id() {
        // The project id reaches here verbatim from the user-writable
        // registry.json, so it is exactly as untrusted as the session id.
        for hostile in ["../../../../tmp/pwn", "/etc", "a/b", "..", "", "x\u{0}y"] {
            assert!(
                archive_path(hostile, "s1").is_err(),
                "project id {hostile:?} was accepted"
            );
        }
        // Real ids still work: 16-hex, and the underscore-prefixed global id.
        assert!(archive_path("0123456789abcdef", "s1").is_ok());
        assert!(archive_path("__global__store", "s1").is_ok());
    }

    #[test]
    fn export_refuses_a_compression_bomb() {
        use std::io::Write;
        let tmp = tempfile::TempDir::new().unwrap();
        let project = &super::tests::unique_project_id();

        // 64 MiB of zeros compresses to a few KB.
        let dest = archive_path(project, "bomb").unwrap();
        std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
        let mut enc =
            zstd::stream::Encoder::new(std::fs::File::create(&dest).unwrap(), ZSTD_LEVEL).unwrap();
        let zeros = vec![0u8; 1024 * 1024];
        for _ in 0..64 {
            enc.write_all(&zeros).unwrap();
        }
        enc.finish().unwrap();
        let compressed = std::fs::metadata(&dest).unwrap().len();
        assert!(compressed < 1024 * 1024, "fixture should be small");

        // The ledger says it was a 1 KB transcript; the archive says 64 MiB.
        let out = tmp.path().join("restored.jsonl");
        let err = export_archive_bounded(project, "bomb", &out, Some(1024)).unwrap_err();
        assert!(format!("{err}").contains("expands past"), "{err}");
        assert!(
            !out.exists(),
            "a partial restore was left behind for the caller to parse"
        );
    }

    #[cfg(unix)]
    #[test]
    fn the_temp_archive_is_owner_only_while_it_is_being_written() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::TempDir::new().unwrap();
        let project = &super::tests::unique_project_id();
        let src = tmp.path().join("t.jsonl");
        std::fs::write(&src, b"{}\n").unwrap();

        archive_transcript(project, "s1", &src).unwrap();
        let mode = std::fs::metadata(archive_path(project, "s1").unwrap())
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "archive is world-readable");
    }
}
