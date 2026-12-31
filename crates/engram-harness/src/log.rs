//! Reading JSONL logs that another program writes, with bounded memory.

use serde_json::Value;
use std::io::{BufRead, Read};
use std::path::Path;

/// Largest single JSONL record a parser holds in memory.
///
/// Measured over the real Claude Code transcripts on a development machine
/// (3,036 records): p50 1.5 KB, p99 33 KB, largest 95 KB — but that corpus
/// contained no **pasted images**, which are embedded as base64 inside the
/// record and inflate 4/3 over the original file. A pasted screenshot is
/// therefore the one ordinary record class that can run to megabytes, and
/// dropping it would silently lose the human turn attached to it (and shift
/// `first_prompt` to a different turn). 4 MiB clears a realistic screenshot
/// while still bounding what one hostile line can cost.
///
/// Public because a dropped record is a loss the digest has to declare, and
/// declaring it means naming the ceiling it hit.
pub const MAX_RECORD_BYTES: usize = 4 * 1_048_576;

/// How much of a log [`Harness::recognizes`](crate::Harness::recognizes) sees.
pub const HEAD_BYTES: u64 = 8 * 1024;

/// Open the regular file at `path` (links are followed) and give its length.
/// Anything else, such as a FIFO whose open would wait for ever, is an error.
pub fn open(path: &Path) -> std::io::Result<(std::fs::File, u64)> {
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
    Ok((file, meta.len()))
}

/// The first [`HEAD_BYTES`] of a log.
pub fn head(path: &Path) -> std::io::Result<Vec<u8>> {
    let mut out = Vec::new();
    open(path)?.0.take(HEAD_BYTES).read_to_end(&mut out)?;
    Ok(out)
}

/// The first key of the JSON object a log starts with: harnesses write their
/// records with a fixed key order, so it tells most formats apart.
pub fn first_key(head: &[u8]) -> Option<&str> {
    let object = head.trim_ascii_start().strip_prefix(b"{")?;
    let key = object.trim_ascii_start().strip_prefix(b"\"")?;
    std::str::from_utf8(&key[..memchr::memchr(b'"', key)?]).ok()
}

/// Pass every well-formed record of `file` to `record`, in order, and return
/// how many were dropped whole for exceeding [`MAX_RECORD_BYTES`].
///
/// A line that is not UTF-8 or not JSON is skipped: logs are written by
/// another program and may end mid-write while a session is live. `path` is
/// only for the warning.
pub fn for_each_record(path: &Path, file: std::fs::File, mut record: impl FnMut(Value)) -> usize {
    let mut reader = std::io::BufReader::new(file);
    let mut skipped = 0;
    // Read record-by-record with a per-record ceiling rather than
    // `reader.lines()`, which would grow one `String` to whatever a single
    // line happens to be. One pasted attachment could otherwise OOM every
    // caller, including the listings, which summarize every log in scope.
    let mut buf: Vec<u8> = Vec::new();
    loop {
        buf.clear();
        // `take` is rebuilt each iteration, so the limit is per record. The
        // `+ 1` is what distinguishes "hit the cap" from "hit EOF mid-record"
        // (a log being appended to as we read it).
        let read = reader
            .by_ref()
            .take(MAX_RECORD_BYTES as u64 + 1)
            .read_until(b'\n', &mut buf);
        // A read error must BREAK: it makes no progress, so `continue` here
        // would spin forever.
        let Ok(n) = read else { break };
        if n == 0 {
            break;
        }
        if buf.last() != Some(&b'\n') && n > MAX_RECORD_BYTES {
            // Over-long record: discard the rest of it without allocating,
            // so the next `read_until` starts on a record boundary rather
            // than mid-JSON.
            //
            // Counted, not merely logged: the counts of such a session are
            // lower bounds, and the digest must say so. The one ordinary
            // record class that reaches this size is a pasted screenshot,
            // i.e. a human turn going missing.
            skipped += 1;
            tracing::warn!(
                "transcript {}: skipping a record larger than {MAX_RECORD_BYTES} bytes; \
                 its turn is missing from the digest",
                path.display()
            );
            match reader.skip_until(b'\n') {
                // No newline left: the over-long record ran to EOF.
                Ok(0) | Err(_) => break,
                Ok(_) => continue,
            }
        }
        let Ok(line) = std::str::from_utf8(&buf) else {
            continue;
        };
        let line = line.trim_end_matches('\n').trim_end_matches('\r');
        if line.trim().is_empty() {
            continue;
        }
        if let Ok(value) = serde_json::from_str::<Value>(line) {
            record(value);
        }
    }
    skipped
}

/// The first `Some` that `text` returns for the records in the last
/// `tail_bytes` of the log, newest first.
///
/// `needle` is a cheap filter: a line is parsed only when it contains those
/// bytes, or a `\` (JSON can spell anything with `\uXXXX`). A record cut by
/// the tail boundary is skipped.
pub fn newest_in_tail(
    path: &Path,
    tail_bytes: u64,
    needle: &[u8],
    text: impl Fn(&Value) -> Option<String>,
) -> Option<String> {
    use std::io::{Seek, SeekFrom};
    let (mut file, len) = open(path).ok()?;
    let start = len.saturating_sub(tail_bytes);
    file.seek(SeekFrom::Start(start)).ok()?;
    let mut buf = Vec::with_capacity((len - start) as usize);
    // At most the tail, also when the file grows under the read.
    file.take(len - start).read_to_end(&mut buf).ok()?;

    // When `start > 0`, the first line starts mid-record and must be skipped.
    let slice = if start > 0 {
        let first_nl = memchr::memchr(b'\n', &buf)?;
        &buf[first_nl + 1..]
    } else {
        &buf[..]
    };

    let finder = memchr::memmem::Finder::new(needle);
    let mut end = slice.len();
    while end > 0 {
        let line_start = match memchr::memrchr(b'\n', &slice[..end]) {
            Some(pos) => {
                if pos + 1 == end {
                    // Trailing newline at end of slice; step before it.
                    end = pos;
                    continue;
                }
                pos + 1
            }
            None => 0,
        };
        let mut line = &slice[line_start..end];
        if line.ends_with(b"\r") {
            line = &line[..line.len() - 1];
        }
        end = line_start.saturating_sub(1);
        if line.is_empty() {
            continue;
        }
        if finder.find(line).is_none() && memchr::memchr(b'\\', line).is_none() {
            continue;
        }
        if let Some(found) = serde_json::from_slice::<Value>(line)
            .ok()
            .as_ref()
            .and_then(&text)
        {
            return Some(found);
        }
    }
    None
}
