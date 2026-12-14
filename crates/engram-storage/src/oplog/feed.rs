//! The server's per-store feed: every op the server holds for a store, in
//! the order it got them, numbered (server plan §6.9).
//!
//! A device pulls "every op after sequence N". The op log cannot answer that
//! cheaply: its segments are named by HLC range, received ops keep their own
//! HLCs, and compaction folds ops into a snapshot. So the server keeps this
//! second, append-only file family next to the log, with a sequence number
//! per op. It holds each op once (deduplicated by op id), so a retried push
//! is acknowledged without a second sequence.
//!
//! # Files
//!
//! ```text
//! <oplog>/feed/                      0700
//!   lock                             flock held for the feed's lifetime (one server)
//!   floor                            every sequence at or below it is gone
//!   <first>.jsonl                    the open segment: {"seq","at","op"} lines
//!   <first>_<last>_<newest_at>.jsonl.zst   closed segments
//! ```
//!
//! `<first>` and `<last>` are sequences and `<newest_at>` a wall-clock
//! millisecond, each as 20 decimal digits, so names sort by sequence.
//!
//! # Rules
//!
//! - **Ops enter the feed only after the log holds them.** The server
//!   applies a push (appending to the log) and then appends to the feed; its
//!   own writes reach the feed from the log ([`Feed::append`] of
//!   `OpLog::unacked_local`). A crash between the two leaves an op in the
//!   log and not in the feed: the device was not acknowledged and pushes it
//!   again; a server op is still unacknowledged in the server's log and is
//!   taken again.
//! - **Retention.** [`Feed::compact_at`] deletes the oldest closed segments
//!   whose newest op arrived more than `keep_ops_days` ago, and raises
//!   `floor` first. A pull after a sequence below `floor` is answered
//!   [`Pulled::SnapshotRequired`]: the device re-bootstraps from the
//!   snapshot, which never depends on the feed (it is the log's fold).
//! - **Cost.** The feed holds every op of the last `keep_ops_days` a second
//!   time, zstd-compressed once a segment closes. The id set used to
//!   dedupe pushes is in memory and is rebuilt from the kept segments when
//!   the feed opens.
//!
//! All calls are blocking file IO.

use super::{read_zst, remove_file, MAX_SEGMENT_BYTES, ZSTD_LEVEL};
use crate::error::{Result, StorageError};
use crate::paths;
use crate::state_file;
use engram_types::sync::{Op, OpId};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};

const MS_PER_DAY: u64 = 86_400_000;

/// One line of a feed segment.
#[derive(Serialize, Deserialize)]
struct Line {
    seq: u64,
    /// When the server took the op (wall-clock ms): retention measures from
    /// it, not from the op's HLC, so a device that was offline for weeks
    /// still finds its pushed ops in the feed.
    at: u64,
    op: Op,
}

#[derive(Debug, Clone)]
struct Closed {
    path: PathBuf,
    first: u64,
    last: u64,
    newest_at: u64,
}

/// The answer to [`Feed::after`].
#[derive(Debug)]
pub enum Pulled {
    /// The ops after the requested sequence, at most `limit`, in order.
    Ops {
        ops: Vec<(u64, Op)>,
        /// Whether more ops follow the last one returned.
        more: bool,
    },
    /// The requested sequence is below the floor: some op after it is gone.
    SnapshotRequired { floor: u64 },
}

/// What one compaction of the feed did.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct FeedCompactReport {
    pub deleted_segments: usize,
    pub floor: u64,
}

/// One store's feed. Not shared between threads by itself: the server
/// wraps it in a mutex.
#[derive(Debug)]
pub struct Feed {
    dir: PathBuf,
    segment_bytes: u64,
    keep_ops_days: u32,
    /// Held for the feed's lifetime: one server process per data dir.
    _lock: std::fs::File,
    floor: u64,
    head: u64,
    /// Every kept op id, with its sequence.
    ids: HashMap<OpId, u64>,
    closed: Vec<Closed>,
    /// The open segment, its first sequence, its length and the newest
    /// arrival time in it.
    open: Option<(PathBuf, u64, u64, u64)>,
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn parse_closed(name: &str) -> Option<(u64, u64, u64)> {
    let stem = name.strip_suffix(".jsonl.zst")?;
    let mut parts = stem.split('_');
    let first = parts.next()?.parse().ok()?;
    let last = parts.next()?.parse().ok()?;
    let at = parts.next()?.parse().ok()?;
    (parts.next().is_none() && first <= last).then_some((first, last, at))
}

/// Parse feed lines. A line that does not parse (a torn write) is skipped
/// and counted.
fn parse(bytes: &[u8]) -> (Vec<Line>, usize) {
    let mut out = Vec::new();
    let mut bad = 0;
    for line in bytes.split(|b| *b == b'\n') {
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        match serde_json::from_slice::<Line>(line) {
            Ok(l) => out.push(l),
            Err(_) => bad += 1,
        }
    }
    (out, bad)
}

impl Feed {
    /// Open (creating, 0700) the feed in `<oplog dir>/feed`. Fails when
    /// another process holds it.
    pub fn open(oplog_dir: &Path, segment_bytes: u64, keep_ops_days: u32) -> Result<Self> {
        let dir = oplog_dir.join("feed");
        paths::ensure_private_dir(&dir)?;
        let lock = state_file::open_lock_file(&dir.join("lock"))?;
        match lock.try_lock() {
            Ok(()) => {}
            Err(std::fs::TryLockError::WouldBlock) => {
                return Err(StorageError::Validation(format!(
                    "{} is held by another process; one server per data directory",
                    dir.display()
                )))
            }
            Err(std::fs::TryLockError::Error(e)) => return Err(e.into()),
        }
        let floor = state_file::read_state_file(&dir.join("floor"))?
            .and_then(|t| t.trim().parse().ok())
            .unwrap_or(0);
        let mut feed = Feed {
            dir,
            segment_bytes,
            keep_ops_days,
            _lock: lock,
            floor,
            head: floor,
            ids: HashMap::new(),
            closed: Vec::new(),
            open: None,
        };
        feed.load()?;
        Ok(feed)
    }

    fn load(&mut self) -> Result<()> {
        let mut opens = Vec::new();
        for entry in std::fs::read_dir(&self.dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            if name.starts_with('.') || name == "lock" || name == "floor" {
                continue;
            }
            if let Some((first, last, newest_at)) = parse_closed(name) {
                self.closed.push(Closed {
                    path: entry.path(),
                    first,
                    last,
                    newest_at,
                });
            } else if let Some(first) = name
                .strip_suffix(".jsonl")
                .and_then(|s| s.parse::<u64>().ok())
            {
                opens.push((first, entry.path()));
            } else {
                tracing::warn!(
                    "{}: unexpected file in the feed, ignored",
                    entry.path().display()
                );
            }
        }
        self.closed.sort_by_key(|c| c.first);
        opens.sort();
        // Several plain files only after a crash in a rotation: all but the
        // newest are closed now.
        while opens.len() > 1 {
            let (_, path) = opens.remove(0);
            self.close_plain(&path)?;
        }
        self.closed.sort_by_key(|c| c.first);
        for c in self.closed.clone() {
            if c.last <= self.floor {
                continue;
            }
            let bytes = read_zst(&c.path, MAX_SEGMENT_BYTES)?;
            for l in parse(&bytes).0 {
                self.note(&l);
            }
        }
        if let Some((first, path)) = opens.pop() {
            let bytes = state_file::read_state_bytes(&path)?.unwrap_or_default();
            let (lines, bad) = parse(&bytes);
            if bad > 0 {
                tracing::warn!(
                    "{}: {bad} feed line(s) did not parse (a torn write?)",
                    path.display()
                );
            }
            let newest = lines.iter().map(|l| l.at).max().unwrap_or(0);
            for l in &lines {
                self.note(l);
            }
            self.open = Some((path, first, bytes.len() as u64, newest));
        }
        Ok(())
    }

    fn note(&mut self, l: &Line) {
        if l.seq > self.floor {
            self.ids.insert(l.op.id, l.seq);
        }
        self.head = self.head.max(l.seq);
    }

    /// The newest sequence.
    pub fn head(&self) -> u64 {
        self.head
    }

    /// Every sequence at or below this is gone.
    pub fn floor(&self) -> u64 {
        self.floor
    }

    /// Whether the feed holds an op with this id.
    pub fn contains(&self, id: &OpId) -> bool {
        self.ids.contains_key(id)
    }

    /// Append the ops the feed does not hold yet (by id, also within the
    /// batch), numbering them after the head. Returns how many were new.
    pub fn append(&mut self, ops: &[Op]) -> Result<usize> {
        self.append_at(now_ms(), ops)
    }

    /// [`Self::append`] with the arrival time given.
    pub fn append_at(&mut self, at: u64, ops: &[Op]) -> Result<usize> {
        let mut buf = Vec::new();
        let mut added = Vec::new();
        let mut seq = self.head;
        for op in ops {
            if self.ids.contains_key(&op.id) || added.iter().any(|(id, _)| *id == op.id) {
                continue;
            }
            seq += 1;
            serde_json::to_writer(
                &mut buf,
                &Line {
                    seq,
                    at,
                    op: op.clone(),
                },
            )?;
            buf.push(b'\n');
            added.push((op.id, seq));
        }
        if added.is_empty() {
            return Ok(0);
        }
        let first_new = self.head + 1;
        let (path, first, _, newest) = match self.open.take() {
            Some(o) => o,
            None => (
                self.dir.join(format!("{first_new:020}.jsonl")),
                first_new,
                0,
                0,
            ),
        };
        let len = match state_file::append_state_bytes_durable(&path, &buf) {
            Ok(len) => len,
            Err(e) => {
                // Keep the segment we had; nothing new is counted.
                if path.exists() {
                    self.open = Some((path.clone(), first, 0, newest));
                    self.refresh_open_len();
                }
                return Err(e);
            }
        };
        let n = added.len();
        for (id, s) in added {
            self.ids.insert(id, s);
        }
        self.head = seq;
        self.open = Some((path.clone(), first, len, newest.max(at)));
        if len >= self.segment_bytes {
            if let Err(e) = self.close_open() {
                tracing::warn!("{}: rotation failed, retried later: {e}", path.display());
            }
        }
        Ok(n)
    }

    fn refresh_open_len(&mut self) {
        if let Some((path, _, len, _)) = self.open.as_mut() {
            *len = std::fs::metadata(&*path).map(|m| m.len()).unwrap_or(0);
        }
    }

    /// Close the open segment: compress it into place, then remove it.
    fn close_open(&mut self) -> Result<()> {
        let Some(open) = self.open.take() else {
            return Ok(());
        };
        if let Err(e) = self.close_plain(&open.0) {
            self.open = Some(open);
            return Err(e);
        }
        Ok(())
    }

    /// Compress a plain segment to a closed one and remove it.
    fn close_plain(&mut self, path: &Path) -> Result<()> {
        let bytes = state_file::read_state_bytes(path)?.unwrap_or_default();
        let (lines, _) = parse(&bytes);
        if lines.is_empty() {
            remove_file(path)?;
            return Ok(());
        }
        let first = lines.iter().map(|l| l.seq).min().unwrap_or(0);
        let last = lines.iter().map(|l| l.seq).max().unwrap_or(0);
        let newest_at = lines.iter().map(|l| l.at).max().unwrap_or(0);
        let mut encoder = zstd::stream::Encoder::new(Vec::new(), ZSTD_LEVEL)?;
        encoder.write_all(&bytes)?;
        let packed = encoder.finish()?;
        let closed = self
            .dir
            .join(format!("{first:020}_{last:020}_{newest_at:020}.jsonl.zst"));
        state_file::replace_state_file_if(&closed, &packed, || true)?;
        remove_file(path)?;
        state_file::sync_dir(&self.dir);
        self.closed.push(Closed {
            path: closed,
            first,
            last,
            newest_at,
        });
        self.closed.sort_by_key(|c| c.first);
        Ok(())
    }

    /// The ops after `after`, at most `limit`.
    pub fn after(&self, after: u64, limit: usize) -> Result<Pulled> {
        if after < self.floor {
            return Ok(Pulled::SnapshotRequired { floor: self.floor });
        }
        let limit = limit.max(1);
        let mut out: Vec<(u64, Op)> = Vec::new();
        let mut more = false;
        let take = |bytes: &[u8], out: &mut Vec<(u64, Op)>| -> bool {
            for l in parse(bytes).0 {
                if l.seq <= after {
                    continue;
                }
                if out.len() == limit {
                    return true;
                }
                out.push((l.seq, l.op));
            }
            false
        };
        for c in self.closed.iter().filter(|c| c.last > after) {
            let bytes = read_zst(&c.path, MAX_SEGMENT_BYTES)?;
            if take(&bytes, &mut out) {
                more = true;
                break;
            }
        }
        if !more {
            if let Some((path, _, _, _)) = &self.open {
                if let Some(bytes) = state_file::read_state_bytes(path)? {
                    more = take(&bytes, &mut out);
                }
            }
        }
        out.sort_by_key(|(s, _)| *s);
        Ok(Pulled::Ops { ops: out, more })
    }

    /// Retention by the wall clock. See [`Self::compact_at`].
    pub fn compact(&mut self) -> Result<FeedCompactReport> {
        self.compact_at(now_ms())
    }

    /// Delete the oldest segments whose newest op arrived before
    /// `now_ms - keep_ops_days`, oldest first and only while each one is
    /// that old (so the kept sequences stay contiguous). An open segment
    /// that old is closed first. `floor` is raised before anything is
    /// deleted.
    pub fn compact_at(&mut self, now_ms: u64) -> Result<FeedCompactReport> {
        let cutoff = now_ms.saturating_sub(u64::from(self.keep_ops_days) * MS_PER_DAY);
        if let Some((_, _, len, newest)) = &self.open {
            if *len > 0 && *newest < cutoff {
                self.close_open()?;
            }
        }
        let mut report = FeedCompactReport {
            floor: self.floor,
            ..Default::default()
        };
        let old: Vec<Closed> = self
            .closed
            .iter()
            .take_while(|c| c.newest_at < cutoff)
            .cloned()
            .collect();
        let Some(new_floor) = old.iter().map(|c| c.last).max() else {
            return Ok(report);
        };
        let new_floor = new_floor.max(self.floor);
        state_file::write_state_file(&self.dir.join("floor"), &format!("{new_floor}\n"))?;
        self.floor = new_floor;
        for c in &old {
            remove_file(&c.path)?;
            report.deleted_segments += 1;
        }
        state_file::sync_dir(&self.dir);
        self.closed.drain(..old.len());
        self.ids.retain(|_, s| *s > new_floor);
        report.floor = new_floor;
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engram_types::sync::{DeviceId, Hlc, OpBody, StoreKey};
    use serde_json::json;
    use tempfile::TempDir;

    fn op(n: u64) -> Op {
        Op::new(
            Hlc::new(1_700_000_000_000 + n, 0, DeviceId([1; 8])),
            StoreKey::global(),
            OpBody::Set {
                mem: format!("m{n}"),
                field: "summary".into(),
                val: json!(n),
            },
        )
    }

    fn seqs(p: Pulled) -> (Vec<u64>, bool) {
        match p {
            Pulled::Ops { ops, more } => (ops.into_iter().map(|(s, _)| s).collect(), more),
            Pulled::SnapshotRequired { .. } => panic!("unexpected 410"),
        }
    }

    #[test]
    fn appends_number_ops_once_and_survive_a_reopen() {
        let tmp = TempDir::new().unwrap();
        let ops: Vec<Op> = (1..=5).map(op).collect();
        {
            let mut feed = Feed::open(tmp.path(), 300, 30).unwrap();
            assert_eq!(feed.append(&ops[..3]).unwrap(), 3);
            // A retried push: the same ops, plus one new, plus a duplicate
            // inside the batch.
            let retry = vec![ops[1].clone(), ops[3].clone(), ops[3].clone()];
            assert_eq!(feed.append(&retry).unwrap(), 1);
            assert_eq!(feed.head(), 4);
        }
        let mut feed = Feed::open(tmp.path(), 300, 30).unwrap();
        assert_eq!(feed.head(), 4);
        assert!(feed.contains(&ops[0].id));
        assert_eq!(feed.append(&ops).unwrap(), 1);
        assert_eq!(seqs(feed.after(0, 100).unwrap()).0, vec![1, 2, 3, 4, 5]);
        assert_eq!(seqs(feed.after(3, 100).unwrap()).0, vec![4, 5]);
        assert_eq!(seqs(feed.after(5, 100).unwrap()).0, Vec::<u64>::new());
        // Small segments rotated into closed files along the way.
        assert!(!feed.closed.is_empty());
    }

    #[test]
    fn a_limit_pages_and_says_more() {
        let tmp = TempDir::new().unwrap();
        let mut feed = Feed::open(tmp.path(), 200, 30).unwrap();
        let ops: Vec<Op> = (1..=10).map(op).collect();
        feed.append(&ops).unwrap();
        assert_eq!(seqs(feed.after(0, 4).unwrap()), (vec![1, 2, 3, 4], true));
        assert_eq!(seqs(feed.after(4, 4).unwrap()), (vec![5, 6, 7, 8], true));
        assert_eq!(seqs(feed.after(8, 4).unwrap()), (vec![9, 10], false));
    }

    #[test]
    fn retention_raises_the_floor_and_answers_410_below_it() {
        let tmp = TempDir::new().unwrap();
        let day = MS_PER_DAY;
        let t0 = 1_700_000_000_000;
        let mut feed = Feed::open(tmp.path(), 1, 30).unwrap();
        // Each append closes its own segment (segment_bytes 1).
        feed.append_at(t0, &[op(1), op(2)]).unwrap();
        feed.append_at(t0 + 10 * day, &[op(3)]).unwrap();
        feed.append_at(t0 + 40 * day, &[op(4)]).unwrap();
        let report = feed.compact_at(t0 + 45 * day).unwrap();
        assert_eq!(report.deleted_segments, 2);
        assert_eq!(feed.floor(), 3);
        assert!(matches!(
            feed.after(2, 10).unwrap(),
            Pulled::SnapshotRequired { floor: 3 }
        ));
        assert_eq!(seqs(feed.after(3, 10).unwrap()).0, vec![4]);
        // The dedupe set forgot the dropped ops.
        assert_eq!(feed.ids.len(), 1);
        drop(feed);
        let feed = Feed::open(tmp.path(), 1, 30).unwrap();
        assert_eq!((feed.floor(), feed.head()), (3, 4));
    }

    #[test]
    fn everything_aged_out_keeps_the_head() {
        let tmp = TempDir::new().unwrap();
        let t0 = 1_700_000_000_000;
        {
            let mut feed = Feed::open(tmp.path(), 1 << 20, 30).unwrap();
            feed.append_at(t0, &[op(1), op(2)]).unwrap();
            feed.compact_at(t0 + 31 * MS_PER_DAY).unwrap();
            assert_eq!((feed.floor(), feed.head()), (2, 2));
        }
        let mut feed = Feed::open(tmp.path(), 1 << 20, 30).unwrap();
        assert_eq!((feed.floor(), feed.head()), (2, 2));
        assert_eq!(seqs(feed.after(2, 10).unwrap()).0, Vec::<u64>::new());
        feed.append(&[op(3)]).unwrap();
        assert_eq!(seqs(feed.after(2, 10).unwrap()).0, vec![3]);
    }

    #[test]
    fn a_second_process_cannot_open_the_feed() {
        let tmp = TempDir::new().unwrap();
        let _a = Feed::open(tmp.path(), 1 << 20, 30).unwrap();
        assert!(Feed::open(tmp.path(), 1 << 20, 30).is_err());
    }
}
