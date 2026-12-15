//! An in-process fold that is brought up to date by reading only what was
//! added since the last read.
//!
//! Every local write diffs against the fold, and [`OpLog::fold`] reads the
//! snapshot and every kept segment. That is fine once; per write it is not.
//! [`FoldCache`] keeps the fold and, on [`OpLog::refresh`], reads:
//!
//! - the bytes appended to each open segment since its last read,
//! - every closed segment it has not read (a rotation turns an open segment
//!   it already read into a closed one; reading those ops again is harmless,
//!   because the fold is idempotent),
//! - everything again (a full fold) when the snapshot generation changed or
//!   a closed segment it read is gone: a compaction or a re-bootstrap
//!   replaced ops by a snapshot, and only a full read can see that.
//!
//! Reading an op twice never changes the fold; missing one would. Every
//! case above errs towards reading again.

use super::{list_family, list_snapshots, parse_lines, read_zst, OpLog, MAX_SEGMENT_BYTES};
use super::{state::StoreState, Family};
use crate::error::Result;
use crate::state_file;
use std::collections::{BTreeSet, HashMap};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// A fold kept in memory and refreshed incrementally. See the module docs.
#[derive(Debug, Default)]
pub struct FoldCache {
    state: StoreState,
    primed: bool,
    snapshot_gen: Option<u64>,
    closed: BTreeSet<PathBuf>,
    /// Open segment → bytes read (always at a line end).
    open: HashMap<PathBuf, u64>,
}

impl FoldCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// The fold as of the last refresh, plus what was applied since.
    pub fn state(&self) -> &StoreState {
        &self.state
    }

    /// Fold ops this process just appended, so the next diff sees them
    /// before the next refresh reads them back (which is then a no-op).
    pub fn apply_all<'a>(&mut self, ops: impl IntoIterator<Item = &'a engram_types::sync::Op>) {
        self.state.apply_all(ops);
    }

    /// Whether a refresh has filled the fold.
    pub fn is_primed(&self) -> bool {
        self.primed
    }

    /// Forget everything: the next refresh folds from scratch.
    pub fn invalidate(&mut self) {
        *self = Self::default();
    }
}

impl OpLog {
    /// Bring `cache` up to date with the log. See the module docs.
    pub fn refresh(&self, cache: &mut FoldCache) -> Result<()> {
        let _g = self.lock_shared()?;
        let generation = list_snapshots(&self.snapshot_dir())?
            .last()
            .map(|(g, _)| *g);
        let listing = list_family(&self.family_dir(Family::Memory))?;
        let closed_now: BTreeSet<PathBuf> = listing.closed.iter().map(|c| c.path.clone()).collect();
        let full = !cache.primed
            || generation != cache.snapshot_gen
            || !cache.closed.is_subset(&closed_now);
        if full {
            // Sizes first: the lock keeps writers out, so the bytes the
            // fold reads are exactly these.
            let mut open = HashMap::new();
            for path in &listing.open {
                if let Ok(meta) = std::fs::symlink_metadata(path) {
                    open.insert(path.clone(), complete_len(path, meta.len())?);
                }
            }
            cache.state = self.fold_inner()?;
            cache.primed = true;
            cache.snapshot_gen = generation;
            cache.closed = closed_now;
            cache.open = open;
            return Ok(());
        }
        for path in closed_now.difference(&cache.closed) {
            let parsed = parse_lines(&read_zst(path, MAX_SEGMENT_BYTES)?);
            cache.state.apply_all(&parsed.ops);
            cache.state.raw.extend(parsed.foreign);
        }
        cache.closed = closed_now;
        let mut open = HashMap::new();
        for path in &listing.open {
            let from = cache.open.get(path).copied().unwrap_or(0);
            let read = read_tail(path, from)?;
            let (from, bytes) = match read {
                Some(r) => r,
                None => continue,
            };
            let parsed = parse_lines(&bytes);
            cache.state.apply_all(&parsed.ops);
            cache.state.raw.extend(parsed.foreign);
            open.insert(path.clone(), from + bytes.len() as u64);
        }
        cache.open = open;
        Ok(())
    }
}

/// The length of the file's prefix that ends at a line end, at most `len`.
fn complete_len(path: &Path, len: u64) -> Result<u64> {
    Ok(match read_tail(path, 0)? {
        Some((_, bytes)) => (bytes.len() as u64).min(len),
        None => 0,
    })
}

/// The complete lines of `path` from byte `from` on, and the offset they
/// start at. A file shorter than `from` was replaced: read from the start.
/// `None` when the file is gone.
fn read_tail(path: &Path, from: u64) -> Result<Option<(u64, Vec<u8>)>> {
    let Some(mut file) = state_file::open_state_file_for_read(path)? else {
        return Ok(None);
    };
    let len = file.metadata()?.len();
    let from = if len < from { 0 } else { from };
    file.seek(SeekFrom::Start(from))?;
    let mut bytes = Vec::with_capacity((len - from) as usize);
    file.read_to_end(&mut bytes)?;
    // A torn last line stays unread until a later append completes it (or
    // forever, as `ReadOutcome::malformed` says).
    let end = bytes.iter().rposition(|b| *b == b'\n').map_or(0, |i| i + 1);
    bytes.truncate(end);
    Ok(Some((from, bytes)))
}
