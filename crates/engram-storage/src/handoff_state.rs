//! Per-session handoff record for the hooks (handoff plan, "Automatic
//! steering"): when the session started, how many files it edited, whether
//! it saved or loaded a handoff, whether it was shown the digest, and whether
//! it was already nudged to save.
//!
//! One append-only file per session at `.engramdb/state/handoff/<session>`,
//! one line per event, folded in order: `T <unix ms>` (started; the first one
//! counts), `E` (one file edit), `S` (saved a handoff), `L` (loaded one), `D`
//! (the digest was injected), `N` (nudged to save). Appends need no lock: two
//! hooks appending at once both land, and every line is a fact on its own.
//! The record is advisory: a read failure folds as empty, so a hook at worst
//! nudges once too often or shows the digest twice.
//!
//! This is not the "already shown" record ([`crate::hook_seen`]), which
//! SessionStart, PreCompact and SessionEnd reset: this one lives for the
//! whole session. Only SessionEnd (after use) and [`prune_stale`] remove it.
//!
//! Two project-level files sit beside the per-session ones:
//! - `carry`: the handoffs a session that ended with `/clear` saved or
//!   loaded, for the next session's start (one line, `<unix ms> <id> …`,
//!   overwritten; taken once, and ignored after [`CARRY_TTL`]). Two sessions
//!   in one directory that both `/clear` at once keep the later one's
//!   (declared).
//! - `ended`: one `<session> <unix ms>` line per session that really ended
//!   (not `/clear`, not resume) without saving a handoff; the automatic
//!   draft (plan D10) reads it, and appends `<session> <unix ms> done` once
//!   the session needs no draft (built, or given up on). Appends take no
//!   lock; the file is rewritten only by [`compact_ended`], under the draft
//!   lock, once settled lines are most of it. A `done` line is final: a
//!   session resumed after its draft and ended again gets no second draft,
//!   unless the resume comes after compaction dropped a `done` line older
//!   than [`ENDED_KEEP`] (declared).
//! - `imported`: one SHA-256 per line, of each file `handoff import`
//!   brought in, so a file is never imported twice, also after gc deleted
//!   its handoff. Never pruned.
//! - `draft.lock`: held (non-blocking) by the one process building drafts.
//!   Never pruned: deleting a lock file another process holds would let a
//!   third process lock a new inode at the same path and draft the same
//!   session twice.
//!
//! Declared gaps:
//! - A session that ends with `/clear` writes the carry-over and drops its
//!   record; a hook of that session still in flight after the SessionEnd
//!   (a late PostToolUse) starts a new record for the same id, which
//!   [`prune_stale`] later removes. It costs nothing but a stale file.
//! - A session that ends with reason `resume` keeps its record, because the
//!   same id continues; if it is never resumed, [`prune_stale`] removes it
//!   and no `ended` line is written for it.

use crate::error::Result;
use crate::state_file::{append_state_file, read_state_file, write_state_file};
use crate::transcripts::is_valid_session_id;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Records not written to for this long are pruned: their session is over.
const PRUNE_AFTER: Duration = Duration::from_secs(2 * 24 * 60 * 60);

/// The `ended` file is deleted once nothing was appended to it for this
/// long: the automatic draft reads it well before that.
pub const ENDED_KEEP: Duration = Duration::from_secs(14 * 24 * 60 * 60);

/// A carry-over older than this is ignored: `/clear` starts the next session
/// at once, so an old one belongs to something else.
pub const CARRY_TTL: Duration = Duration::from_secs(10 * 60);

/// At most this many ids are carried over.
const MAX_CARRY: usize = 8;

/// File names in the folder that are not sessions.
const CARRY_FILE: &str = "carry";
const ENDED_FILE: &str = "ended";
const DRAFT_LOCK_FILE: &str = "draft.lock";
const IMPORTED_FILE: &str = "imported";

/// What one session did, folded from its record.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionRecord {
    /// When the session started (unix ms), from its first `T` line.
    pub started_ms: Option<u64>,
    /// File edits the main agent made.
    pub edits: u32,
    /// The session saved a handoff.
    pub saved: bool,
    /// The session loaded a handoff.
    pub loaded: bool,
    /// The digest was injected into this session.
    pub digest_shown: bool,
    /// The session was already nudged to save.
    pub nudged: bool,
}

fn state_dir(project_dir: &Path) -> PathBuf {
    project_dir.join(".engramdb").join("state").join("handoff")
}

/// `None` for a session id that is not safe to use as a file name, or one
/// that names a project-level file.
fn record_path(project_dir: &Path, session_id: &str) -> Option<PathBuf> {
    (is_valid_session_id(session_id)
        && session_id != CARRY_FILE
        && session_id != ENDED_FILE
        && session_id != DRAFT_LOCK_FILE
        && session_id != IMPORTED_FILE)
        .then(|| state_dir(project_dir).join(session_id))
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn append(project_dir: &Path, session_id: &str, line: &str) -> Result<()> {
    let Some(path) = record_path(project_dir, session_id) else {
        return Ok(());
    };
    append_state_file(&path, line)
}

/// Record the session's start, unless one is already recorded (a resumed or
/// compacted session keeps its first start).
pub fn record_start(project_dir: &Path, session_id: &str) -> Result<()> {
    if read(project_dir, session_id).started_ms.is_some() {
        return Ok(());
    }
    append(project_dir, session_id, &format!("T {}\n", now_ms()))
}

/// Record one file edit.
pub fn record_edit(project_dir: &Path, session_id: &str) -> Result<()> {
    append(project_dir, session_id, "E\n")
}

/// Record that the session saved a handoff.
pub fn record_saved(project_dir: &Path, session_id: &str) -> Result<()> {
    append(project_dir, session_id, "S\n")
}

/// Record that the session loaded a handoff.
pub fn record_loaded(project_dir: &Path, session_id: &str) -> Result<()> {
    append(project_dir, session_id, "L\n")
}

/// Record that the digest was injected.
pub fn record_digest_shown(project_dir: &Path, session_id: &str) -> Result<()> {
    append(project_dir, session_id, "D\n")
}

/// Record that the session was nudged to save.
pub fn record_nudged(project_dir: &Path, session_id: &str) -> Result<()> {
    append(project_dir, session_id, "N\n")
}

/// The session's record. Empty when the id is unsafe, nothing was recorded,
/// or the record cannot be read (warned).
pub fn read(project_dir: &Path, session_id: &str) -> SessionRecord {
    let Some(path) = record_path(project_dir, session_id) else {
        return SessionRecord::default();
    };
    let text = match read_state_file(&path) {
        Ok(Some(text)) => text,
        Ok(None) => return SessionRecord::default(),
        Err(e) => {
            tracing::warn!(
                "handoff record {} unreadable, treating as empty: {e}",
                path.display()
            );
            return SessionRecord::default();
        }
    };
    fold(&text)
}

fn fold(text: &str) -> SessionRecord {
    let mut r = SessionRecord::default();
    for line in text.lines() {
        let (tag, rest) = line.split_once(' ').unwrap_or((line, ""));
        match tag {
            "T" if r.started_ms.is_none() => r.started_ms = rest.trim().parse().ok(),
            "E" => r.edits = r.edits.saturating_add(1),
            "S" => r.saved = true,
            "L" => r.loaded = true,
            "D" => r.digest_shown = true,
            "N" => r.nudged = true,
            _ => {}
        }
    }
    r
}

/// Delete this session's record (the session ended).
pub fn clear(project_dir: &Path, session_id: &str) -> Result<()> {
    let Some(path) = record_path(project_dir, session_id) else {
        return Ok(());
    };
    match std::fs::remove_file(&path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
        _ => Ok(()),
    }
}

fn usable_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && id.chars().all(|c| c.is_ascii_hexdigit() || c == '-')
}

/// Leave these handoff ids for the session that starts after a `/clear`.
/// Nothing is written when no id is usable.
pub fn write_carry(project_dir: &Path, ids: &[String]) -> Result<()> {
    let ids: Vec<&str> = ids
        .iter()
        .map(String::as_str)
        .filter(|id| usable_id(id))
        .take(MAX_CARRY)
        .collect();
    if ids.is_empty() {
        return Ok(());
    }
    let line = format!("{} {}\n", now_ms(), ids.join(" "));
    write_state_file(&state_dir(project_dir).join(CARRY_FILE), &line)
}

/// Take the carry-over a `/clear` left: its ids, when it is younger than
/// [`CARRY_TTL`]. The file is removed either way, so it is used once.
pub fn take_carry(project_dir: &Path) -> Vec<String> {
    let path = state_dir(project_dir).join(CARRY_FILE);
    let text = match read_state_file(&path) {
        Ok(Some(text)) => text,
        _ => return Vec::new(),
    };
    let _ = std::fs::remove_file(&path);
    let mut words = text.split_whitespace();
    let Some(at) = words.next().and_then(|w| w.parse::<u64>().ok()) else {
        return Vec::new();
    };
    if now_ms().saturating_sub(at) > CARRY_TTL.as_millis() as u64 {
        return Vec::new();
    }
    words
        .filter(|id| usable_id(id))
        .take(MAX_CARRY)
        .map(str::to_string)
        .collect()
}

/// Record that this session really ended without saving a handoff.
pub fn record_ended_without_handoff(project_dir: &Path, session_id: &str) -> Result<()> {
    if !is_valid_session_id(session_id) {
        return Ok(());
    }
    append_state_file(
        &state_dir(project_dir).join(ENDED_FILE),
        &format!("{session_id} {}\n", now_ms()),
    )
}

/// The lock one draft builder holds, so two processes never draft the same
/// session twice. Non-blocking: `None` when another process holds it (or it
/// cannot be opened), and the caller then builds nothing this time. Held
/// until the returned file is dropped.
pub fn try_draft_lock(project_dir: &Path) -> Option<std::fs::File> {
    let lock =
        crate::state_file::open_lock_file(&state_dir(project_dir).join(DRAFT_LOCK_FILE)).ok()?;
    lock.try_lock().ok()?;
    Some(lock)
}

/// Record that this session needs no automatic draft any more.
pub fn record_draft_done(project_dir: &Path, session_id: &str) -> Result<()> {
    if !is_valid_session_id(session_id) {
        return Ok(());
    }
    append_state_file(
        &state_dir(project_dir).join(ENDED_FILE),
        &format!("{session_id} {} done\n", now_ms()),
    )
}

/// Record that `handoff import` brought in the file with this SHA-256.
pub fn record_imported(project_dir: &Path, sha256: &str) -> Result<()> {
    if sha256.is_empty() || !sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Ok(());
    }
    append_state_file(
        &state_dir(project_dir).join(IMPORTED_FILE),
        &format!("{sha256}\n"),
    )
}

/// The SHA-256 of every file `handoff import` brought in. A read failure
/// is an error: an import that cannot tell must not import again.
pub fn imported_hashes(project_dir: &Path) -> Result<std::collections::HashSet<String>> {
    Ok(
        read_state_file(&state_dir(project_dir).join(IMPORTED_FILE))?
            .unwrap_or_default()
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect(),
    )
}

/// The sessions that ended without a handoff and still wait for their
/// draft, oldest first, with when they ended.
pub fn ended_without_handoff(project_dir: &Path) -> Vec<(String, u64)> {
    let Ok(Some(text)) = read_state_file(&state_dir(project_dir).join(ENDED_FILE)) else {
        return Vec::new();
    };
    let mut ended: Vec<(String, u64)> = Vec::new();
    // Dedup by set, not by scanning `ended` per line: the file grows with
    // every session end, and a linear scan per line was quadratic.
    let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
    let mut done: std::collections::HashSet<&str> = std::collections::HashSet::new();
    for l in text.lines() {
        let mut words = l.split(' ');
        let (Some(s), Some(at)) = (words.next(), words.next()) else {
            continue;
        };
        if !is_valid_session_id(s) {
            continue;
        }
        match words.next() {
            Some("done") => {
                done.insert(s);
            }
            Some(_) => {}
            None => {
                if let Ok(at) = at.trim().parse() {
                    if seen.insert(s) {
                        ended.push((s.to_string(), at));
                    }
                }
            }
        }
    }
    ended.retain(|(s, _)| !done.contains(s.as_str()));
    ended
}

/// The `ended` file is never compacted below this many lines.
const ENDED_COMPACT_MIN_LINES: usize = 256;

/// Rewrite the `ended` file to what still matters, once that drops at least
/// a quarter of it: the first `ended` line of each session still waiting for its
/// draft, and the `done` lines younger than [`ENDED_KEEP`]. On a project used
/// every day nothing is ever 14 days old, so [`prune_stale`] never deletes
/// the file, and every session end and every settled draft adds a line.
///
/// The caller must hold [`try_draft_lock`]: both `done` writers do, so no
/// `done` line can land meanwhile. `ended` lines are appended without a lock
/// (SessionEnd), so the rewrite goes through a synced temp and gives up when
/// the file grew after it was read. Declared: an append that lands between
/// that last check and the rename is lost, and that session gets no
/// automatic draft. [`ended_without_handoff`] answers the same before and
/// after, except for a session whose `done` line was dropped as old and
/// which then ends again (see the module docs).
///
/// Returns whether the file was rewritten.
pub fn compact_ended(project_dir: &Path) -> bool {
    let path = state_dir(project_dir).join(ENDED_FILE);
    let len = |p: &Path| std::fs::symlink_metadata(p).ok().map(|m| m.len());
    let Some(read_len) = len(&path) else {
        return false;
    };
    let Ok(Some(text)) = read_state_file(&path) else {
        return false;
    };
    let lines = text.lines().count();
    if lines < ENDED_COMPACT_MIN_LINES {
        return false;
    }
    let keep_after = now_ms().saturating_sub(ENDED_KEEP.as_millis() as u64);
    let mut first_end: Vec<(&str, &str)> = Vec::new();
    let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
    // The newest `done` instant of each settled session.
    let mut done: std::collections::HashMap<&str, u64> = std::collections::HashMap::new();
    for l in text.lines() {
        let mut words = l.split(' ');
        let (Some(s), Some(at)) = (words.next(), words.next()) else {
            continue;
        };
        if !is_valid_session_id(s) {
            continue;
        }
        let at = at.trim();
        match words.next() {
            Some("done") => {
                let ms = at.parse().unwrap_or(0);
                let e = done.entry(s).or_insert(ms);
                *e = (*e).max(ms);
            }
            Some(_) => {}
            None => {
                if at.parse::<u64>().is_ok() && seen.insert(s) {
                    first_end.push((s, at));
                }
            }
        }
    }
    let mut out = String::new();
    for (s, at) in &first_end {
        if !done.contains_key(s) {
            out.push_str(&format!("{s} {at}\n"));
        }
    }
    let mut recent_done: Vec<(&str, u64)> = done
        .into_iter()
        .filter(|(_, ms)| *ms >= keep_after)
        .collect();
    recent_done.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(b.0)));
    for (s, ms) in &recent_done {
        out.push_str(&format!("{s} {ms} done\n"));
    }
    // Worth a rewrite only when it drops at least a quarter of the lines.
    if (lines - out.lines().count()) * 4 < lines {
        return false;
    }
    crate::state_file::replace_state_file_if(&path, out.as_bytes(), || len(&path) == Some(read_len))
        .unwrap_or_else(|e| {
            tracing::debug!("handoff: could not compact {}: {e}", path.display());
            false
        })
}

/// Delete session records not written to for [`PRUNE_AFTER`], and the
/// `ended` file when nothing was appended to it for [`ENDED_KEEP`]. The
/// carry-over is left alone (it expires on read). Returns how many files
/// were removed.
pub fn prune_stale(project_dir: &Path) -> usize {
    let Ok(entries) = std::fs::read_dir(state_dir(project_dir)) else {
        return 0;
    };
    let now = SystemTime::now();
    let mut removed = 0;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let keep = if name == CARRY_FILE || name == DRAFT_LOCK_FILE || name == IMPORTED_FILE {
            continue;
        } else if name == ENDED_FILE {
            ENDED_KEEP
        } else {
            PRUNE_AFTER
        };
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_done_session_leaves_the_ended_list() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path();
        record_ended_without_handoff(p, "s-1").unwrap();
        record_ended_without_handoff(p, "s-2").unwrap();
        record_ended_without_handoff(p, "s-1").unwrap();
        let ids = |p: &Path| -> Vec<String> {
            ended_without_handoff(p)
                .into_iter()
                .map(|(s, _)| s)
                .collect()
        };
        assert_eq!(ids(p), vec!["s-1".to_string(), "s-2".to_string()]);
        record_draft_done(p, "s-1").unwrap();
        assert_eq!(ids(p), vec!["s-2".to_string()]);
    }

    /// ST-5: the `ended` file of a busy project is compacted to what still
    /// matters, and the pending list is the same before and after.
    #[test]
    fn the_ended_file_is_compacted_without_changing_the_pending_list() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path();
        for i in 0..200 {
            let s = format!("s-{i}");
            record_ended_without_handoff(p, &s).unwrap();
            if i % 10 != 0 {
                record_draft_done(p, &s).unwrap();
            }
        }
        // A session ended twice (resumed), still pending: its first line counts.
        record_ended_without_handoff(p, "s-0").unwrap();
        // An old `done` line (past ENDED_KEEP) is dropped.
        let path = state_dir(p).join(ENDED_FILE);
        append_state_file(&path, "old-1 1 done\n").unwrap();
        let before = ended_without_handoff(p);
        assert_eq!(before.len(), 20);

        assert!(compact_ended(p));
        let text = read_state_file(&path).unwrap().unwrap();
        assert_eq!(text.lines().count(), 20 + 180, "{text}");
        assert!(!text.contains("old-1"), "an old done line is dropped");
        assert_eq!(ended_without_handoff(p), before);
        // A settled session that ends again still gets no second draft.
        record_ended_without_handoff(p, "s-1").unwrap();
        assert_eq!(ended_without_handoff(p), before);
        // Nothing to gain the second time.
        assert!(!compact_ended(p));
    }

    #[test]
    fn a_small_ended_file_is_left_alone() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path();
        record_ended_without_handoff(p, "s-1").unwrap();
        record_draft_done(p, "s-1").unwrap();
        assert!(!compact_ended(p));
    }

    #[test]
    fn a_record_folds_every_event() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path();
        assert_eq!(read(p, "s-1"), SessionRecord::default());
        record_start(p, "s-1").unwrap();
        let first = read(p, "s-1").started_ms;
        assert!(first.is_some());
        record_start(p, "s-1").unwrap();
        assert_eq!(read(p, "s-1").started_ms, first, "the first start counts");
        for _ in 0..3 {
            record_edit(p, "s-1").unwrap();
        }
        record_loaded(p, "s-1").unwrap();
        record_digest_shown(p, "s-1").unwrap();
        let r = read(p, "s-1");
        assert_eq!(r.edits, 3);
        assert!(r.loaded && r.digest_shown && !r.saved && !r.nudged);
        record_saved(p, "s-1").unwrap();
        record_nudged(p, "s-1").unwrap();
        let r = read(p, "s-1");
        assert!(r.saved && r.nudged);
        assert_eq!(read(p, "s-2"), SessionRecord::default());
        clear(p, "s-1").unwrap();
        assert_eq!(read(p, "s-1"), SessionRecord::default());
        clear(p, "s-1").unwrap();
    }

    #[test]
    fn unsafe_ids_and_reserved_names_write_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path();
        record_edit(p, "../escape").unwrap();
        record_edit(p, "carry").unwrap();
        record_edit(p, "ended").unwrap();
        assert!(!state_dir(p).exists());
    }

    #[test]
    fn a_carry_over_is_taken_once() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path();
        assert!(take_carry(p).is_empty());
        write_carry(p, &["not an id!".into()]).unwrap();
        assert!(!state_dir(p).join(CARRY_FILE).exists());
        let id = "01a28128-6dd1-7467-a88d-458244be4197".to_string();
        write_carry(p, std::slice::from_ref(&id)).unwrap();
        assert_eq!(take_carry(p), vec![id]);
        assert!(take_carry(p).is_empty(), "used once");
    }

    #[test]
    fn an_old_carry_over_is_ignored() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path();
        let old = now_ms() - CARRY_TTL.as_millis() as u64 - 1000;
        write_state_file(
            &state_dir(p).join(CARRY_FILE),
            &format!("{old} 01a28128-6dd1-7467-a88d-458244be4197\n"),
        )
        .unwrap();
        assert!(take_carry(p).is_empty());
    }

    #[test]
    fn ended_sessions_are_listed() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path();
        record_ended_without_handoff(p, "s-1").unwrap();
        record_ended_without_handoff(p, "../x").unwrap();
        let ended = ended_without_handoff(p);
        assert_eq!(ended.len(), 1);
        assert_eq!(ended[0].0, "s-1");
        // Pruning leaves the project-level files.
        assert_eq!(prune_stale(p), 0);
        assert_eq!(ended_without_handoff(p).len(), 1);
    }
}
