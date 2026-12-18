//! The git rule for committed shared memories (server plan §6.7).
//!
//! A change the external-change scan finds in a committed shared memory
//! file is **skipped** (no ops) when both hold:
//!
//! 1. the file is clean in git: `git status` does not list it (untracked and
//!    ignored files are listed, so they are not clean);
//! 2. HEAD moved since the last scan by checkout, switch, pull, merge,
//!    rebase, reset, cherry-pick, revert or am, read from the HEAD reflog.
//!    New entries that are only `commit` / `commit (amend)` / `commit
//!    (initial)` are the user's own edits, and the change replicates.
//!
//! When git's state cannot be read (git missing, a timeout, no reflog), the
//! change replicates. On a store's first scan there is no recorded reflog
//! position, so HEAD counts as not moved: every change replicates (declared;
//! this is how memories that exist before sync is turned on reach the log).

use crate::memory_file;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// How the scan runs git. Tests point `program` at a missing binary to
/// simulate "git is not installed".
#[derive(Debug, Clone)]
pub struct GitProbe {
    pub program: PathBuf,
    pub timeout: Duration,
}

impl Default for GitProbe {
    fn default() -> Self {
        Self {
            program: PathBuf::from("git"),
            timeout: Duration::from_secs(2),
        }
    }
}

/// The git directory of the checkout `dir` is in: the nearest `.git` above
/// it, a directory or a `gitdir:` file. `None` outside a checkout.
pub fn git_dir_for(dir: &Path) -> Option<PathBuf> {
    let start = std::fs::canonicalize(dir).ok()?;
    for d in start.ancestors() {
        let dot = d.join(".git");
        let Ok(meta) = std::fs::metadata(&dot) else {
            continue;
        };
        if meta.is_dir() {
            return Some(dot);
        }
        if meta.is_file() {
            let text = std::fs::read_to_string(&dot).ok()?;
            let target = text.trim().strip_prefix("gitdir:")?.trim();
            let p = Path::new(target);
            return Some(if p.is_absolute() {
                p.to_path_buf()
            } else {
                d.join(p)
            });
        }
    }
    None
}

/// Whether a reflog message records HEAD moving to other content (not the
/// user committing their own edit).
pub fn is_head_move(message: &str) -> bool {
    const MOVES: [&str; 12] = [
        "checkout:",
        "pull",
        "merge ",
        "merge:",
        "rebase",
        "reset:",
        "cherry-pick",
        "revert:",
        "am:",
        "am ",
        "commit (merge)",
        "commit (cherry-pick)",
    ];
    MOVES.iter().any(|m| message.starts_with(m))
}

/// What the HEAD reflog says since the last scan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReflogCheck {
    /// `Some(true)`: HEAD moved; `Some(false)`: it did not (or this is the
    /// first scan); `None`: the reflog cannot be read, or it was rewritten
    /// since the last scan (expired, or replaced), so the new entries are
    /// not known.
    pub moved: Option<bool>,
    /// Where the reflog ends now, to record for the next scan: its length
    /// and its last line.
    pub position: Option<String>,
    /// HEAD at the last scan: the old object id of the first new entry.
    pub prev_head: Option<String>,
}

fn position_of(bytes: &[u8]) -> String {
    let body = bytes.strip_suffix(b"\n").unwrap_or(bytes);
    let last = body
        .iter()
        .rposition(|b| *b == b'\n')
        .map_or(body, |i| &body[i + 1..]);
    format!("{}\t{}", bytes.len(), String::from_utf8_lossy(last))
}

/// Where the entries after `since`'s last line start in `bytes`, when that
/// line is still a line of the reflog (older entries were expired).
fn expired_position(bytes: &[u8], since: &str) -> Option<usize> {
    let (_, line) = since.split_once('\t')?;
    if line.is_empty() {
        return None;
    }
    let mut start = 0;
    let mut found = None;
    for piece in bytes.split_inclusive(|b| *b == b'\n') {
        let end = start + piece.len();
        if piece.strip_suffix(b"\n").unwrap_or(piece) == line.as_bytes() {
            found = Some(end);
        }
        start = end;
    }
    found
}

/// Read the HEAD reflog of `git_dir` past `since` (the position recorded at
/// the last scan). When the reflog no longer ends at that position with
/// that line (it was expired or rewritten), the new entries cannot be told
/// apart from old ones, and the answer is "unknown".
pub fn reflog_check(git_dir: &Path, since: Option<&str>) -> ReflogCheck {
    let path = git_dir.join("logs").join("HEAD");
    let Ok(bytes) = std::fs::read(&path) else {
        return ReflogCheck {
            moved: None,
            position: None,
            prev_head: None,
        };
    };
    let position = Some(position_of(&bytes));
    let Some(since) = since else {
        return ReflogCheck {
            moved: Some(false),
            position,
            prev_head: None,
        };
    };
    let at = since
        .split_once('\t')
        .and_then(|(len, _)| len.parse::<usize>().ok())
        .filter(|len| *len <= bytes.len() && position_of(&bytes[..*len]) == since)
        // `git reflog expire` (run by `git gc`) drops the oldest entries
        // and keeps the recent tail: when the line the last scan ended at
        // is still there, the reflog continues from it. Each line holds
        // two object ids and a timestamp, so a match is that entry.
        .or_else(|| expired_position(&bytes, since));
    let Some(at) = at else {
        return ReflogCheck {
            moved: None,
            position,
            prev_head: None,
        };
    };
    let new = String::from_utf8_lossy(&bytes[at..]);
    let prev_head = new
        .lines()
        .next()
        .and_then(|l| l.split(' ').next())
        .map(str::to_string);
    let moved = new
        .lines()
        .filter_map(|l| l.split_once('\t').map(|(_, m)| m))
        .any(is_head_move);
    ReflogCheck {
        moved: Some(moved),
        position,
        prev_head,
    }
}

/// The ids of memory files under `<project>/.engramdb/memories` in commit
/// `rev`. `None` when git cannot answer.
pub async fn memory_ids_at(
    probe: &GitProbe,
    project_dir: &Path,
    rev: &str,
) -> Option<HashSet<String>> {
    let out = run_git(
        probe,
        project_dir,
        &[
            "ls-tree",
            "-r",
            "-z",
            "--name-only",
            rev,
            "--",
            ".engramdb/memories",
        ],
    )
    .await?;
    let mut ids = HashSet::new();
    for f in out.split(|b| *b == 0).filter(|f| !f.is_empty()) {
        let f = String::from_utf8_lossy(f);
        let name = Path::new(f.as_ref()).file_name().and_then(|n| n.to_str());
        if let Some(stem) = name.and_then(|n| n.strip_suffix(".md")) {
            ids.insert(memory_file::extract_id_from_stem(stem).to_string());
        }
    }
    Some(ids)
}

/// The ids of every memory file under `<project>/.engramdb/memories` that
/// any commit reachable from any ref touched: the memories git knows of in
/// this repository, on any branch. One `git log`. `None` when git cannot
/// answer.
pub async fn memory_ids_in_history(
    probe: &GitProbe,
    project_dir: &Path,
) -> Option<HashSet<String>> {
    let out = run_git(
        probe,
        project_dir,
        &[
            "log",
            "--all",
            "--format=",
            "--name-only",
            "-z",
            "--",
            ".engramdb/memories",
        ],
    )
    .await?;
    let mut ids = HashSet::new();
    for f in out
        .split(|b| *b == 0 || *b == b'\n')
        .filter(|f| !f.is_empty())
    {
        let f = String::from_utf8_lossy(f);
        let name = Path::new(f.as_ref()).file_name().and_then(|n| n.to_str());
        if let Some(stem) = name.and_then(|n| n.strip_suffix(".md")) {
            ids.insert(memory_file::extract_id_from_stem(stem).to_string());
        }
    }
    Some(ids)
}

async fn run_git(probe: &GitProbe, dir: &Path, args: &[&str]) -> Option<Vec<u8>> {
    let mut cmd = tokio::process::Command::new(&probe.program);
    cmd.arg("-C")
        .arg(dir)
        .args(args)
        .env("GIT_OPTIONAL_LOCKS", "0")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true);
    for var in [
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        "GIT_OBJECT_DIRECTORY",
        "GIT_NAMESPACE",
        "GIT_PREFIX",
    ] {
        cmd.env_remove(var);
    }
    match tokio::time::timeout(probe.timeout, cmd.output()).await {
        Ok(Ok(out)) if out.status.success() => Some(out.stdout),
        _ => None,
    }
}

/// The ids of memory files under `<project>/.engramdb/memories` that git
/// lists as not clean (modified, added, deleted, renamed, untracked or
/// ignored). `None` when git cannot answer.
pub async fn unclean_memory_ids(probe: &GitProbe, project_dir: &Path) -> Option<HashSet<String>> {
    let out = run_git(
        probe,
        project_dir,
        &[
            "status",
            "--porcelain=v2",
            "-z",
            "--untracked-files=all",
            "--ignored=matching",
            "--",
            ".engramdb/memories",
        ],
    )
    .await?;
    Some(parse_status_ids(&out))
}

/// Memory ids named in `git status --porcelain=v2 -z` output. A rename
/// entry (`2 …`) is followed by its original path as a separate field,
/// which names a memory too.
fn parse_status_ids(out: &[u8]) -> HashSet<String> {
    let mut ids = HashSet::new();
    let mut fields = out.split(|b| *b == 0).filter(|f| !f.is_empty());
    let mut add = |path: &str| {
        let name = Path::new(path).file_name().and_then(|n| n.to_str());
        if let Some(stem) = name.and_then(|n| n.strip_suffix(".md")) {
            ids.insert(memory_file::extract_id_from_stem(stem).to_string());
        }
    };
    while let Some(f) = fields.next() {
        let f = String::from_utf8_lossy(f);
        let path = match f.as_bytes().first() {
            // `1 XY sub mH mI mW hH hI path`
            Some(b'1') => f.splitn(9, ' ').nth(8),
            // `2 XY sub mH mI mW hH hI Xscore path`, then the original path.
            Some(b'2') => {
                let p = f.splitn(10, ' ').nth(9).map(str::to_string);
                if let Some(orig) = fields.next() {
                    add(&String::from_utf8_lossy(orig));
                }
                if let Some(p) = p {
                    add(&p);
                }
                continue;
            }
            // `u XY sub m1 m2 m3 mW h1 h2 h3 path`
            Some(b'u') => f.splitn(11, ' ').nth(10),
            // `? path` / `! path`
            Some(b'?') | Some(b'!') => f.get(2..),
            _ => None,
        };
        if let Some(p) = path {
            add(p);
        }
    }
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn head_moves_and_own_commits_are_told_apart() {
        for m in [
            "checkout: moving from main to feature",
            "pull: Fast-forward",
            "pull --rebase (start): checkout abc",
            "merge feature: Fast-forward",
            "rebase (finish): returning to refs/heads/main",
            "rebase -i (start): checkout HEAD~2",
            "reset: moving to HEAD~1",
            "cherry-pick: fix",
            "revert: Revert \"x\"",
            "am: patch",
            "commit (merge): Merge branch 'x'",
        ] {
            assert!(is_head_move(m), "{m}");
        }
        for m in [
            "commit: edit memory",
            "commit (amend): edit memory",
            "commit (initial): first",
        ] {
            assert!(!is_head_move(m), "{m}");
        }
    }

    #[test]
    fn status_entries_name_their_memory_ids() {
        let out = b"1 .M N... 100644 100644 100644 a b .engramdb/memories/aaaa-x.md\0\
? .engramdb/memories/bbbb-y.md\0\
2 R. N... 100644 100644 100644 a b R100 .engramdb/memories/cccc-z.md\0.engramdb/memories/dddd-w.md\0\
! .engramdb/memories/eeee-v.md\0";
        let ids = parse_status_ids(out);
        for stem in ["aaaa-x", "bbbb-y", "cccc-z", "dddd-w", "eeee-v"] {
            assert!(
                ids.contains(memory_file::extract_id_from_stem(stem)),
                "{stem}: {ids:?}"
            );
        }
    }

    #[test]
    fn a_reflog_read_from_the_last_position() {
        let tmp = tempfile::TempDir::new().unwrap();
        let logs = tmp.path().join("logs");
        std::fs::create_dir_all(&logs).unwrap();
        let line = |old: char, m: &str| {
            format!(
                "{} {} A <a@b> 0 +0000\t{m}\n",
                old.to_string().repeat(40),
                "1".repeat(40)
            )
        };
        std::fs::write(logs.join("HEAD"), line('0', "commit (initial): x")).unwrap();
        let first = reflog_check(tmp.path(), None);
        assert_eq!(first.moved, Some(false));
        let mut text = std::fs::read_to_string(logs.join("HEAD")).unwrap();
        text.push_str(&line('a', "commit: y"));
        std::fs::write(logs.join("HEAD"), &text).unwrap();
        let second = reflog_check(tmp.path(), first.position.as_deref());
        assert_eq!(second.moved, Some(false));
        assert_eq!(second.prev_head.as_deref(), Some("a".repeat(40).as_str()));
        text.push_str(&line('b', "checkout: moving from a to b"));
        std::fs::write(logs.join("HEAD"), &text).unwrap();
        let third = reflog_check(tmp.path(), second.position.as_deref());
        assert_eq!(third.moved, Some(true));
        // A rewritten reflog (expired, then grown past the old length) is
        // not read from a stale offset.
        let rewritten = format!(
            "{}{}",
            line('c', "commit: z").repeat(3),
            line('d', "commit: w")
        );
        std::fs::write(logs.join("HEAD"), &rewritten).unwrap();
        assert_eq!(
            reflog_check(tmp.path(), third.position.as_deref()).moved,
            None
        );
        assert_eq!(
            reflog_check(&tmp.path().join("none"), Some("0\tx")).moved,
            None
        );
        // Expired entries at the front, the last scan's line still there:
        // the reflog continues from it.
        let fourth = reflog_check(tmp.path(), Some(&position_of(rewritten.as_bytes())));
        let expired = format!(
            "{}{}{}",
            line('c', "commit: z"),
            line('d', "commit: w"),
            line('e', "checkout: moving from d to e")
        );
        std::fs::write(logs.join("HEAD"), &expired).unwrap();
        let after = reflog_check(tmp.path(), fourth.position.as_deref());
        assert_eq!(after.moved, Some(true));
        assert_eq!(after.prev_head.as_deref(), Some("e".repeat(40).as_str()));
    }
}
