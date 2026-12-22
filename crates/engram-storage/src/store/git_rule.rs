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
//!
//! **A missing file** has its own, stricter rule ([`judge_removals`]): a
//! `delete` is final on every replica, so one is sent only when git can show
//! that the user removed the file ([`Removal`]). Where git gives no answer,
//! or is in the middle of an operation, nothing is decided
//! ([`Removals::Hold`]) and the next scan asks again.

use super::git_replay::{replay, Fate, Replay};
use crate::memory_file;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::AsyncWriteExt;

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

/// The git checkout that holds a project's shared memories.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Checkout {
    /// Its git directory (a worktree's own one).
    pub git_dir: PathBuf,
    /// The directory git runs in.
    pub base: PathBuf,
    /// The shared memories directory, relative to `base`.
    pub rel: &'static str,
}

impl Checkout {
    /// The checkout `<project>/.engramdb/memories` is in: `.engramdb` itself
    /// when it is a repository of its own (a submodule, a nested clone), else
    /// the nearest one at or above the project. `None` outside git.
    pub fn find(project_dir: &Path) -> Option<Self> {
        let own = project_dir.join(".engramdb");
        if let Some(git_dir) = git_dir_at(&own) {
            return Some(Self {
                git_dir,
                base: own,
                rel: "memories",
            });
        }
        let start = std::fs::canonicalize(project_dir).ok()?;
        start.ancestors().find_map(git_dir_at).map(|git_dir| Self {
            git_dir,
            base: project_dir.to_path_buf(),
            rel: ".engramdb/memories",
        })
    }
}

/// The git directory `dir/.git` names: a directory, or a `gitdir:` file. A
/// `.git` that is there but cannot be read is returned as it is: git then
/// gives no answer, which is not the same as "outside git".
fn git_dir_at(dir: &Path) -> Option<PathBuf> {
    let dot = dir.join(".git");
    let meta = match std::fs::metadata(&dot) {
        Ok(meta) => meta,
        Err(e)
            if matches!(
                e.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
            ) =>
        {
            return None
        }
        Err(_) => return Some(dot),
    };
    if !meta.is_file() {
        return Some(dot);
    }
    let text = std::fs::read_to_string(&dot).unwrap_or_default();
    match text.trim().strip_prefix("gitdir:") {
        // `join` keeps an absolute target as it is.
        Some(target) => Some(dir.join(target.trim())),
        None => Some(dot),
    }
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

/// The object id git writes for "no commit" (SHA-1 or SHA-256 long).
fn is_null_oid(oid: &str) -> bool {
    oid.bytes().all(|b| b == b'0')
}

/// One entry of the HEAD reflog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReflogEntry {
    /// The commit HEAD was at, and the one it moved to.
    pub old: String,
    pub new: String,
    pub message: String,
}

impl ReflogEntry {
    fn parse(line: &str) -> Option<Self> {
        let (head, message) = line.split_once('\t').unwrap_or((line, ""));
        let mut oids = head.split(' ');
        let (old, new) = (oids.next()?, oids.next()?);
        let is_oid = |s: &str| s.len() >= 40 && s.bytes().all(|b| b.is_ascii_hexdigit());
        (is_oid(old) && is_oid(new)).then(|| Self {
            old: old.to_string(),
            new: new.to_string(),
            message: message.to_string(),
        })
    }

    /// The user committing their own work. Every other message, an unknown
    /// or empty one included, is git (or a tool) moving HEAD, and so are the
    /// commits that conclude a `revert` or a `merge --squash`, whose message
    /// git wrote.
    pub(super) fn is_own_commit(&self) -> bool {
        const GIT_WROTE: [&str; 2] = ["Revert \"", "Squashed commit of the following"];
        ["commit: ", "commit (amend): ", "commit (initial): "]
            .iter()
            .find_map(|m| self.message.strip_prefix(m))
            .is_some_and(|subject| !GIT_WROTE.iter().any(|g| subject.starts_with(g)))
    }

    pub(super) fn is_reset(&self) -> bool {
        self.message.starts_with("reset:")
    }

    /// Whether git wrote the new commit's files into the working tree. A
    /// `reset` may not have (`--soft`, `--mixed`), and of a message git does
    /// not write nothing is known.
    pub(super) fn writes_files(&self) -> bool {
        is_head_move(&self.message) && !self.is_reset()
    }

    /// A step of a rebase, `git pull --rebase` included.
    pub(super) fn is_rebase(&self) -> bool {
        self.message.starts_with("rebase") || self.message.starts_with("pull --rebase") || {
            let steps = ["(start)", "(pick)", "(finish)", "(abort)"];
            self.message.starts_with("pull") && steps.iter().any(|s| self.has_step(s))
        }
    }

    /// The entry a rebase ends with.
    pub(super) fn ends_rebase(&self) -> bool {
        self.has_step("(finish)")
            || self.has_step("(abort)")
            || self.message.starts_with("rebase finished")
    }

    /// `rebase (start): …`, `pull --rebase origin main (finish): …`: the
    /// step a rebase entry names.
    pub(super) fn has_step(&self, step: &str) -> bool {
        self.message
            .split_once(':')
            .is_some_and(|(action, _)| action.ends_with(step))
    }
}

/// Whether `entries` tell all that happened to HEAD since the last scan: they
/// start at the commit it recorded (`since`, a position; without one, where
/// the reflog begins), each continues from the one before, and the last ends
/// at `head`. HEAD moves without an entry too: `git switch --orphan`, `git
/// reflog delete`.
fn is_whole(since: Option<&str>, entries: &[ReflogEntry], head: Option<&str>) -> bool {
    let mut at = match since {
        Some(since) => since
            .split_once('\t')
            .and_then(|(_, line)| ReflogEntry::parse(line))
            .map(|e| e.new),
        None => entries
            .first()
            .map(|e| e.old.clone())
            .filter(|o| is_null_oid(o)),
    };
    for e in entries {
        if at.as_ref() != Some(&e.old) {
            return false;
        }
        at = Some(e.new.clone());
    }
    match (at, head) {
        (Some(at), Some(head)) => at == head,
        (Some(at), None) => is_null_oid(&at),
        (None, _) => false,
    }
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
    /// The entries since the last scan, oldest first: the whole reflog when
    /// no position was recorded (it began after the last scan), none when
    /// `moved` is `None`.
    pub entries: Vec<ReflogEntry>,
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

/// The HEAD reflog as it was at one moment.
#[derive(Debug, Clone)]
pub struct HeadLog(Option<Vec<u8>>);

impl HeadLog {
    /// Read the HEAD reflog of `git_dir`. One that cannot be read (there is
    /// none) answers "unknown" to everything.
    pub fn read(git_dir: &Path) -> Self {
        Self(std::fs::read(git_dir.join("logs").join("HEAD")).ok())
    }

    /// Where it ends, to record for a later scan.
    pub fn position(&self) -> Option<String> {
        self.0.as_deref().map(position_of)
    }

    /// The offset after the entry that `since` names. `None` when the
    /// reflog no longer ends there with that line (it was expired or
    /// rewritten): new entries cannot be told apart from old ones.
    fn offset(&self, since: &str) -> Option<usize> {
        let bytes = self.0.as_deref()?;
        since
            .split_once('\t')
            .and_then(|(len, _)| len.parse::<usize>().ok())
            .filter(|len| *len <= bytes.len() && position_of(&bytes[..*len]) == since)
            // `git reflog expire` (run by `git gc`) drops the oldest entries
            // and keeps the recent tail: when the line the last scan ended at
            // is still there, the reflog continues from it. Each line holds
            // two object ids and a timestamp, so a match is that entry.
            .or_else(|| expired_position(bytes, since))
    }

    /// What it says past `since`, the position a scan recorded.
    pub fn check(&self, since: Option<&str>) -> ReflogCheck {
        let entries = match (&self.0, since) {
            (None, _) => None,
            (Some(bytes), None) => Some(parse_entries(bytes)),
            (Some(bytes), Some(since)) => self.offset(since).map(|at| parse_entries(&bytes[at..])),
        };
        ReflogCheck {
            moved: entries
                .as_ref()
                .map(|e| since.is_some() && e.iter().any(|e| is_head_move(&e.message))),
            position: self.position(),
            entries: entries.unwrap_or_default(),
        }
    }

    /// Whether HEAD moved past the later of two recorded positions. See
    /// [`ReflogCheck::moved`].
    pub fn moved_since_later(&self, a: Option<&str>, b: Option<&str>) -> Option<bool> {
        let later = [a, b]
            .into_iter()
            .flatten()
            .max_by_key(|since| self.offset(since));
        self.check(later).moved
    }
}

/// Read the HEAD reflog of `git_dir` past `since`.
pub fn reflog_check(git_dir: &Path, since: Option<&str>) -> ReflogCheck {
    HeadLog::read(git_dir).check(since)
}

fn parse_entries(bytes: &[u8]) -> Vec<ReflogEntry> {
    String::from_utf8_lossy(bytes)
        .lines()
        .filter_map(ReflogEntry::parse)
        .collect()
}

/// A stash as young as this may still be at work: git writes its entry
/// before it takes the files out of the working tree.
const STASH_SETTLES: i64 = 60;

/// The commits of the stashes there are now, from the stash's reflog: read
/// on every scan, so without running git. Empty when there is none, or no
/// file that lists them (a reftable repository): every stash then counts as
/// made since the last scan. So does one that is not at least
/// [`STASH_SETTLES`] seconds old: it is left out.
pub fn stash_commits(git_dir: &Path) -> HashSet<String> {
    let now = chrono::Utc::now().timestamp();
    // A worktree shares the stash with its main checkout.
    let common = match std::fs::read_to_string(git_dir.join("commondir")) {
        Ok(text) => git_dir.join(text.trim()),
        Err(_) => git_dir.to_path_buf(),
    };
    let log = std::fs::read(common.join("logs").join("refs").join("stash")).unwrap_or_default();
    String::from_utf8_lossy(&log)
        .lines()
        .filter(|line| {
            // `<old> <new> <name> <<email>> <seconds> <zone>\t<message>`
            let head = line.split('\t').next().unwrap_or_default();
            let at = head.rsplit(' ').nth(1).and_then(|s| s.parse::<i64>().ok());
            at.is_some_and(|at| now - at >= STASH_SETTLES)
        })
        .filter_map(ReflogEntry::parse)
        .map(|e| e.new)
        .collect()
}

/// One stash made since the last scan: what it took out of the working tree.
struct Stash {
    /// The commit HEAD was at.
    base: String,
    /// Its untracked files, and those it holds that `base` does not.
    took: HashSet<String>,
}

/// The memory id a path names, when it is a `.md` file.
fn memory_id_of(path: &str) -> Option<String> {
    let stem = Path::new(path).file_name()?.to_str()?.strip_suffix(".md")?;
    Some(memory_file::extract_id_from_stem(stem).to_string())
}

/// The ids of every memory file under `<project>/.engramdb/memories` that
/// any commit reachable from any ref touched: the memories git knows of in
/// this repository, on any branch. One `git log`. `None` when git cannot
/// answer.
pub async fn memory_ids_in_history(probe: &GitProbe, co: &Checkout) -> Option<HashSet<String>> {
    let out = run_git(
        probe,
        co,
        &[
            "log",
            "--all",
            "--format=",
            "--name-only",
            "-z",
            "--",
            co.rel,
        ],
    )
    .await?;
    Some(
        out.split(|b| *b == 0 || *b == b'\n')
            .filter_map(|f| memory_id_of(&String::from_utf8_lossy(f)))
            .collect(),
    )
}

/// Run git in the checkout and return its output, `None` when it fails or
/// takes longer than the probe allows.
async fn run_git(probe: &GitProbe, co: &Checkout, args: &[&str]) -> Option<Vec<u8>> {
    let (code, out) = run_git_with(probe, co, args, Vec::new()).await?;
    (code == 0).then_some(out)
}

/// [`run_git`] with `input` on stdin, returning the exit code too.
async fn run_git_with(
    probe: &GitProbe,
    co: &Checkout,
    args: &[&str],
    input: Vec<u8>,
) -> Option<(i32, Vec<u8>)> {
    let mut cmd = tokio::process::Command::new(&probe.program);
    cmd.arg("-C")
        .arg(&co.base)
        .args(args)
        .env("GIT_OPTIONAL_LOCKS", "0")
        // An object a partial clone lacks is "missing", not a download.
        .env("GIT_NO_LAZY_FETCH", "1")
        .stdin(if input.is_empty() {
            std::process::Stdio::null()
        } else {
            std::process::Stdio::piped()
        })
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
    let run = async {
        let mut child = cmd.spawn().ok()?;
        let stdin = child.stdin.take();
        // Written while the output is read: git answers line by line, and
        // either pipe can fill.
        let feed = async move {
            if let Some(mut stdin) = stdin {
                let _ = stdin.write_all(&input).await;
            }
        };
        let (_, out) = tokio::join!(feed, child.wait_with_output());
        let out = out.ok()?;
        Some((out.status.code()?, out.stdout))
    };
    tokio::time::timeout(probe.timeout, run)
        .await
        .ok()
        .flatten()
}

/// What `git status` says about the memory files.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Status {
    /// Ids of every file it lists: modified, added, deleted, renamed,
    /// untracked or ignored.
    pub unclean: HashSet<String>,
    /// Those of them that HEAD or the index holds.
    pub tracked: HashSet<String>,
    /// Those of them that HEAD holds and the index no longer does: their
    /// removal is staged.
    pub removal_staged: HashSet<String>,
    /// Whether the index differs from HEAD for a memory file.
    pub staged: bool,
    /// Whether a memory file has an unresolved conflict.
    pub conflict: bool,
    /// Git lists the whole directory as ignored or untracked, in one line
    /// that names no file (`! .engramdb/`): it holds none of them.
    pub outside: bool,
}

impl Status {
    /// Whether the file of memory `id` is exactly git's committed content.
    /// A file git ignores or does not track is never git's.
    pub fn is_git_content(&self, id: &str) -> bool {
        !self.outside && !self.unclean.contains(id)
    }
}

/// `git status` for the memory files. `None` when git cannot answer.
pub async fn memory_status(probe: &GitProbe, co: &Checkout) -> Option<Status> {
    let out = run_git(
        probe,
        co,
        &[
            "status",
            "--porcelain=v2",
            "-z",
            "--untracked-files=all",
            "--ignored=matching",
            "--",
            co.rel,
        ],
    )
    .await?;
    Some(parse_status(&out, co.rel))
}

/// Read `git status --porcelain=v2 -z` output. A rename entry (`2 …`) is
/// followed by its original path as a separate field, which names a memory
/// too. `rel` is the memories directory the query named. Git lists a
/// directory that is ignored as a whole as one entry ending in `/`, with
/// its path from the top of the repository. Within that query it is the
/// memories directory, a parent of it, or a directory inside it.
fn parse_status(out: &[u8], rel: &str) -> Status {
    let inside = |path: &str| {
        path.match_indices(rel).any(|(at, _)| {
            (at == 0 || path.as_bytes()[at - 1] == b'/')
                && path[at + rel.len()..]
                    .strip_prefix('/')
                    .is_some_and(|rest| !rest.is_empty())
        })
    };
    let mut st = Status::default();
    let mut fields = out.split(|b| *b == 0).filter(|f| !f.is_empty());
    while let Some(f) = fields.next() {
        let f = String::from_utf8_lossy(f);
        let mut add = |path: Option<&str>, tracked: bool| {
            if let Some(id) = path.and_then(memory_id_of) {
                if tracked {
                    st.tracked.insert(id.clone());
                }
                st.unclean.insert(id);
            }
        };
        // `X` of the `XY` of a tracked entry: the index against HEAD.
        let index = match f.as_bytes() {
            [b'1' | b'2' | b'u', b' ', x, ..] => *x,
            _ => b'.',
        };
        st.staged |= index != b'.';
        let removed = |path: Option<&str>| path.and_then(memory_id_of);
        match f.as_bytes().first() {
            // `1 XY sub mH mI mW hH hI path`
            Some(b'1') => {
                let path = f.splitn(9, ' ').nth(8);
                add(path, true);
                if index == b'D' {
                    st.removal_staged.extend(removed(path));
                }
            }
            // `2 XY sub mH mI mW hH hI Xscore path`, then the original path.
            Some(b'2') => {
                add(f.splitn(10, ' ').nth(9), true);
                if let Some(orig) = fields.next() {
                    let orig = String::from_utf8_lossy(orig);
                    add(Some(&orig), true);
                    if index == b'R' {
                        st.removal_staged.extend(removed(Some(&orig)));
                    }
                }
            }
            // `u XY sub m1 m2 m3 mW h1 h2 h3 path`
            Some(b'u') => {
                add(f.splitn(11, ' ').nth(10), true);
                st.conflict = true;
            }
            // `? path` / `! path`
            Some(b'?') | Some(b'!') => {
                let path = f.get(2..).unwrap_or_default();
                if path.ends_with('/') && !inside(path) {
                    st.outside = true;
                } else {
                    add(Some(path), false);
                }
            }
            _ => {}
        }
    }
    st
}

/// What git says about a memory file that is gone from the working tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Removal {
    /// The user committed its removal.
    Committed,
    /// The user staged its removal (`git rm`) and has not committed it yet.
    Staged,
    /// The user removed the file: it is still in HEAD or the index, or git
    /// never held it and did nothing since the last scan that removes such
    /// a file.
    ByHand,
    /// Git removed it, or keeps it out of the working tree: a checkout, a
    /// reset, a rebase, a merge, a stash, a sparse checkout.
    Git,
    /// Git cannot tell. Never a delete: a delete is final on every replica.
    Unclear,
    /// It cannot tell yet: the next scan asks again.
    Wait,
}

/// [`judge_removals`]' answer.
#[derive(Debug, PartialEq, Eq)]
pub enum Removals {
    /// Nothing can be decided now, and why. The caller sends no delete and
    /// keeps the reflog position, so the next scan sees the same entries.
    Hold(String),
    Judged(HashMap<String, Removal>),
}

/// What git left behind when an operation is under way in `git_dir`. The
/// working tree is then between two states: files are gone that no commit
/// and no reflog entry accounts for yet. One that only left a message
/// is apart ([`waiting_message`]).
fn operation_in_progress(git_dir: &Path) -> Option<&'static str> {
    [
        "index.lock",
        "rebase-merge",
        "rebase-apply",
        "MERGE_HEAD",
        "CHERRY_PICK_HEAD",
        "REVERT_HEAD",
        "sequencer",
    ]
    .into_iter()
    .find(|name| std::fs::symlink_metadata(git_dir.join(name)).is_ok())
}

/// The message a `merge --squash`, a `cherry-pick -n` or a `revert -n` left
/// for the commit that is to follow. It is under way while the index holds
/// what it staged. After a `git restore` the message stays, and the files it
/// removed may be gone still, until the next commit.
fn waiting_message(git_dir: &Path) -> Option<&'static str> {
    ["SQUASH_MSG", "MERGE_MSG"]
        .into_iter()
        .find(|name| std::fs::symlink_metadata(git_dir.join(name)).is_ok())
}

/// The memory ids in one commit, `None` when the commit is not here (pruned)
/// or its memory directory cannot be read.
type TreeIds = Option<HashSet<String>>;

/// The memory ids each of `revs` holds, and the commit `HEAD` names (`None`:
/// unborn). `None` when git cannot answer.
async fn trees_at(
    probe: &GitProbe,
    co: &Checkout,
    revs: &[String],
) -> Option<(HashMap<String, TreeIds>, Option<String>)> {
    let mut ask = String::from("HEAD^{commit}\n");
    for rev in revs {
        ask.push_str(&format!("{rev}^{{tree}}\n{rev}:./{}\n", co.rel));
    }
    let (code, out) =
        run_git_with(probe, co, &["cat-file", "--batch-check"], ask.into_bytes()).await?;
    let out = String::from_utf8(out).ok()?;
    // `<oid> <type> <size>`, or `<what was asked> missing`.
    let answers: Vec<Option<(&str, &str)>> = out
        .lines()
        .map(|l| {
            let mut w = l.split(' ');
            let (oid, kind) = (w.next()?, w.next()?);
            w.next().map(|_| (oid, kind))
        })
        .collect();
    if code != 0 || answers.len() != 1 + 2 * revs.len() {
        return None;
    }
    let mut dirs: Vec<&str> = answers[1..]
        .chunks(2)
        .filter_map(|c| c[1].filter(|(_, kind)| *kind == "tree").map(|(oid, _)| oid))
        .collect();
    dirs.sort_unstable();
    dirs.dedup();
    let listed = list_trees(probe, co, &dirs).await?;
    let mut trees = HashMap::new();
    for (rev, c) in revs.iter().zip(answers[1..].chunks(2)) {
        let ids = match (c[0], c[1]) {
            (None, _) => None,
            (Some(_), None) => Some(HashSet::new()),
            (Some(_), Some((oid, _))) => listed.get(oid).cloned(),
        };
        trees.insert(rev.clone(), ids);
    }
    Some((trees, answers[0].map(|(oid, _)| oid.to_string())))
}

/// The memory ids in each tree object of `oids`.
async fn list_trees(
    probe: &GitProbe,
    co: &Checkout,
    oids: &[&str],
) -> Option<HashMap<String, HashSet<String>>> {
    let mut trees = HashMap::new();
    if oids.is_empty() {
        return Some(trees);
    }
    let ask: String = oids.iter().map(|o| format!("{o}\n")).collect();
    let (code, out) = run_git_with(probe, co, &["cat-file", "--batch"], ask.into_bytes()).await?;
    if code != 0 {
        return None;
    }
    // Per object: `<oid> tree <size>\n<content>\n`, the content being
    // `<mode> <name>\0<binary oid>` per entry.
    let mut rest = out.as_slice();
    for oid in oids {
        let eol = rest.iter().position(|b| *b == b'\n')?;
        let header = std::str::from_utf8(&rest[..eol]).ok()?;
        let size: usize = header.strip_prefix(&format!("{oid} tree "))?.parse().ok()?;
        let mut tree = rest.get(eol + 1..eol + 1 + size)?;
        rest = rest.get(eol + 2 + size..)?;
        let mut ids = HashSet::new();
        while !tree.is_empty() {
            let nul = tree.iter().position(|b| *b == 0)?;
            let entry = String::from_utf8_lossy(&tree[..nul]);
            ids.extend(memory_id_of(entry.split_once(' ')?.1));
            tree = tree.get(nul + 1 + oid.len() / 2..)?;
        }
        trees.insert(oid.to_string(), ids);
    }
    Some(trees)
}

/// What happened in git since the last scan.
#[derive(Debug, Clone, Copy)]
pub struct Window<'a> {
    /// The position that scan recorded, and the reflog read from it.
    pub since: Option<&'a str>,
    pub check: &'a ReflogCheck,
    /// The stashes there were then; `None`: not recorded.
    pub old_stashes: Option<&'a HashSet<String>>,
}

/// Judge the shared memory files `ids`, which the op log holds live and
/// which are gone from the working tree. `absent` are more of them that
/// were gone, by git, at the last scan too: their files can have come back
/// and gone again in the window, and only [`Removal::Committed`] says
/// something about them. `status` is what [`memory_status`] answered.
///
/// **The default is that git took the file.** An answer that sends a delete
/// needs all of this:
///
/// 1. the reflog tells everything HEAD did since the last scan
///    ([`is_whole`]), and every commit it names can be read;
/// 2. replayed for the file ([`super::git_replay`]), it says that the user's
///    own commit removed it, or that the file was in the working tree and
///    git did nothing since that takes it out (then it is missing by hand);
/// 3. no stash of the window took it;
/// 4. no commit in this repository deletes the file, other than the user's
///    own of (2): what a `merge --squash` or a `cherry-pick -n` stages looks
///    like the user's work ([`deleting_commits`]).
pub async fn judge_removals(
    probe: &GitProbe,
    co: &Checkout,
    window: Window<'_>,
    status: Option<&Status>,
    ids: &[String],
    absent: &HashSet<String>,
) -> Removals {
    match judge(probe, co, window, status, ids, absent).await {
        Ok(judged) => Removals::Judged(judged),
        Err(why) => Removals::Hold(why),
    }
}

async fn judge(
    probe: &GitProbe,
    co: &Checkout,
    window: Window<'_>,
    status: Option<&Status>,
    ids: &[String],
    absent: &HashSet<String>,
) -> Result<HashMap<String, Removal>, String> {
    let Window {
        since,
        check,
        old_stashes,
    } = window;
    let entries = &check.entries;
    let no_answer = |what: &str| format!("`git {what}` gave no answer");
    let busy = |what: &str| format!("a git operation is under way ({what} exists)");
    if let Some(what) = operation_in_progress(&co.git_dir) {
        return Err(busy(what));
    }
    let status = status.ok_or_else(|| no_answer("status"))?;
    if status.conflict {
        return Err("a memory file has an unresolved conflict".into());
    }
    let message = waiting_message(&co.git_dir);
    if let (Some(what), true) = (message, status.staged) {
        return Err(busy(what));
    }

    // The stashes made since the last scan, each as its commit, the commit
    // HEAD was at, the index and (`-u`) the untracked files. An older one
    // may hold a file too (`stash apply` keeps it), but the file was in the
    // working tree after it.
    let stashes = run_git(probe, co, &["stash", "list", "--format=%H %P"])
        .await
        .ok_or_else(|| no_answer("stash list"))?;
    let stashes: Vec<Vec<String>> = String::from_utf8_lossy(&stashes)
        .lines()
        .map(|l| l.split(' ').map(str::to_string).collect::<Vec<_>>())
        .filter(|s| !old_stashes.is_some_and(|old| old.contains(&s[0])))
        .collect();
    let start = since
        .and_then(|s| ReflogEntry::parse(s.split_once('\t')?.1))
        .map(|e| e.new);
    let mut commits: Vec<String> = entries
        .iter()
        .flat_map(|e| [&e.old, &e.new])
        .chain(&start)
        .filter(|o| !is_null_oid(o))
        .cloned()
        .collect();
    commits.sort_unstable();
    commits.dedup();
    let mut revs = commits.clone();
    revs.push("HEAD".into());
    revs.extend(stashes.iter().flatten().cloned());
    revs.sort_unstable();
    revs.dedup();
    let (trees, head) = trees_at(probe, co, &revs)
        .await
        .ok_or_else(|| no_answer("cat-file"))?;
    let stashes: Vec<Stash> = stashes
        .iter()
        .map(|s| {
            let ids_at = |i: usize| {
                let ids = s.get(i).and_then(|oid| trees.get(oid)).cloned();
                ids.flatten().unwrap_or_default()
            };
            let base = ids_at(1);
            let tracked = [ids_at(0), ids_at(2)].into_iter().flatten();
            Stash {
                base: s.get(1).cloned().unwrap_or_default(),
                took: tracked
                    .filter(|id| !base.contains(id))
                    .chain(ids_at(3))
                    .collect(),
            }
        })
        .collect();
    let in_head = trees.get("HEAD").cloned().flatten().unwrap_or_default();
    let whole = check.moved.is_some() && is_whole(since, entries, head.as_deref());
    // HEAD's commit when nothing moved it is in no entry.
    let was_at = |oid: &str| {
        entries.iter().any(|e| e.old == oid || e.new == oid) || head.as_deref() == Some(oid)
    };
    let holds = |oid: &str, id: &str| -> Option<bool> {
        if is_null_oid(oid) {
            return Some(false);
        }
        trees.get(oid)?.as_ref().map(|ids| ids.contains(id))
    };

    // What git ignores and no commit holds it never takes. When a commit
    // does hold it, git writes over it without a word, and takes it out
    // again (`cherry-pick --abort`). The answer is about now, so it counts
    // only when no ignore file changed.
    let loose: Vec<&String> = ids
        .iter()
        .chain(absent)
        .filter(|id| !status.tracked.contains(*id) && !in_head.contains(*id))
        .collect();
    let mut ignored = HashSet::new();
    let mut same_rules = false;
    if !loose.is_empty() && (!whole || entries.iter().any(|e| !e.is_own_commit())) {
        ignored = ignored_ids(probe, co, &loose)
            .await
            .ok_or_else(|| no_answer("check-ignore"))?;
        same_rules = one_set_of_ignore_files(probe, co, &commits)
            .await
            .ok_or_else(|| no_answer("cat-file"))?;
    }
    // With no whole reflog, nothing says what HEAD did since the last scan:
    // any commit of any branch may have been checked away.
    let mut history = None;
    let mut tips = None;
    if check.position.is_none() {
        let known = memory_ids_in_history(probe, co).await;
        history = Some(known.ok_or_else(|| no_answer("log"))?);
        tips = ids_at_every_tip(probe, co).await;
    } else if !ignored.is_empty() {
        // Not held when git gives no answer: that would be for good where
        // the history is too long.
        history = memory_ids_in_history(probe, co).await;
    }
    let never_committed = |id: &str| history.as_ref().is_some_and(|h| !h.contains(id));
    let empty_repository = check.position.is_none()
        && head.is_none()
        && history.as_ref().is_some_and(HashSet::is_empty);

    let mut judged: HashMap<String, Removal> = HashMap::new();
    // Those that say the user did it, with the commits that may.
    let mut claims: Vec<(&String, HashSet<String>)> = Vec::new();
    for id in ids.iter().chain(absent) {
        let tracked = status.tracked.contains(id);
        let by_index = if status.removal_staged.contains(id) {
            Removal::Staged
        } else {
            Removal::ByHand
        };
        if message.is_some() && in_head.contains(id) {
            judged.insert(id.clone(), Removal::Wait);
            continue;
        }
        // In HEAD, missing, and clean: a sparse checkout (or the user told
        // git not to look).
        if in_head.contains(id) && !tracked {
            judged.insert(id.clone(), Removal::Git);
            continue;
        }
        let untouchable = same_rules && ignored.contains(id) && never_committed(id);
        let stashed = stashes.iter().any(|s| s.took.contains(id));
        let took = |oid: &str| stashes.iter().any(|s| s.base == oid && s.took.contains(id));
        let story = whole
            .then(|| {
                let here = !absent.contains(id);
                replay(entries, here, untouchable, |oid| holds(oid, id), took)
            })
            .flatten();
        let Some(Replay {
            mut fate,
            commits: own,
            held,
        }) = story
        else {
            let held = commits.iter().any(|oid| holds(oid, id) == Some(true));
            let verdict = if tracked && tips.as_ref().is_some_and(|t| t.contains(id)) && !stashed {
                // No reflog, but every commit HEAD can have been at has the
                // file: none was checked out that takes it away.
                claims.push((id, HashSet::new()));
                by_index
            } else if tracked {
                Removal::Unclear
            } else if held || stashed {
                Removal::Git
            } else if empty_repository || untouchable {
                Removal::ByHand
            } else {
                Removal::Unclear
            };
            judged.insert(id.clone(), verdict);
            continue;
        };
        // A stash at a commit HEAD was not seen at, or at the one it still
        // is at with no entry since.
        if stashes
            .iter()
            .any(|s| s.took.contains(id) && (entries.is_empty() || !was_at(&s.base)))
        {
            fate = Fate::Git;
        }
        let verdict = match fate {
            Fate::Here | Fate::Undone if tracked => Some(by_index),
            Fate::Here => Some(Removal::ByHand),
            Fate::User if !tracked => Some(Removal::Committed),
            // The rebase wrote over the file only when git ignored it.
            Fate::Replayed if !tracked && same_rules && !ignored.contains(id) => {
                Some(Removal::Committed)
            }
            _ => None,
        };
        let verdict = match verdict {
            Some(verdict) => {
                // One git never held needs no more: no commit is about it.
                if tracked || verdict == Removal::Committed {
                    claims.push((id, own));
                }
                verdict
            }
            None if !tracked && (held || stashed) => Removal::Git,
            None => Removal::Unclear,
        };
        judged.insert(id.clone(), verdict);
    }

    if !claims.is_empty() {
        // Of the whole history: a deletion that was undone long ago can come
        // back from a stash. Where that takes git too long, since the last
        // scan.
        let mut deleting = deleting_commits(probe, co, None).await;
        if let (None, true, Some(start)) = (&deleting, whole, &start) {
            deleting = deleting_commits(probe, co, Some(start)).await;
        }
        let deleting = deleting.ok_or_else(|| no_answer("log"))?;
        for (id, own) in claims {
            if deleting.get(id).is_some_and(|by| !by.is_subset(&own)) {
                judged.insert(id.clone(), Removal::Unclear);
            }
        }
    }

    // Everything above read git at several moments.
    if let Some(what) = operation_in_progress(&co.git_dir) {
        return Err(busy(what));
    }
    if let (None, Some(what)) = (message, waiting_message(&co.git_dir)) {
        return Err(busy(what));
    }
    if reflog_check(&co.git_dir, None).position != check.position {
        return Err("HEAD moved while git was asked".into());
    }
    Ok(judged)
}

/// The commits that delete each memory file, of all that this repository's
/// refs, reflogs and last fetch reach and `not` does not. A commit that
/// deletes one file of a memory and adds another (a new title) deletes
/// nothing. `None` when git cannot answer.
async fn deleting_commits(
    probe: &GitProbe,
    co: &Checkout,
    not: Option<&str>,
) -> Option<HashMap<String, HashSet<String>>> {
    let fetched = std::fs::read(co.git_dir.join("FETCH_HEAD")).unwrap_or_default();
    // On stdin: a fetch of thousands of branches does not fit on a command
    // line.
    let fetched: String = String::from_utf8_lossy(&fetched)
        .lines()
        .filter_map(|l| l.split('\t').next())
        .filter(|o| o.len() >= 40 && o.bytes().all(|b| b.is_ascii_hexdigit()))
        .flat_map(|oid| [oid, "\n"])
        .collect();
    let mut args = vec![
        "log",
        "-z",
        "--no-renames",
        "--full-history",
        "--diff-filter=AD",
        "--name-status",
        "--format=%x01%H %s",
        "--ignore-missing",
        "--exclude=refs/stash",
        "--all",
        "--reflog",
        "--stdin",
    ];
    if let Some(not) = not.filter(|s| !is_null_oid(s)) {
        args.extend(["--not", not]);
    }
    args.extend(["--", co.rel]);
    let (code, out) = run_git_with(probe, co, &args, fetched.into_bytes()).await?;
    if code != 0 {
        return None;
    }
    let out = String::from_utf8_lossy(&out);

    let mut deleting: HashMap<String, HashSet<String>> = HashMap::new();
    let mut fields = out.split('\0').map(|f| f.trim_start_matches('\n'));
    let mut commit = None;
    let (mut added, mut deleted) = (HashSet::new(), HashSet::new());
    loop {
        let field = fields.next();
        let header = field.map(|f| f.strip_prefix('\x01'));
        if !matches!(header, Some(None)) {
            if let Some(commit) = commit.take() {
                for id in deleted.difference(&added) {
                    let by: &mut HashSet<String> = deleting.entry(String::clone(id)).or_default();
                    by.insert(String::clone(&commit));
                }
            }
            added.clear();
            deleted.clear();
        }
        match (field, header) {
            (None, _) => return Some(deleting),
            (_, Some(Some(header))) => {
                // The index a stash saved, which `--reflog` reaches.
                let (oid, subject) = header.split_once(' ').unwrap_or((header, ""));
                commit = (!subject.starts_with("index on ")).then(|| oid.to_string());
            }
            (Some(status @ ("A" | "D")), _) => {
                if let Some(id) = fields.next().and_then(memory_id_of) {
                    match status {
                        "A" => added.insert(id),
                        _ => deleted.insert(id),
                    };
                }
            }
            _ => {}
        }
    }
}

/// The memory ids that HEAD, every branch, tag and remote branch, and
/// `ORIG_HEAD` (where a reset came from) all hold.
async fn ids_at_every_tip(probe: &GitProbe, co: &Checkout) -> Option<HashSet<String>> {
    let refs = [
        "for-each-ref",
        "--format=%(objectname)",
        "refs/heads",
        "refs/remotes",
        "refs/tags",
    ];
    let refs = run_git(probe, co, &refs).await?;
    let mut tips: Vec<String> = String::from_utf8_lossy(&refs)
        .lines()
        .map(str::to_string)
        .collect();
    tips.push("HEAD".into());
    if co.git_dir.join("ORIG_HEAD").exists() {
        tips.push("ORIG_HEAD".into());
    }
    let (trees, _) = trees_at(probe, co, &tips).await?;
    let mut all: Option<HashSet<String>> = None;
    for ids in trees.into_values() {
        let ids = ids?;
        all = Some(match all {
            None => ids,
            Some(all) => all.intersection(&ids).cloned().collect(),
        });
    }
    all
}

/// Whether the `.gitignore` files that apply to the memories are the same in
/// all of `commits`, and here as in HEAD.
async fn one_set_of_ignore_files(
    probe: &GitProbe,
    co: &Checkout,
    commits: &[String],
) -> Option<bool> {
    let base = std::fs::canonicalize(&co.base).ok()?;
    let above = base.ancestors().position(|d| git_dir_at(d).is_some())?;
    let mut dirs: Vec<String> = (1..=above).map(|n| "../".repeat(n)).collect();
    dirs.push("./".into());
    dirs.extend(Path::new(co.rel).ancestors().filter_map(|d| {
        let d = d.to_str().filter(|d| !d.is_empty())?;
        Some(format!("./{d}/"))
    }));
    let ask: String = commits
        .iter()
        .flat_map(|c| dirs.iter().map(move |d| format!("{c}:{d}.gitignore\n")))
        .collect();
    let (code, out) =
        run_git_with(probe, co, &["cat-file", "--batch-check"], ask.into_bytes()).await?;
    let out = String::from_utf8(out).ok()?;
    let blobs: Vec<Option<&str>> = out
        .lines()
        .map(|l| (!l.ends_with(" missing")).then_some(l))
        .collect();
    if code != 0 || blobs.len() != commits.len() * dirs.len() {
        return None;
    }
    let mut sets = blobs.chunks(dirs.len());
    let first = sets.next();
    if !sets.all(|s| Some(s) == first) {
        return Some(false);
    }
    let files: Vec<String> = dirs.iter().map(|d| format!("{d}.gitignore")).collect();
    let mut args = vec!["status", "--porcelain", "-z", "--untracked-files=all", "--"];
    args.extend(files.iter().map(String::as_str));
    Some(run_git(probe, co, &args).await?.is_empty())
}

/// Which of `ids` git would ignore as a file in the memories directory.
async fn ignored_ids(probe: &GitProbe, co: &Checkout, ids: &[&String]) -> Option<HashSet<String>> {
    let ask: String = ids
        .iter()
        .map(|id| format!("{}/{id}.md\0", co.rel))
        .collect();
    let args = ["check-ignore", "-z", "--stdin"];
    let (code, out) = run_git_with(probe, co, &args, ask.into_bytes()).await?;
    // 1: none of them is ignored.
    if code > 1 {
        return None;
    }
    let out = String::from_utf8_lossy(&out);
    Some(
        ids.iter()
            .filter(|id| out.split('\0').any(|p| p == format!("{}/{id}.md", co.rel)))
            .map(|id| id.to_string())
            .collect(),
    )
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
        let st = parse_status(out, ".engramdb/memories");
        let ids = &st.unclean;
        for stem in ["aaaa-x", "bbbb-y", "cccc-z", "dddd-w", "eeee-v"] {
            assert!(
                ids.contains(memory_file::extract_id_from_stem(stem)),
                "{stem}: {ids:?}"
            );
        }
        assert_eq!(st.tracked.len(), 3, "{st:?}");
        assert!(!st.conflict && !st.outside);
        assert!(st.is_git_content("another"));

        for whole in [
            "! .engramdb/\0",
            "! .engramdb/memories/\0",
            "? .engramdb/\0",
            // The project is a subdirectory of the repository.
            "! sub/project/.engramdb/\0",
            "! sub/\0",
        ] {
            let st = parse_status(whole.as_bytes(), ".engramdb/memories");
            assert!(!st.is_git_content("another"), "{whole}");
        }
        for part in [
            "! .engramdb/memories/old/\0",
            "! sub/.engramdb/memories/old/\0",
        ] {
            let st = parse_status(part.as_bytes(), ".engramdb/memories");
            assert!(st.is_git_content("another"), "{part}");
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
        assert_eq!(first.entries.len(), 1, "no position: the whole reflog");
        let mut text = std::fs::read_to_string(logs.join("HEAD")).unwrap();
        text.push_str(&line('a', "commit: y"));
        std::fs::write(logs.join("HEAD"), &text).unwrap();
        let second = reflog_check(tmp.path(), first.position.as_deref());
        assert_eq!(second.moved, Some(false));
        assert_eq!(second.entries[0].old, "a".repeat(40));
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
        assert_eq!(after.entries[0].old, "e".repeat(40));
    }
}
