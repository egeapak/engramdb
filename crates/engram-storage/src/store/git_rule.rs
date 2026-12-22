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
    /// or empty one included, is git (or a tool) moving HEAD.
    fn is_own_commit(&self) -> bool {
        ["commit:", "commit (amend):", "commit (initial):"]
            .iter()
            .any(|m| self.message.starts_with(m))
    }

    /// Whether git wrote the new commit's files into the working tree. A
    /// `reset` may not have (`--soft`, `--mixed`).
    fn writes_files(&self) -> bool {
        is_head_move(&self.message) && !self.message.starts_with("reset:")
    }

    /// `rebase (start): …`, `pull --rebase origin main (finish): …`: the
    /// step a rebase entry names.
    fn has_step(&self, step: &str) -> bool {
        self.message
            .split_once(':')
            .is_some_and(|(action, _)| action.ends_with(step))
    }
}

/// `entries` with every finished rebase as one entry, from where it started
/// to where it ended. A rebase first checks the upstream out and then
/// replays the user's commits, so step by step a file the user's own commit
/// removed comes back and is removed again, by git.
fn collapse_rebases(entries: &[ReflogEntry]) -> Vec<ReflogEntry> {
    let mut out: Vec<ReflogEntry> = Vec::new();
    let mut i = 0;
    while i < entries.len() {
        let e = &entries[i];
        let end = e
            .has_step("(start)")
            .then(|| {
                entries[i..]
                    .iter()
                    .position(|e| e.has_step("(finish)") || e.has_step("(abort)"))
            })
            .flatten();
        match end {
            Some(n) => {
                out.push(ReflogEntry {
                    old: e.old.clone(),
                    new: entries[i + n].new.clone(),
                    message: entries[i + n].message.clone(),
                });
                i += n + 1;
            }
            None => {
                out.push(e.clone());
                i += 1;
            }
        }
    }
    out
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

/// The commits of the stashes there are now, from the stash's reflog: read
/// on every scan, so without running git. Empty when there is none, or no
/// file that lists them (a reftable repository): every stash then counts as
/// made since the last scan.
pub fn stash_commits(git_dir: &Path) -> HashSet<String> {
    // A worktree shares the stash with its main checkout.
    let common = match std::fs::read_to_string(git_dir.join("commondir")) {
        Ok(text) => git_dir.join(text.trim()),
        Err(_) => git_dir.to_path_buf(),
    };
    let log = std::fs::read(common.join("logs").join("refs").join("stash"));
    parse_entries(&log.unwrap_or_default())
        .into_iter()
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

impl Stash {
    /// Whether it was made before the entry `at` of `entries`: HEAD was at
    /// its base by then and not again after. A base that is in none of them
    /// answers no.
    fn is_before(&self, entries: &[ReflogEntry], at: usize) -> bool {
        entries[..=at].iter().any(|e| e.old == self.base)
            && !entries[at..].iter().any(|e| e.new == self.base)
    }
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
/// and no reflog entry accounts for yet. `merge --squash` is apart
/// ([`squash_message`]).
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

/// Whether a `merge --squash` left its message. The merge is under way only
/// while the index holds what it staged: a `git restore` undoes it and leaves the
/// message behind for good.
fn squash_message(git_dir: &Path) -> bool {
    std::fs::symlink_metadata(git_dir.join("SQUASH_MSG")).is_ok()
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
/// A file goes out of the working tree through git in more ways than HEAD
/// moving, so the evidence is: the files every commit in the new reflog
/// entries holds (a memory committed and checked away in one window is in
/// none of its ends), the files each new stash took, HEAD as it is now (`git
/// switch --orphan` empties the tree and writes no reflog entry), and what
/// the index still lists.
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
    let no_answer = |what: &str| format!("`git {what}` gave no answer");
    let busy = |what: &str| format!("a git operation is under way ({what} exists)");
    if let Some(what) = operation_in_progress(&co.git_dir) {
        return Err(busy(what));
    }
    let status = status.ok_or_else(|| no_answer("status"))?;
    if status.conflict {
        return Err("a memory file has an unresolved conflict".into());
    }
    let squash = squash_message(&co.git_dir);
    if squash && status.staged {
        return Err(busy("SQUASH_MSG"));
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
    let mut revs: Vec<String> = vec!["HEAD".into()];
    revs.extend(stashes.iter().flatten().cloned());
    for e in &check.entries {
        revs.extend(
            [&e.old, &e.new]
                .into_iter()
                .filter(|o| !is_null_oid(o))
                .cloned(),
        );
    }
    revs.sort_unstable();
    revs.dedup();
    let (mut trees, head) = trees_at(probe, co, &revs)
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

    // Where HEAD went since the last scan. A HEAD that is not where the
    // reflog ends was moved without an entry.
    let mut entries = collapse_rebases(&check.entries);
    let last = entries.last().map(|e| e.new.clone()).or_else(|| {
        let (_, line) = since?.split_once('\t')?;
        ReflogEntry::parse(line).map(|e| e.new)
    });
    let known = check.moved.is_some() && (last.is_some() || head.is_some());
    if let (true, Some(last)) = (known, last) {
        if head.as_deref() != Some(last.as_str()) && !(head.is_none() && is_null_oid(&last)) {
            let new = head.clone().unwrap_or_else(|| "0".repeat(last.len()));
            for (rev, ids) in trees_at(probe, co, std::slice::from_ref(&last))
                .await
                .ok_or_else(|| no_answer("cat-file"))?
                .0
            {
                trees.insert(rev, ids);
            }
            trees.insert(new.clone(), Some(in_head.clone()));
            entries.push(ReflogEntry {
                old: last,
                new,
                message: String::new(),
            });
        }
    }
    let holds = |oid: &str, id: &str| -> Option<bool> {
        if is_null_oid(oid) {
            return Some(false);
        }
        trees.get(oid)?.as_ref().map(|ids| ids.contains(id))
    };

    let mut judged: HashMap<String, Removal> = HashMap::new();
    // Files no commit of the window and no stash holds.
    let mut unheld: Vec<&String> = Vec::new();
    // Files git took out after a commit of the user removed them too.
    let mut removed_before: Vec<(&String, String)> = Vec::new();
    'ids: for id in ids.iter().chain(absent) {
        let by_user = committed_removal(&entries, !absent.contains(id), |oid| holds(oid, id));
        if status.tracked.contains(id) {
            // Still in HEAD or the index, so git did not take it, unless
            // HEAD came to hold it by a reset that writes no files.
            let came = entries
                .iter()
                .rev()
                .find(|e| holds(&e.new, id) != Some(true) || holds(&e.old, id) != Some(true));
            let without_files = in_head.contains(id)
                && came.is_some_and(|e| {
                    holds(&e.new, id) == Some(true) && !e.writes_files() && !e.is_own_commit()
                });
            let verdict = if without_files {
                Removal::Unclear
            } else if status.removal_staged.contains(id) {
                Removal::Staged
            } else {
                Removal::ByHand
            };
            judged.insert(id.clone(), verdict);
            continue;
        }
        // In HEAD, missing, and clean: a sparse checkout (or the user told
        // git not to look).
        // A stash that took it wins, unless the user removed the file in a
        // commit made after it (it was applied, and committed, before).
        let stashed = stashes.iter().any(|s| {
            s.took.contains(id)
                && !by_user
                    .as_ref()
                    .is_some_and(|r| s.is_before(&entries, r.entry))
        });
        if in_head.contains(id) || stashed {
            judged.insert(id.clone(), Removal::Git);
            continue;
        }
        // The last entry that took it out of HEAD.
        let mut gone_commit = false;
        for e in entries.iter().rev() {
            match (holds(&e.old, id), holds(&e.new, id)) {
                (Some(true), Some(false)) if e.is_own_commit() => {
                    // Without a file here the commit is no sign of what the
                    // user wanted (a `reset --soft` onto a branch that has
                    // the memory, then a commit).
                    let verdict = match by_user {
                        Some(_) => Removal::Committed,
                        None => Removal::Unclear,
                    };
                    judged.insert(id.clone(), verdict);
                    continue 'ids;
                }
                (Some(true), _) | (_, Some(true)) => {
                    judged.insert(id.clone(), Removal::Git);
                    if let Some(r) = by_user {
                        removed_before.push((id, r.tip));
                    }
                    continue 'ids;
                }
                (None, _) | (_, None) => gone_commit = true,
                _ => {}
            }
        }
        if gone_commit {
            judged.insert(id.clone(), Removal::Unclear);
        } else if !absent.contains(id) {
            unheld.push(id);
        }
    }

    // The user committed the removal, went to a branch that has the file and
    // came back (or merged): HEAD lacks it because of their commit.
    let mut in_history: HashMap<String, bool> = HashMap::new();
    for (id, tip) in removed_before {
        let yes = match in_history.get(&tip) {
            Some(yes) => *yes,
            None => {
                let args = ["merge-base", "--is-ancestor", &tip, "HEAD"];
                let (code, _) = run_git_with(probe, co, &args, Vec::new())
                    .await
                    .ok_or_else(|| no_answer("merge-base"))?;
                in_history.insert(tip, code == 0);
                code == 0
            }
        };
        if yes {
            judged.insert(id.clone(), Removal::Committed);
        }
    }

    // Git never held these in the window. It still removes such a file when
    // it was staged (`reset --hard`, `checkout -f`) or stashed (and the
    // stash dropped since), but never one it ignores.
    let may_remove = entries
        .iter()
        .any(|e| e.message.starts_with("reset:") || (!e.is_own_commit() && e.old != e.new));
    if !unheld.is_empty() && (may_remove || !known) {
        let ignored = ignored_ids(probe, co, &unheld)
            .await
            .ok_or_else(|| no_answer("check-ignore"))?;
        // With no reflog, nothing says what HEAD did since the last scan:
        // any commit of any branch may have been checked away.
        let history = if known {
            HashSet::new()
        } else {
            memory_ids_in_history(probe, co)
                .await
                .ok_or_else(|| no_answer("log"))?
        };
        let empty_repository = !known && head.is_none() && history.is_empty();
        for id in unheld {
            let by_hand =
                empty_repository || (ignored.contains(id.as_str()) && !history.contains(id));
            let verdict = if by_hand {
                Removal::ByHand
            } else {
                Removal::Unclear
            };
            judged.insert(id.clone(), verdict);
        }
    } else {
        judged.extend(unheld.into_iter().map(|id| (id.clone(), Removal::ByHand)));
    }

    // Everything above read git at several moments.
    if let Some(what) = operation_in_progress(&co.git_dir) {
        return Err(busy(what));
    }
    if !squash && squash_message(&co.git_dir) {
        return Err(busy("SQUASH_MSG"));
    }
    if reflog_check(&co.git_dir, None).position != check.position {
        return Err("HEAD moved while git was asked".into());
    }
    Ok(judged)
}

/// A removal the user committed.
struct CommittedRemoval {
    /// The reflog entry that is the commit.
    entry: usize,
    /// The tip of that work, after the user's later commits and rebases.
    tip: String,
}

/// The commit in which the user removed a file, when nothing but a checkout
/// of another branch brought it back since. `here` says whether the file was
/// in the working tree before the first entry, `holds` whether a commit has
/// it. A commit removes only a file that was here: HEAD can also come to
/// hold one by a reset that wrote no files.
fn committed_removal(
    entries: &[ReflogEntry],
    mut here: bool,
    holds: impl Fn(&str) -> Option<bool>,
) -> Option<CommittedRemoval> {
    let mut removal: Option<CommittedRemoval> = None;
    let mut on_tip = false;
    // The user removed it, and it did not come back.
    let mut by_user = false;
    for (entry, e) in entries.iter().enumerate() {
        let (had, has) = (holds(&e.old)?, holds(&e.new)?);
        match (had, has) {
            (true, false) => {
                by_user = e.is_own_commit() && (here || by_user);
                here = false;
            }
            (false, true) if e.writes_files() || e.is_own_commit() => {
                here = true;
                by_user = false;
            }
            _ => {}
        }
        match (had, has) {
            (true, false) if by_user => {
                removal = Some(CommittedRemoval {
                    entry,
                    tip: e.new.clone(),
                });
                on_tip = true;
            }
            (false, true) if !e.message.starts_with("checkout:") => removal = None,
            (false, false) if on_tip && (e.is_own_commit() || e.has_step("(finish)")) => {
                if let Some(r) = &mut removal {
                    r.tip = e.new.clone();
                }
            }
            _ => on_tip = false,
        }
    }
    removal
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
