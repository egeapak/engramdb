//! What a handoff records from git (its Current State), and the drift
//! checks `handoff load` runs against it.
//!
//! Every call runs `git -C <dir>` with every `GIT_*` variable removed (a hook
//! started inside `git commit` inherits `GIT_DIR`, and an inherited
//! `GIT_CONFIG_*` could make `git status` run a command), no
//! optional locks, no stdin and a 2 s limit per call (a probe makes several). Any failure is "unknown"
//! (`None`), never an error: a handoff saved outside a repository simply has
//! no branch.

use std::path::Path;
use std::time::Duration;

use serde::{Deserialize, Serialize};

const GIT_TIMEOUT: Duration = Duration::from_secs(2);

/// The git state a save records.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitState {
    pub branch: Option<String>,
    pub base_branch: Option<String>,
    pub head: Option<String>,
    /// `clean`, `staged` or `uncommitted`.
    pub status: Option<String>,
    pub commits_since_base: Option<u32>,
}

/// Run git in `dir`; `Some(stdout)` on success.
pub async fn git(dir: &Path, args: &[&str]) -> Option<String> {
    let mut cmd = tokio::process::Command::new("git");
    cmd.arg("-C")
        .arg(dir)
        .args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true);
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("GIT_") {
            cmd.env_remove(&key);
        }
    }
    cmd.env("GIT_OPTIONAL_LOCKS", "0")
        .env("GIT_TERMINAL_PROMPT", "0");
    match tokio::time::timeout(GIT_TIMEOUT, cmd.output()).await {
        // Only the end is trimmed: a porcelain line starts with a
        // meaningful space.
        Ok(Ok(out)) if out.status.success() => {
            Some(String::from_utf8_lossy(&out.stdout).trim_end().to_string())
        }
        _ => None,
    }
}

/// The current branch, `None` when detached or outside a repository.
pub async fn current_branch(dir: &Path) -> Option<String> {
    git(dir, &["symbolic-ref", "--quiet", "--short", "HEAD"])
        .await
        .filter(|b| !b.is_empty())
}

/// The current branch, read from the `HEAD` file of the repository that
/// holds `dir` (its own `.git` directory, or the one a worktree's `.git`
/// file points to). No `git` process: the hooks call this on every session
/// start. `None` when detached, outside a repository, or unreadable.
pub fn branch_from_head(dir: &Path) -> Option<String> {
    let mut at = Some(dir);
    while let Some(d) = at {
        let dot_git = d.join(".git");
        if let Ok(meta) = std::fs::symlink_metadata(&dot_git) {
            let git_dir = if meta.is_dir() {
                dot_git
            } else {
                let text = read_small(&dot_git)?;
                let target = text.trim().strip_prefix("gitdir:")?.trim().to_string();
                let target = Path::new(&target);
                if target.is_absolute() {
                    target.to_path_buf()
                } else {
                    d.join(target)
                }
            };
            let head = read_small(&git_dir.join("HEAD"))?;
            return head
                .trim()
                .strip_prefix("ref: refs/heads/")
                .map(str::to_string)
                .filter(|b| !b.is_empty());
        }
        at = d.parent();
    }
    None
}

/// A small file's text: at most 4 KiB, never through a symlink, never a FIFO.
fn read_small(path: &Path) -> Option<String> {
    use std::io::Read as _;
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        // A planted symlink or FIFO at `.git` or `HEAD` must not make a hook
        // read another file or wait forever.
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = opts.open(path).ok()?;
    if !file.metadata().ok()?.is_file() {
        return None;
    }
    let mut text = String::new();
    file.take(4096).read_to_string(&mut text).ok()?;
    Some(text)
}

/// The full id of HEAD.
pub async fn head(dir: &Path) -> Option<String> {
    git(dir, &["rev-parse", "--verify", "--quiet", "HEAD"])
        .await
        .filter(|h| !h.is_empty())
}

/// `clean`, `staged` (something in the index) or `uncommitted` (only
/// working-tree changes or untracked files).
pub async fn status(dir: &Path) -> Option<String> {
    let out = git(dir, &["status", "--porcelain"]).await?;
    if out.is_empty() {
        return Some("clean".into());
    }
    let staged = out
        .lines()
        .any(|l| !matches!(l.as_bytes().first(), Some(b' ' | b'?') | None));
    Some(if staged { "staged" } else { "uncommitted" }.into())
}

/// The branch this one is likely to merge into: the remote's default
/// branch, else a local `main` or `master`. Returns the name to show and the
/// ref to count commits against (`origin/main` when the remote names it, so
/// a clone with no local `main`, or a stale one, still counts right).
pub async fn base_branch(dir: &Path, branch: Option<&str>) -> Option<(String, String)> {
    let (name, rev) = match git(
        dir,
        &[
            "symbolic-ref",
            "--quiet",
            "--short",
            "refs/remotes/origin/HEAD",
        ],
    )
    .await
    {
        Some(r) if !r.is_empty() => (r.strip_prefix("origin/").unwrap_or(&r).to_string(), r),
        _ => {
            let mut found = None;
            for b in ["main", "master"] {
                let r = format!("refs/heads/{b}");
                if git(dir, &["show-ref", "--verify", "--quiet", &r])
                    .await
                    .is_some()
                {
                    found = Some((b.to_string(), r));
                    break;
                }
            }
            found?
        }
    };
    (Some(name.as_str()) != branch).then_some((name, rev))
}

/// Commits on HEAD that `since` (a commit or ref) does not have. A `since`
/// that starts with `-` is refused rather than passed as a flag.
pub async fn commits_since(dir: &Path, since: &str) -> Option<u32> {
    if since.is_empty() || since.starts_with('-') {
        return None;
    }
    let range = format!("{since}..HEAD");
    // The trailing `--` keeps a ref that is also a file name unambiguous.
    git(dir, &["rev-list", "--count", &range, "--"])
        .await?
        .parse()
        .ok()
}

/// The whole Current State for `dir`.
pub async fn probe(dir: &Path) -> GitState {
    let Some(head) = head(dir).await else {
        // Not a repository, or one with no commit: the branch may still be
        // known (an unborn branch).
        return GitState {
            branch: current_branch(dir).await,
            ..Default::default()
        };
    };
    let branch = current_branch(dir).await;
    let base = base_branch(dir, branch.as_deref()).await;
    let commits_since_base = match &base {
        Some((_, rev)) => commits_since(dir, rev).await,
        None => None,
    };
    GitState {
        branch,
        base_branch: base.map(|(name, _)| name),
        head: Some(head),
        status: status(dir).await,
        commits_since_base,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(dir: &Path, args: &[&str]) {
        let ok = std::process::Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .env("GIT_AUTHOR_NAME", "t")
            .env("GIT_AUTHOR_EMAIL", "t@example.com")
            .env("GIT_COMMITTER_NAME", "t")
            .env("GIT_COMMITTER_EMAIL", "t@example.com")
            .env_remove("GIT_DIR")
            .env_remove("GIT_INDEX_FILE")
            .status()
            .unwrap()
            .success();
        assert!(ok, "git {args:?}");
    }

    #[test]
    fn the_branch_is_read_from_head_without_git() {
        let dir = tempfile::TempDir::new().unwrap();
        let d = dir.path().join("repo");
        std::fs::create_dir(&d).unwrap();
        assert_eq!(branch_from_head(&d), None);
        run(&d, &["init", "-q", "-b", "master"]);
        run(&d, &["commit", "-q", "--allow-empty", "-m", "a"]);
        assert_eq!(branch_from_head(&d).as_deref(), Some("master"));
        let sub = d.join("src/deep");
        std::fs::create_dir_all(&sub).unwrap();
        assert_eq!(branch_from_head(&sub).as_deref(), Some("master"));
        // A worktree's `.git` is a file pointing at its own HEAD.
        let wt = dir.path().join("wt");
        run(
            &d,
            &["worktree", "add", "-q", "-b", "side", wt.to_str().unwrap()],
        );
        assert_eq!(branch_from_head(&wt).as_deref(), Some("side"));
        // Detached: no branch.
        run(&d, &["checkout", "-q", "--detach"]);
        assert_eq!(branch_from_head(&d), None);
    }

    /// A repository on `master` with one commit, then a `feat` branch with
    /// two more and a staged file.
    #[tokio::test]
    async fn the_current_state_is_read_from_git() {
        let dir = tempfile::TempDir::new().unwrap();
        let d = dir.path();
        assert_eq!(probe(d).await, GitState::default());
        run(d, &["init", "-q", "-b", "master"]);
        run(d, &["commit", "-q", "--allow-empty", "-m", "a"]);
        run(d, &["checkout", "-q", "-b", "feat"]);
        run(d, &["commit", "-q", "--allow-empty", "-m", "b"]);
        run(d, &["commit", "-q", "--allow-empty", "-m", "c"]);
        let s = probe(d).await;
        assert_eq!(s.branch.as_deref(), Some("feat"));
        assert_eq!(s.base_branch.as_deref(), Some("master"));
        assert_eq!(s.commits_since_base, Some(2));
        assert_eq!(s.status.as_deref(), Some("clean"));
        assert_eq!(s.head.as_ref().map(String::len), Some(40));
        std::fs::write(d.join("x"), "x").unwrap();
        assert_eq!(status(d).await.as_deref(), Some("uncommitted"));
        run(d, &["add", "x"]);
        assert_eq!(status(d).await.as_deref(), Some("staged"));
        // A tracked file changed only in the working tree: porcelain prints
        // " M x", whose leading space must survive.
        run(d, &["commit", "-q", "-m", "x"]);
        std::fs::write(d.join("x"), "y").unwrap();
        assert_eq!(status(d).await.as_deref(), Some("uncommitted"));
        run(d, &["checkout", "-q", "--", "x"]);
        // On the base branch itself there is no base.
        run(d, &["checkout", "-q", "master"]);
        assert_eq!(probe(d).await.base_branch, None);
        assert_eq!(commits_since(d, "feat").await, Some(0));
        assert_eq!(commits_since(d, "-bad").await, None);
    }
}
