//! What a handoff records from git (its Current State), and the drift
//! checks `handoff load` runs against it.
//!
//! Every call runs `git -C <dir>` with the repository-selecting variables
//! removed (a hook started inside `git commit` inherits `GIT_DIR`), no
//! optional locks, no stdin and a 2 s limit. Any failure is "unknown"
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
        .env("GIT_OPTIONAL_LOCKS", "0")
        .env("GIT_TERMINAL_PROMPT", "0")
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
    match tokio::time::timeout(GIT_TIMEOUT, cmd.output()).await {
        Ok(Ok(out)) if out.status.success() => {
            Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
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
/// branch, else a local `main` or `master`.
pub async fn base_branch(dir: &Path, branch: Option<&str>) -> Option<String> {
    let base = match git(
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
        Some(r) if !r.is_empty() => r.strip_prefix("origin/").unwrap_or(&r).to_string(),
        _ => {
            let mut found = None;
            for b in ["main", "master"] {
                let r = format!("refs/heads/{b}");
                if git(dir, &["show-ref", "--verify", "--quiet", &r])
                    .await
                    .is_some()
                {
                    found = Some(b.to_string());
                    break;
                }
            }
            found?
        }
    };
    (Some(base.as_str()) != branch).then_some(base)
}

/// Commits on HEAD that `since` (a commit or branch) does not have.
pub async fn commits_since(dir: &Path, since: &str) -> Option<u32> {
    // `--end-of-options` keeps a name starting with `-` from being a flag.
    let range = format!("{since}..HEAD");
    git(dir, &["rev-list", "--count", "--end-of-options", &range])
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
    let base_branch = base_branch(dir, branch.as_deref()).await;
    let commits_since_base = match &base_branch {
        Some(b) => commits_since(dir, b).await,
        None => None,
    };
    GitState {
        branch,
        base_branch,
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
        // On the base branch itself there is no base.
        run(d, &["checkout", "-q", "master"]);
        assert_eq!(probe(d).await.base_branch, None);
        assert_eq!(commits_since(d, "feat").await, Some(0));
        assert_eq!(commits_since(d, "-bad").await, None);
    }
}
