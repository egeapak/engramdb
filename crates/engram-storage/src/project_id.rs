//! Project identity computation based on git remote or working directory.
//!
//! This module computes a stable, unique project identifier using:
//! 1. Git remote URL (if available) - preferred for consistency across clones
//! 2. Absolute directory path - fallback for non-git projects
//!
//! The algorithm:
//! - Normalize git remote URL (strip protocol, lowercase, remove .git)
//! - SHA-256 hash the normalized URL or path
//! - Take first 16 hex characters as project ID
//!
//! This ensures the same project has the same ID across different machines
//! (when using git) or stable IDs for local projects.

use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};

/// Compute a project ID from the project directory.
///
/// Algorithm:
/// 1. Try to read .git/config for remote "origin" URL
/// 2. Normalize URL: strip protocol, remove .git suffix, lowercase
/// 3. SHA-256 hash, take first 16 hex chars
/// 4. Fallback: SHA-256 of absolute cwd path, first 16 hex chars
///
/// A **hosted** project directory is the exception to step 4: see
/// [`hosted_project_id`]. Its id is its own directory name, so a project with
/// no checkout on this machine keeps the id it has everywhere else.
pub fn compute_project_id(project_dir: &Path) -> String {
    // Try git remote first
    if let Some(remote_url) = get_git_remote(project_dir) {
        let normalized = normalize_git_remote(&remote_url);
        return hash_string(&normalized);
    }

    // Fallback to absolute path
    let canonical = project_dir.canonicalize().ok();
    if let Some(id) = hosted_id(project_dir, canonical.as_deref()) {
        return id;
    }
    let abs_path = canonical.unwrap_or_else(|| project_dir.to_path_buf());
    let path_str = abs_path.to_string_lossy();
    hash_string(&path_str)
}

/// The directory under the global data dir that holds hosted projects.
pub const HOSTED_DIR_NAME: &str = "hosted";

/// Whether `s` is a project id exactly as [`compute_project_id`] writes one:
/// sixteen **lowercase** ASCII hex digits.
pub fn is_canonical_project_id(s: &str) -> bool {
    s.len() == 16 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// The id of a hosted project directory, or `None` when `project_dir` is not
/// one.
///
/// A hosted project is a project with no checkout on this machine (always so
/// on a server). Its store lives at `<global_data_dir>/hosted/<id>/`, and
/// the directory's name *is* its id, so the ~80 places that compute an id
/// from a directory (and `MemoryStore::open`) work for it unchanged.
///
/// `project_dir` is a hosted directory when its name is a canonical id
/// ([`is_canonical_project_id`]) and its parent directory is the data dir's
/// `hosted/` folder ([`crate::paths::hosted_dir`]). Either spelling counts:
///
/// - the **canonical** path's parent is the canonical `hosted/` folder (a
///   relative `--dir .`, a symlink into `hosted/`, `/tmp` → `/private/tmp`),
///   or
/// - the path **as given** ends in a canonical id, and its parent resolves to
///   the canonical `hosted/` folder. This covers a hosted directory that does
///   not exist yet (`MemoryStore::init` computes the id before it creates the
///   directory) and a `hosted/<id>` that is a symlink to a store elsewhere.
///
/// Folders are compared as canonical paths, never by spelling, so a `hosted/`
/// folder that is itself a symlink (to another volume) works. A
/// `hosted/<id>` directory anywhere else is an ordinary project. On a
/// case-insensitive file system the id must still be spelled in lowercase.
///
/// The name check is a string check on paths [`compute_project_id`] has
/// anyway, so an ordinary directory pays no extra system call. Only a path
/// whose last component is a canonical id resolves the data dir.
///
/// A hosted directory that is also a git checkout with an `origin` remote
/// gets its git id from [`compute_project_id`], as any checkout does.
pub fn hosted_project_id(project_dir: &Path) -> Option<String> {
    let canonical = project_dir.canonicalize().ok();
    hosted_id(project_dir, canonical.as_deref())
}

/// [`hosted_project_id`], given the path as spelled and its canonical form
/// when it has one.
fn hosted_id(spelled: &Path, canonical: Option<&Path>) -> Option<String> {
    fn id_name(p: &Path) -> Option<String> {
        p.file_name()
            .and_then(|n| n.to_str())
            .filter(|n| is_canonical_project_id(n))
            .map(str::to_string)
    }
    let canonical_id = canonical.and_then(id_name);
    let spelled_id = id_name(spelled);
    if canonical_id.is_none() && spelled_id.is_none() {
        // Every ordinary directory leaves here, with no system call.
        return None;
    }
    let hosted_root = crate::paths::hosted_dir().ok()?.canonicalize().ok()?;
    if let (Some(id), Some(path)) = (canonical_id, canonical) {
        // The parent of a canonical path is canonical.
        if path.parent() == Some(hosted_root.as_path()) {
            return Some(id);
        }
    }
    let id = spelled_id?;
    let parent = spelled.parent()?.canonicalize().ok()?;
    (parent == hosted_root).then_some(id)
}

/// A linked git worktree: where its main worktree is, and where git keeps
/// this worktree's private state (index, HEAD).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorktreeLink {
    /// The main worktree's project root (canonical).
    pub main_root: PathBuf,
    /// The per-worktree git directory, `<main>/.git/worktrees/<name>`.
    pub gitdir: PathBuf,
}

/// If `dir` is a linked git worktree, return the absolute path of the main
/// worktree's project root.
///
/// Detection rules:
/// - Main worktree: `dir/.git` is a directory → returns `None`.
/// - Non-git directory: `dir/.git` is missing → returns `None`.
/// - Linked worktree: `dir/.git` is a file containing `gitdir: <path>`.
///   Read `<path>/commondir`, resolve it relative to `<path>` to get the
///   main `.git` directory, and return the canonicalized parent of that
///   directory (the main worktree's project root).
/// - Malformed worktree files / unreadable commondir: returns `None`.
/// - A pointer git's own back-link does not confirm (`<gitdir>/gitdir` must
///   name this directory's `.git`, and the gitdir must sit in the main
///   repository's `worktrees/`): returns `None`, with a one-time warning. A
///   worktree moved by hand is in this state until `git worktree repair`.
pub fn detect_worktree_main(dir: &Path) -> Option<PathBuf> {
    detect_worktree(dir).map(|link| link.main_root)
}

/// [`detect_worktree_main`], also returning the per-worktree git directory.
pub fn detect_worktree(dir: &Path) -> Option<WorktreeLink> {
    let git_entry = dir.join(".git");
    let metadata = fs::symlink_metadata(&git_entry).ok()?;

    // Main worktree has a .git directory; nothing to do.
    if metadata.file_type().is_dir() {
        return None;
    }

    // Linked worktrees have a .git file with `gitdir: <path>` pointing at
    // the per-worktree subdir inside the main repo's .git dir.
    let content = fs::read_to_string(&git_entry).ok()?;
    let gitdir_line = content.lines().next()?.trim();
    let gitdir_raw = gitdir_line.strip_prefix("gitdir:")?.trim();
    if gitdir_raw.is_empty() {
        return None;
    }

    let worktree_gitdir = {
        let p = PathBuf::from(gitdir_raw);
        if p.is_absolute() {
            p
        } else {
            // Relative paths are resolved from the worktree root (where `.git` lives).
            dir.join(p)
        }
    };

    // The per-worktree gitdir contains a `commondir` file whose contents
    // (a path, usually relative to the gitdir) point at the main `.git` dir.
    let commondir_file = worktree_gitdir.join("commondir");
    let common_raw = fs::read_to_string(&commondir_file).ok()?;
    let common_trimmed = common_raw.trim();
    if common_trimmed.is_empty() {
        return None;
    }

    let main_git_dir = {
        let p = PathBuf::from(common_trimmed);
        if p.is_absolute() {
            p
        } else {
            worktree_gitdir.join(p)
        }
    };

    // Canonicalize *before* taking the parent so that `..` components (common
    // in the `commondir` file, e.g. "../..") are normalized. Without this,
    // `.parent()` on a literal path like `.../worktrees/wt/../..` only strips
    // the final `..`, landing one directory too deep.
    let main_git_dir = main_git_dir.canonicalize().ok()?;
    let main_root = main_git_dir.parent()?.to_path_buf();

    // Follow the pointer only when git's own records agree with it. `.git`
    // is file content anyone can write (an unpacked archive, a cloned
    // repository's subdirectory): without these two checks it could name any
    // directory on the machine as "the main worktree" and have this
    // directory's operations routed, and its stray store moved, there.
    if let Err(why) = verify_back_link(dir, &git_entry, &worktree_gitdir, &main_git_dir) {
        warn_unverified_once(dir, why);
        return None;
    }

    Some(WorktreeLink {
        main_root,
        gitdir: worktree_gitdir,
    })
}

/// The two facts git records for every linked worktree:
///
/// 1. `<gitdir>/gitdir` names this worktree's `.git` file (the back-link
///    `git worktree add` writes and `git worktree repair` rewrites), and
/// 2. the per-worktree gitdir sits directly in `<main .git>/worktrees/`.
fn verify_back_link(
    dir: &Path,
    git_entry: &Path,
    worktree_gitdir: &Path,
    main_git_dir: &Path,
) -> Result<(), &'static str> {
    let back_raw = fs::read_to_string(worktree_gitdir.join("gitdir"))
        .map_err(|_| "the git directory it names has no back-link file")?;
    let back_trimmed = back_raw.trim();
    if back_trimmed.is_empty() {
        return Err("the git directory it names has an empty back-link");
    }
    let back = {
        let p = PathBuf::from(back_trimmed);
        if p.is_absolute() {
            p
        } else {
            // `worktree.useRelativePaths`: relative to the per-worktree gitdir.
            worktree_gitdir.join(p)
        }
    };
    let back_canon = back
        .canonicalize()
        .map_err(|_| "the back-link names a path that does not exist")?;
    let entry_canon = git_entry
        .canonicalize()
        .or_else(|_| dir.canonicalize().map(|d| d.join(".git")))
        .map_err(|_| "its .git file could not be resolved")?;
    if back_canon != entry_canon {
        return Err("the back-link names another worktree");
    }
    let gitdir_canon = worktree_gitdir
        .canonicalize()
        .map_err(|_| "the git directory it names does not exist")?;
    if gitdir_canon.parent() != Some(main_git_dir.join("worktrees").as_path()) {
        return Err("the git directory it names is not under the main repository's worktrees/");
    }
    Ok(())
}

/// Warn once per process and directory that a worktree pointer was ignored.
fn warn_unverified_once(dir: &Path, why: &'static str) {
    static WARNED: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<PathBuf>>> =
        std::sync::OnceLock::new();
    let first = WARNED
        .get_or_init(Default::default)
        .lock()
        .map(|mut seen| seen.insert(dir.to_path_buf()))
        .unwrap_or(false);
    if first {
        tracing::warn!(
            "{} looks like a linked git worktree but {why}; treating it as a standalone              directory (if the worktree was moved by hand, run `git worktree repair`)",
            dir.display()
        );
    }
}

fn get_git_remote(project_dir: &Path) -> Option<String> {
    let git_config = project_dir.join(".git/config");
    if !git_config.exists() {
        return None;
    }

    let content = fs::read_to_string(git_config).ok()?;

    // Parse git config for [remote "origin"] url
    let mut in_origin = false;
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed == "[remote \"origin\"]" {
            in_origin = true;
            continue;
        }
        if in_origin {
            if trimmed.starts_with('[') {
                // End of origin section
                break;
            }
            if trimmed.starts_with("url") {
                if let Some(url) = trimmed.split('=').nth(1) {
                    return Some(url.trim().to_string());
                }
            }
        }
    }
    None
}

/// The project id a checkout whose git `origin` is `url` gets: the same
/// normalization and hash [`compute_project_id`] applies, so a remote URL
/// names its project on a machine that has no checkout of it (the network
/// server's project resolution).
pub fn id_from_remote_url(url: &str) -> String {
    hash_string(&normalize_git_remote(url.trim()))
}

fn normalize_git_remote(url: &str) -> String {
    let mut normalized = url.to_string();

    // Strip protocol
    if let Some(idx) = normalized.find("://") {
        normalized = normalized[idx + 3..].to_string();
    }

    // Strip git@ prefix for SSH URLs
    if normalized.starts_with("git@") {
        normalized = normalized[4..].to_string();
        // Replace first : with / for SSH URLs
        if let Some(idx) = normalized.find(':') {
            normalized.replace_range(idx..=idx, "/");
        }
    }

    // Remove .git suffix
    if normalized.ends_with(".git") {
        normalized.truncate(normalized.len() - 4);
    }

    // Lowercase
    normalized.to_lowercase()
}

fn hash_string(s: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(s.as_bytes());
    let result = hasher.finalize();

    // Take first 16 hex chars (the first 8 bytes, each as two lowercase hex
    // digits). sha2 0.11's `finalize` returns a `hybrid_array::Array` that no
    // longer implements `LowerHex`, so format the bytes explicitly rather than
    // via `{:x}` — the output is byte-for-byte identical, keeping project IDs
    // stable.
    engram_types::hex::lower_hex(&result[..8])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize_git_remote() {
        assert_eq!(
            normalize_git_remote("https://github.com/user/repo.git"),
            "github.com/user/repo"
        );
        assert_eq!(
            normalize_git_remote("git@github.com:user/repo.git"),
            "github.com/user/repo"
        );
        assert_eq!(
            normalize_git_remote("ssh://git@github.com/user/repo.git"),
            "github.com/user/repo"
        );
    }

    /// Every spelling of one remote names one project, the id a checkout of
    /// it gets.
    #[test]
    fn id_from_remote_url_matches_every_spelling() {
        let id = id_from_remote_url("https://github.com/user/repo.git");
        assert_eq!(id, hash_string("github.com/user/repo"));
        for other in [
            "git@github.com:user/repo.git",
            "ssh://git@github.com/user/repo.git",
            " https://github.com/user/repo \n",
        ] {
            assert_eq!(id_from_remote_url(other), id, "{other:?}");
        }
        assert!(is_canonical_project_id(&id));
    }

    #[test]
    fn test_normalize_without_git_suffix() {
        // URL without .git suffix should still work
        assert_eq!(
            normalize_git_remote("https://github.com/user/repo"),
            "github.com/user/repo"
        );
        assert_eq!(
            normalize_git_remote("git@github.com:user/repo"),
            "github.com/user/repo"
        );
    }

    #[test]
    fn test_hash_consistency() {
        let input = "github.com/user/repo";
        let hash1 = hash_string(input);
        let hash2 = hash_string(input);
        assert_eq!(hash1, hash2, "Same input should produce same hash");
    }

    #[test]
    fn test_hash_length_16() {
        let input = "test-input";
        let hash = hash_string(input);
        assert_eq!(hash.len(), 16, "Hash should be exactly 16 characters");
        // Verify it's valid hex
        assert!(hash.chars().all(|c| c.is_ascii_hexdigit()));
    }

    // ---- Worktree detection ----

    /// Build a fake main + linked-worktree layout mirroring git's structure:
    ///
    ///   <root>/main/.git/              (main .git dir)
    ///   <root>/main/.git/worktrees/wt/ (per-worktree gitdir)
    ///       gitdir       -> <root>/wt/.git
    ///       commondir    -> ../..
    ///   <root>/wt/.git                 (file: `gitdir: <abs path>`)
    ///
    /// Returns (main_path, worktree_path).
    fn make_fake_worktree(root: &Path) -> (PathBuf, PathBuf) {
        let main = root.join("main");
        let wt = root.join("wt");
        let wt_gitdir = main.join(".git").join("worktrees").join("wt");
        fs::create_dir_all(main.join(".git")).unwrap();
        fs::create_dir_all(&wt).unwrap();
        fs::create_dir_all(&wt_gitdir).unwrap();
        fs::write(wt_gitdir.join("commondir"), "../..").unwrap();
        fs::write(
            wt_gitdir.join("gitdir"),
            wt.join(".git").to_string_lossy().as_ref(),
        )
        .unwrap();
        fs::write(
            wt.join(".git"),
            format!("gitdir: {}\n", wt_gitdir.display()),
        )
        .unwrap();
        (main, wt)
    }

    #[test]
    fn test_detect_worktree_main_returns_main_for_linked_worktree() {
        let tmp = tempfile::tempdir().unwrap();
        let (main, wt) = make_fake_worktree(tmp.path());
        let result = detect_worktree_main(&wt).expect("should detect main");
        assert_eq!(result, main.canonicalize().unwrap());
    }

    #[test]
    fn test_detect_worktree_main_returns_none_for_main_worktree() {
        let tmp = tempfile::tempdir().unwrap();
        let main = tmp.path().join("main");
        fs::create_dir_all(main.join(".git")).unwrap();
        assert!(detect_worktree_main(&main).is_none());
    }

    #[test]
    fn test_detect_worktree_main_returns_none_for_non_git_dir() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(detect_worktree_main(tmp.path()).is_none());
    }

    #[test]
    fn test_detect_worktree_main_returns_none_for_malformed_git_file() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("weird");
        fs::create_dir_all(&dir).unwrap();
        // .git is a file but doesn't start with "gitdir:"
        fs::write(dir.join(".git"), "not a real git worktree").unwrap();
        assert!(detect_worktree_main(&dir).is_none());
    }

    #[test]
    fn test_detect_worktree_main_returns_none_when_commondir_missing() {
        let tmp = tempfile::tempdir().unwrap();
        let wt = tmp.path().join("wt");
        fs::create_dir_all(&wt).unwrap();
        // Point at a gitdir that has no commondir file.
        let gitdir = tmp.path().join("fake-gitdir");
        fs::create_dir_all(&gitdir).unwrap();
        fs::write(wt.join(".git"), format!("gitdir: {}\n", gitdir.display())).unwrap();
        assert!(detect_worktree_main(&wt).is_none());
    }

    /// A `.git` file is content anyone can write. Without git's back-link a
    /// pointer could route this directory's operations into any repository.
    #[test]
    fn a_worktree_pointer_without_a_back_link_is_not_followed() {
        let tmp = tempfile::tempdir().unwrap();
        let (_main, wt) = make_fake_worktree(tmp.path());
        let gitdir = tmp.path().join("main/.git/worktrees/wt");
        assert!(detect_worktree_main(&wt).is_some());

        // No back-link at all.
        fs::remove_file(gitdir.join("gitdir")).unwrap();
        assert!(detect_worktree_main(&wt).is_none());

        // A back-link that names another directory's `.git`.
        let other = tmp.path().join("other");
        fs::create_dir_all(&other).unwrap();
        fs::write(other.join(".git"), "gitdir: nowhere\n").unwrap();
        fs::write(
            gitdir.join("gitdir"),
            other.join(".git").to_string_lossy().as_ref(),
        )
        .unwrap();
        assert!(detect_worktree_main(&wt).is_none());
    }

    /// The back-link agrees, but the "per-worktree gitdir" is not inside the
    /// main repository's `worktrees/`: a hand-built pair of files, not
    /// something `git worktree add` creates.
    #[test]
    fn a_gitdir_outside_worktrees_is_not_followed() {
        let tmp = tempfile::tempdir().unwrap();
        let victim = tmp.path().join("victim");
        fs::create_dir_all(victim.join(".git")).unwrap();
        let wt = tmp.path().join("wt");
        fs::create_dir_all(&wt).unwrap();
        let gitdir = tmp.path().join("elsewhere");
        fs::create_dir_all(&gitdir).unwrap();
        fs::write(
            gitdir.join("commondir"),
            victim.join(".git").to_string_lossy().as_ref(),
        )
        .unwrap();
        fs::write(
            gitdir.join("gitdir"),
            wt.join(".git").to_string_lossy().as_ref(),
        )
        .unwrap();
        fs::write(wt.join(".git"), format!("gitdir: {}\n", gitdir.display())).unwrap();
        assert!(detect_worktree_main(&wt).is_none());
    }

    #[test]
    fn a_real_worktree_is_detected() {
        let tmp = tempfile::tempdir().unwrap();
        let main = tmp.path().join("main");
        let wt = tmp.path().join("wt");
        fs::create_dir_all(&main).unwrap();
        let git = |args: &[&str]| {
            let out = std::process::Command::new("git")
                .arg("-C")
                .arg(&main)
                .args([
                    "-c",
                    "user.name=test",
                    "-c",
                    "user.email=test@example.com",
                    "-c",
                    "commit.gpgsign=false",
                ])
                .args(args)
                .env_remove("GIT_DIR")
                .env_remove("GIT_WORK_TREE")
                .env_remove("GIT_INDEX_FILE")
                .output()
                .expect("git must be on PATH for the worktree tests");
            assert!(out.status.success(), "git {args:?} failed");
        };
        git(&["init", "-q"]);
        fs::write(main.join("README"), "x").unwrap();
        git(&["add", "-A"]);
        git(&["commit", "-q", "-m", "init"]);
        git(&[
            "worktree",
            "add",
            "-q",
            "-b",
            "feature",
            wt.to_str().unwrap(),
        ]);

        let link = detect_worktree(&wt).expect("a real worktree is detected");
        assert_eq!(link.main_root, main.canonicalize().unwrap());
        assert!(link.gitdir.join("index").exists());
        assert!(detect_worktree(&main).is_none());
    }

    // ---- Hosted projects ----

    const HOSTED_ID: &str = "0123456789abcdef";

    /// A fresh hosted directory `<data>/hosted/<id>` in this process's
    /// isolated data dir. Each test uses its own id, so tests in one process
    /// never share a directory.
    fn make_hosted(id: &str) -> PathBuf {
        let dir = crate::paths::hosted_project_dir(id).unwrap();
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_hosted_directory_is_named_by_its_id() {
        let id = "a1b2c3d4e5f60718";
        let dir = make_hosted(id);
        assert_eq!(compute_project_id(&dir), id);
        assert_eq!(hosted_project_id(&dir).as_deref(), Some(id));
    }

    #[test]
    fn a_hosted_directory_is_recognized_by_its_canonical_path() {
        let id = "b1b2c3d4e5f60718";
        let dir = make_hosted(id);
        // A dotted spelling of the same directory.
        let dotted = dir.join("..").join(id);
        assert_eq!(compute_project_id(&dotted), id);

        // A symlink from elsewhere into hosted/ names the same directory.
        #[cfg(unix)]
        {
            let tmp = tempfile::TempDir::new().unwrap();
            let link = tmp.path().join("link");
            std::os::unix::fs::symlink(&dir, &link).unwrap();
            assert_eq!(compute_project_id(&link), id);
        }
    }

    #[test]
    fn a_hosted_named_directory_outside_the_data_dir_is_an_ordinary_project() {
        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path().join(HOSTED_DIR_NAME).join(HOSTED_ID);
        fs::create_dir_all(&dir).unwrap();
        let id = compute_project_id(&dir);
        assert_ne!(id, HOSTED_ID);
        assert_eq!(
            id,
            hash_string(&dir.canonicalize().unwrap().to_string_lossy())
        );
        assert_eq!(hosted_project_id(&dir), None);
    }

    #[test]
    fn a_non_canonical_name_under_hosted_is_an_ordinary_project() {
        let hosted = crate::paths::hosted_dir().unwrap();
        for name in [
            "0123456789ABCDEF",
            "0123456789abcde",
            "not-an-id",
            "0123456789abcdefa",
        ] {
            let dir = hosted.join(name);
            fs::create_dir_all(&dir).unwrap();
            assert_eq!(hosted_project_id(&dir), None, "{name}");
            assert_eq!(
                compute_project_id(&dir),
                hash_string(&dir.canonicalize().unwrap().to_string_lossy()),
                "{name}"
            );
        }
    }

    /// `MemoryStore::init` computes the id before it creates the directory,
    /// so a hosted directory that does not exist yet already has its id.
    #[test]
    fn a_missing_hosted_directory_already_has_its_id() {
        let hosted = crate::paths::hosted_dir().unwrap();
        fs::create_dir_all(&hosted).unwrap();
        let dir = hosted.join("c1b2c3d4e5f60718");
        assert!(!dir.exists());
        assert_eq!(hosted_project_id(&dir).as_deref(), Some("c1b2c3d4e5f60718"));
        assert_eq!(compute_project_id(&dir), "c1b2c3d4e5f60718");
    }

    #[test]
    fn a_missing_lookalike_outside_the_data_dir_is_an_ordinary_project() {
        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path().join(HOSTED_DIR_NAME).join(HOSTED_ID);
        assert_eq!(hosted_project_id(&dir), None);
        assert_eq!(
            compute_project_id(&dir),
            hash_string(&dir.to_string_lossy())
        );
    }

    /// A `hosted/<id>` that is a symlink to a store on another volume, whose
    /// target has another name, is still named by its id.
    #[cfg(unix)]
    #[test]
    fn a_hosted_entry_symlinked_elsewhere_keeps_its_id() {
        let hosted = crate::paths::hosted_dir().unwrap();
        fs::create_dir_all(&hosted).unwrap();
        let tmp = tempfile::TempDir::new().unwrap();
        let target = tmp.path().join("store-on-another-volume");
        fs::create_dir_all(&target).unwrap();
        let entry = hosted.join("f1b2c3d4e5f60718");
        std::os::unix::fs::symlink(&target, &entry).unwrap();
        assert_eq!(compute_project_id(&entry), "f1b2c3d4e5f60718");
    }

    #[test]
    fn a_nested_directory_inside_a_hosted_project_is_not_hosted() {
        let dir = make_hosted("d1b2c3d4e5f60718");
        let nested = dir.join(HOSTED_DIR_NAME).join(HOSTED_ID);
        fs::create_dir_all(&nested).unwrap();
        assert_eq!(hosted_project_id(&nested), None);
    }

    #[test]
    fn canonical_project_ids_are_lowercase_sixteen_hex() {
        assert!(is_canonical_project_id(HOSTED_ID));
        assert!(is_canonical_project_id(&hash_string("anything")));
        assert!(!is_canonical_project_id("0123456789ABCDEF"));
        assert!(!is_canonical_project_id("0123456789abcdeg"));
        assert!(!is_canonical_project_id(""));
        assert!(!is_canonical_project_id("../../../etc/xx"));
    }

    #[test]
    fn hosted_project_dir_refuses_a_non_id() {
        for bad in [
            "..",
            "../0123456789abcdef",
            "0123456789ABCDEF",
            "",
            "global",
        ] {
            assert!(crate::paths::hosted_project_dir(bad).is_err(), "{bad}");
        }
        let dir = crate::paths::hosted_project_dir(HOSTED_ID).unwrap();
        assert_eq!(dir, crate::paths::hosted_dir().unwrap().join(HOSTED_ID));
    }
}
