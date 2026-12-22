//! Direct local EngramDB project discovery (`registry.json`) and private
//! directory helpers (`0700` on Unix). Never performs network I/O or logs
//! raw memory text.

use std::collections::HashSet;
use std::fs;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;

/// Mirrors `engram_storage::registry::RegistryEntry`.
#[derive(Debug, Clone, Deserialize)]
pub struct RegistryEntry {
    pub project_id: String,
    pub project_path: String,
    #[serde(default)]
    pub parent_project_id: Option<String>,
    #[serde(default)]
    pub subscriptions: Vec<String>,
}

/// Mirrors `engram_storage::registry::GroupEntry`.
#[derive(Debug, Clone, Deserialize)]
pub struct GroupEntry {
    pub group_id: String,
    pub name: String,
}

/// Mirrors `engram_storage::registry::Registry`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct Registry {
    #[serde(default)]
    pub projects: Vec<RegistryEntry>,
    #[serde(default)]
    pub groups: Vec<GroupEntry>,
}

/// Resolves EngramDB's global config dir (`$ENGRAMDB_CONFIG_DIR` or platform config dir).
pub fn global_config_dir() -> Result<PathBuf> {
    if let Ok(v) = std::env::var("ENGRAMDB_CONFIG_DIR") {
        if !v.trim().is_empty() {
            return Ok(PathBuf::from(v));
        }
    }
    let base = dirs::config_dir().context("cannot determine platform config directory")?;
    Ok(base.join("engramdb"))
}

/// Resolves EngramDB's global data dir (`$ENGRAMDB_DATA_DIR` or platform data dir).
pub fn global_data_dir() -> Result<PathBuf> {
    if let Ok(v) = std::env::var("ENGRAMDB_DATA_DIR") {
        if !v.trim().is_empty() {
            return Ok(PathBuf::from(v));
        }
    }
    let base = dirs::data_dir().context("cannot determine platform data directory")?;
    Ok(base.join("engramdb"))
}

/// Resolves `<global_data_dir>/models/custom` (overridable via `ENGRAMDB_CUSTOM_MODELS_DIR`).
pub fn custom_models_dir() -> Result<PathBuf> {
    if let Ok(v) = std::env::var("ENGRAMDB_CUSTOM_MODELS_DIR") {
        if !v.trim().is_empty() {
            return Ok(PathBuf::from(v));
        }
    }
    Ok(global_data_dir()?.join("models").join("custom"))
}

/// Resolves `<global_config_dir>/registry.json`.
pub fn registry_path() -> Result<PathBuf> {
    Ok(global_config_dir()?.join("registry.json"))
}

/// Ensures `dir` exists with owner-only `0700` permissions on Unix (refusing symlinks).
pub fn ensure_private_dir(dir: &Path) -> Result<()> {
    if let Ok(meta) = fs::symlink_metadata(dir) {
        if meta.file_type().is_symlink() {
            bail!(
                "refusing to use symlink as private directory: {}",
                dir.display()
            );
        }
    }
    fs::create_dir_all(dir).with_context(|| format!("create private dir {}", dir.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perms = fs::Permissions::from_mode(0o700);
        fs::set_permissions(dir, perms)
            .with_context(|| format!("set 0700 permissions on {}", dir.display()))?;
    }
    Ok(())
}

/// Creates `dir` and its missing parents, each `0700` on Unix. A directory that
/// exists keeps its permissions: it is the user's, and may be their home.
pub fn create_private_dirs(dir: &Path) -> Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder
        .create(dir)
        .with_context(|| format!("create directory {}", dir.display()))
}

/// The directory a file at `path` goes into.
fn parent_dir(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

/// Refuses an output path that is a symlink or a directory.
fn check_target(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            bail!("refusing to overwrite symlink {}", path.display())
        }
        Ok(meta) if meta.is_dir() => bail!("{} is a directory", path.display()),
        _ => Ok(()),
    }
}

/// Fails unless a file can be written at `path`. Creates the missing parent
/// directories. Training runs for hours and writes its result at the end, so
/// it calls this first.
pub fn check_output_writable(path: &Path) -> Result<()> {
    check_target(path)?;
    let parent = parent_dir(path);
    create_private_dirs(parent)?;
    tempfile::NamedTempFile::new_in(parent)
        .with_context(|| format!("cannot write to {}", parent.display()))?;
    Ok(())
}

/// Writes `bytes` to `path` with owner-only permissions (`0600` on Unix),
/// through a synced temp file and a rename. The permissions of a parent
/// directory that exists do not change. When only the rename fails, the
/// finished temp file is kept and the error names it.
pub fn write_private_file(path: &Path, bytes: &[u8]) -> Result<()> {
    check_target(path)?;
    let parent = parent_dir(path);
    create_private_dirs(parent)?;
    // `tempfile` creates the file 0600.
    let mut tmp = tempfile::NamedTempFile::new_in(parent)
        .with_context(|| format!("create temp file in {}", parent.display()))?;
    tmp.write_all(bytes)
        .and_then(|()| tmp.as_file().sync_all())
        .with_context(|| format!("write temp file for {}", path.display()))?;
    if let Err(e) = crate::replace_file::persist_replacing(tmp, path) {
        let cause = e.error;
        return Err(match e.file.keep() {
            Ok((_, kept)) => anyhow!(
                "rename to {}: {cause}; the finished file is kept as {}",
                path.display(),
                kept.display()
            ),
            Err(keep) => anyhow!("rename to {}: {cause}; {}", path.display(), keep.error),
        });
    }
    Ok(())
}

/// Largest memory file read: `engram_storage::bounded_read::MAX_MEMORY_FILE_BYTES`,
/// the most `engramdb` reads or writes. Change both.
pub const MAX_MEMORY_FILE_BYTES: u64 = 64 << 20;

/// The text of the memory file at `path`. A clone chooses what is there, so a
/// link, anything but a regular file (`/dev/zero`, a FIFO) and a file over
/// [`MAX_MEMORY_FILE_BYTES`] are errors.
pub fn read_memory_file(path: &Path) -> Result<String> {
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // Opens a link itself, which is then not a regular file.
        options.custom_flags(windows_sys::Win32::Storage::FileSystem::FILE_FLAG_OPEN_REPARSE_POINT);
    }
    let file = options.open(path)?;
    if !file.metadata()?.is_file() {
        bail!("not a regular file");
    }
    let mut bytes = Vec::new();
    // Counted while reading: the length can be wrong (a file that grows).
    file.take(MAX_MEMORY_FILE_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_MEMORY_FILE_BYTES {
        bail!("larger than the {MAX_MEMORY_FILE_BYTES}-byte limit");
    }
    String::from_utf8(bytes).context("not UTF-8 text")
}

/// The memories directory of the project at `project`, or `None` with a
/// warning when `.engramdb` or `memories` is a link (on Windows also a
/// junction): both are committed, so a clone could name another project's
/// memories there. The rule of `engram_storage::store::refuse_linked_store`;
/// links above `.engramdb` are the user's own.
fn project_memories(project: &Path) -> Option<PathBuf> {
    let store = project.join(".engramdb");
    let memories = store.join("memories");
    for dir in [&store, &memories] {
        if fs::symlink_metadata(dir).is_ok_and(|m| m.file_type().is_symlink()) {
            eprintln!(
                "warning: skipping {}: it is a link, which can lead to another project's memories",
                dir.display()
            );
            return None;
        }
    }
    Some(memories)
}

/// Validates that a registry identifier (`project_id` or `group_id`) is a single safe path segment.
fn is_safe_id(id: &str) -> bool {
    if id.is_empty() {
        return false;
    }
    let mut comps = Path::new(id).components();
    matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none()
}

/// Loads EngramDB's global `registry.json` (returning empty Registry if absent).
pub fn load_registry() -> Result<Registry> {
    let p = registry_path()?;
    if !p.exists() {
        return Ok(Registry::default());
    }
    let raw = fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
    serde_json::from_str(&raw).with_context(|| format!("parse {}", p.display()))
}

/// Whether `dir` is a linked git worktree: its `.git` file names a directory
/// in the `worktrees/` of a repository, and git's record there names `dir`
/// back. The checks of `engram_storage::project_id::detect_worktree`.
fn is_linked_worktree(dir: &Path) -> bool {
    let read = |p: PathBuf| fs::read_to_string(p).ok();
    let git_entry = dir.join(".git");
    let resolve = || -> Option<bool> {
        // A main checkout has a directory here, which cannot be read as text.
        let pointer = read(git_entry.clone())?;
        let gitdir = pointer.lines().next()?.trim().strip_prefix("gitdir:")?;
        let gitdir = dir.join(gitdir.trim()).canonicalize().ok()?;
        let common = read(gitdir.join("commondir"))?;
        let common = gitdir.join(common.trim()).canonicalize().ok()?;
        let back = read(gitdir.join("gitdir"))?;
        let back = gitdir.join(back.trim()).canonicalize().ok()?;
        Some(
            gitdir.parent() == Some(common.join("worktrees").as_path())
                && back == git_entry.canonicalize().ok()?,
        )
    };
    resolve().unwrap_or(false)
}

/// Options controlling which local EngramDB memory stores are ingested.
#[derive(Debug, Clone, Default)]
pub struct IngestOptions {
    pub all_projects: bool,
    pub projects: Vec<String>,
    pub include_personal: bool,
    pub include_groups: bool,
}

/// Discovers memory directories (`.engramdb/memories`, optional personal/group stores)
/// from `registry.json` and/or explicit `--project` arguments, skipping git worktrees
/// so memories are never double-counted.
pub fn discover_memory_dirs(opts: &IngestOptions) -> Result<Vec<PathBuf>> {
    discover_in(&load_registry()?, &global_data_dir()?, opts)
}

fn discover_in(reg: &Registry, data_dir: &Path, opts: &IngestOptions) -> Result<Vec<PathBuf>> {
    let mut dirs_out = Vec::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();

    let mut push_if_exists = |p: PathBuf| {
        if p.is_dir() {
            let key = p.canonicalize().unwrap_or_else(|_| p.clone());
            if seen.insert(key) {
                dirs_out.push(p);
            }
        }
    };

    let personal_dir = |project_id: &str| -> Option<PathBuf> {
        is_safe_id(project_id).then(|| {
            data_dir
                .join("projects")
                .join(project_id)
                .join("personal")
                .join("memories")
        })
    };

    if opts.all_projects || opts.projects.is_empty() {
        for entry in &reg.projects {
            // A git worktree's memories are its main checkout's. A sub-project
            // linked under a parent has its own.
            if entry.parent_project_id.is_some()
                && is_linked_worktree(Path::new(&entry.project_path))
            {
                println!(
                    "Skipping git worktree {} (its memories are the main checkout's)",
                    entry.project_path
                );
                continue;
            }
            if let Some(dir) = project_memories(Path::new(&entry.project_path)) {
                push_if_exists(dir);
            }
            if opts.include_personal {
                if let Some(pd) = personal_dir(&entry.project_id) {
                    push_if_exists(pd);
                }
            }
        }
    } else {
        for sel in &opts.projects {
            let as_path = PathBuf::from(sel);
            let mut matched_dir = false;
            if as_path.join(".engramdb").join("memories").is_dir() {
                if let Some(dir) = project_memories(&as_path) {
                    push_if_exists(dir);
                }
                matched_dir = true;
            } else if as_path.is_dir() {
                push_if_exists(as_path.clone());
                matched_dir = true;
            }

            let sel_canon = as_path.canonicalize().ok();
            if let Some(entry) = reg.projects.iter().find(|e| {
                e.project_id == *sel
                    || e.project_path == *sel
                    || sel_canon.as_ref().is_some_and(|sc| {
                        Path::new(&e.project_path).canonicalize().ok().as_ref() == Some(sc)
                    })
            }) {
                if let Some(dir) = project_memories(Path::new(&entry.project_path)) {
                    push_if_exists(dir);
                }
                if opts.include_personal {
                    if let Some(pd) = personal_dir(&entry.project_id) {
                        push_if_exists(pd);
                    }
                }
                matched_dir = true;
            }

            if !matched_dir {
                bail!("project '{sel}' not found as directory or in registry.json");
            }
        }
    }

    if opts.include_groups {
        push_if_exists(data_dir.join("global").join(".engramdb").join("memories"));
        for g in &reg.groups {
            if is_safe_id(&g.group_id) {
                push_if_exists(
                    data_dir
                        .join("groups")
                        .join(&g.group_id)
                        .join(".engramdb")
                        .join("memories"),
                );
            }
        }
    }

    Ok(dirs_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    fn mode(p: &Path) -> u32 {
        use std::os::unix::fs::PermissionsExt;
        fs::metadata(p).unwrap().permissions().mode() & 0o777
    }

    /// `--out model.engw` in a directory other users read must not lock them
    /// out of it.
    #[cfg(unix)]
    #[test]
    fn writing_a_file_keeps_the_mode_of_an_existing_directory() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir().unwrap();
        let shared = tmp.path().join("shared");
        fs::create_dir(&shared).unwrap();
        fs::set_permissions(&shared, fs::Permissions::from_mode(0o755)).unwrap();

        let out = shared.join("new/deep/model.engw");
        check_output_writable(&out).unwrap();
        write_private_file(&out, b"one").unwrap();
        write_private_file(&out, b"two").unwrap();
        write_private_file(&shared.join("model.engw"), b"three").unwrap();

        assert_eq!(fs::read(&out).unwrap(), b"two");
        assert_eq!(mode(&shared), 0o755);
        assert_eq!(mode(&shared.join("new")), 0o700);
        assert_eq!(mode(&shared.join("new/deep")), 0o700);
        assert_eq!(mode(&out), 0o600);
        assert_eq!(fs::read_dir(out.parent().unwrap()).unwrap().count(), 1);
    }

    #[test]
    fn an_output_that_cannot_be_written_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(check_output_writable(tmp.path()).is_err(), "a directory");
        let file = tmp.path().join("file");
        fs::write(&file, "x").unwrap();
        assert!(check_output_writable(&file.join("model.engw")).is_err());
        #[cfg(unix)]
        {
            let link = tmp.path().join("link");
            std::os::unix::fs::symlink(&file, &link).unwrap();
            assert!(check_output_writable(&link).is_err());
            assert!(write_private_file(&link, b"y").is_err());
            assert_eq!(fs::read(&file).unwrap(), b"x");
        }
    }

    /// A rename that fails must not cost the trained model.
    #[test]
    fn a_failed_rename_keeps_the_finished_file() {
        let tmp = tempfile::tempdir().unwrap();
        // A name longer than any file system allows, so only the rename fails.
        let out = tmp.path().join("m".repeat(300));
        let err = write_private_file(&out, b"weights")
            .unwrap_err()
            .to_string();
        let kept: Vec<_> = fs::read_dir(tmp.path()).unwrap().flatten().collect();
        assert_eq!(kept.len(), 1, "{err}");
        assert_eq!(fs::read(kept[0].path()).unwrap(), b"weights");
        assert!(err.contains(kept[0].file_name().to_str().unwrap()), "{err}");
    }

    /// A linked sub-project has its own memories; only a git worktree shares
    /// its parent's.
    #[test]
    fn a_linked_sub_project_is_read_and_a_worktree_is_not() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().canonicalize().unwrap();
        let project = |name: &str| {
            let dir = root.join(name);
            fs::create_dir_all(dir.join(".engramdb/memories")).unwrap();
            dir
        };
        let (main, sub, worktree) = (project("main"), project("sub"), project("worktree"));
        // A submodule-like `.git` file with no back-link is not a worktree.
        let pointer = project("pointer");
        // The files `git worktree add` writes.
        let gitdir = main.join(".git/worktrees/worktree");
        fs::create_dir_all(&gitdir).unwrap();
        fs::write(gitdir.join("commondir"), "../..\n").unwrap();
        let git_file = worktree.join(".git");
        fs::write(gitdir.join("gitdir"), format!("{}\n", git_file.display())).unwrap();
        for dir in [&worktree, &pointer] {
            fs::write(dir.join(".git"), format!("gitdir: {}\n", gitdir.display())).unwrap();
        }

        let entry = |id: &str, dir: &Path, parent: Option<&str>| RegistryEntry {
            project_id: id.to_string(),
            project_path: dir.to_string_lossy().into_owned(),
            parent_project_id: parent.map(str::to_string),
            subscriptions: Vec::new(),
        };
        let reg = Registry {
            projects: vec![
                entry("main", &main, None),
                entry("sub", &sub, Some("main")),
                entry("worktree", &worktree, Some("main")),
                entry("pointer", &pointer, Some("main")),
            ],
            groups: Vec::new(),
        };
        let opts = IngestOptions {
            all_projects: true,
            ..IngestOptions::default()
        };
        let found = discover_in(&reg, &root.join("data"), &opts).unwrap();
        let expected: Vec<_> = [&main, &sub, &pointer]
            .iter()
            .map(|d| d.join(".engramdb").join("memories"))
            .collect();
        assert_eq!(found, expected);
    }

    /// A repository can commit `.engramdb` or `memories` as a link to another
    /// project's memories.
    #[cfg(unix)]
    #[test]
    fn a_store_behind_a_linked_directory_is_not_read() {
        use std::os::unix::fs::symlink;
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().canonicalize().unwrap();
        let victim = root.join("victim");
        fs::create_dir_all(victim.join(".engramdb/memories")).unwrap();
        let (a, b) = (root.join("a"), root.join("b"));
        fs::create_dir(&a).unwrap();
        symlink(victim.join(".engramdb"), a.join(".engramdb")).unwrap();
        fs::create_dir_all(b.join(".engramdb")).unwrap();
        symlink(
            victim.join(".engramdb/memories"),
            b.join(".engramdb/memories"),
        )
        .unwrap();
        // A link above `.engramdb` is the user's own checkout.
        let checkout = root.join("checkout");
        symlink(&victim, &checkout).unwrap();

        let path = |p: &Path| p.to_string_lossy().into_owned();
        let reg = Registry {
            projects: [&a, &b, &checkout]
                .map(|p| RegistryEntry {
                    project_id: p.file_name().unwrap().to_string_lossy().into_owned(),
                    project_path: path(p),
                    parent_project_id: None,
                    subscriptions: Vec::new(),
                })
                .into(),
            groups: Vec::new(),
        };
        let found = |opts: IngestOptions| discover_in(&reg, &root.join("data"), &opts).unwrap();
        let only = [checkout.join(".engramdb").join("memories")];
        assert_eq!(
            found(IngestOptions {
                all_projects: true,
                ..IngestOptions::default()
            }),
            only
        );
        assert_eq!(
            found(IngestOptions {
                projects: [&a, &b, &checkout].map(|p| path(p)).into(),
                ..IngestOptions::default()
            }),
            only
        );
    }
}
