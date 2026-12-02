//! Direct local EngramDB project discovery (`registry.json`) and private
//! directory helpers (`0700` on Unix). Never performs network I/O or logs
//! raw memory text.

use std::collections::HashSet;
use std::fs;
use std::path::{Component, Path, PathBuf};

use anyhow::{bail, Context, Result};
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

/// Options controlling which local EngramDB memory stores are ingested.
#[derive(Debug, Clone, Default)]
pub struct IngestOptions {
    pub all_projects: bool,
    pub projects: Vec<String>,
    pub include_personal: bool,
    pub include_groups: bool,
}

/// Discovers memory directories (`.engramdb/memories`, optional personal/group stores)
/// from `registry.json` and/or explicit `--project` arguments, skipping worktree children
/// so memories are never double-counted.
pub fn discover_memory_dirs(opts: &IngestOptions) -> Result<Vec<PathBuf>> {
    let reg = load_registry()?;
    let data_dir = global_data_dir()?;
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
            // Skip git worktree children — they route to their parent project.
            if entry.parent_project_id.is_some() {
                continue;
            }
            push_if_exists(
                PathBuf::from(&entry.project_path)
                    .join(".engramdb")
                    .join("memories"),
            );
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
                push_if_exists(as_path.join(".engramdb").join("memories"));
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
                push_if_exists(
                    PathBuf::from(&entry.project_path)
                        .join(".engramdb")
                        .join("memories"),
                );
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
