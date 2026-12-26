//! Path resolution utilities for EngramDB storage locations.
//!
//! This module provides functions to resolve all EngramDB storage paths:
//! - Project-local paths (.engramdb/, .engramdb/memories/)
//! - Global config dir (platform-specific via `dirs::config_dir()`):
//!   - macOS: `~/Library/Application Support/engramdb/`
//!   - Linux: `$XDG_CONFIG_HOME/engramdb/` (default `~/.config/engramdb/`)
//! - Global data dir (platform-specific via `dirs::data_dir()`):
//!   - macOS: `~/Library/Application Support/engramdb/`
//!   - Linux: `$XDG_DATA_HOME/engramdb/` (default `~/.local/share/engramdb/`)
//! - Personal project paths (`<global_data_dir>/projects/{id}/personal/`)
//! - Index paths (`<global_data_dir>/projects/{id}/db/`, beside the
//!   historical `lancedb/` anchor)
//! - Transcript archives (`<global_data_dir>/projects/{id}/transcripts/`)
//! - Registry path
//!
//! Functions that depend on platform directories return `Result<PathBuf>` so
//! callers can handle the (rare) case where the platform directory
//! cannot be determined.

use super::error::{Result, StorageError};
use crate::transcript_archive;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use tokio::fs as async_fs;

/// Returns the project-specific EngramDB directory (.engramdb/)
pub fn project_dir(dir: &Path) -> PathBuf {
    dir.join(".engramdb")
}

/// Make a file path relative to the project directory if possible.
///
/// Physical scopes are stored repo-relative, so callers that accept a
/// user/agent-supplied file path (MCP `query`, CLI `--path`, Claude Code
/// hooks) must relativize absolute paths before prefix/glob matching.
///
/// Behavior:
/// - Already-relative paths are lexically normalized (leading `./` stripped,
///   `.` segments dropped, duplicate `/` collapsed) — scope matching is
///   purely textual, so the natural spelling `./src/api/auth.rs` would
///   otherwise silently match nothing (`strip_prefix("src")` fails and
///   globset's literal `.` segment never matches `src/**`).
/// - Absolute paths under `project_dir` are returned repo-relative.
/// - Absolute paths NOT under `project_dir` are returned unchanged (they
///   legitimately match no repo-relative scope).
///
/// Both paths are canonicalized (best-effort: a nonexistent path falls back
/// to its literal form) before stripping so that symlinked roots — e.g.
/// `/tmp` on macOS, or `--dir .` — still strip correctly.
pub fn relativize_path(file_path: &str, project_dir: &Path) -> String {
    if Path::new(file_path).is_relative() {
        return normalize_relative(file_path);
    }
    let canonical_dir = project_dir
        .canonicalize()
        .unwrap_or(project_dir.to_path_buf());
    let canonical_file = Path::new(file_path)
        .canonicalize()
        .unwrap_or(Path::new(file_path).to_path_buf());
    canonical_file
        .strip_prefix(&canonical_dir)
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|_| file_path.to_string())
}

/// Lexical cleanup for a relative query path: drop `.` segments and empty
/// segments (duplicate `/`). `..` segments are kept as-is — resolving them
/// lexically would be wrong in the presence of symlinks, and a parent-
/// escaping path legitimately matches no repo-relative scope.
fn normalize_relative(file_path: &str) -> String {
    if !file_path.contains("./") && !file_path.contains("//") {
        return file_path.to_string();
    }
    let cleaned: Vec<&str> = file_path
        .split('/')
        .filter(|seg| !seg.is_empty() && *seg != ".")
        .collect();
    cleaned.join("/")
}

/// Returns the shared memories directory in the project
pub fn memories_dir(dir: &Path) -> PathBuf {
    project_dir(dir).join("memories")
}

/// Returns the global configuration directory (platform-specific).
///
/// - macOS: `~/Library/Application Support/engramdb/`
/// - Linux: `$XDG_CONFIG_HOME/engramdb/` (default `~/.config/engramdb/`)
///
/// Holds the global registry and the global config file
/// ([`global_config_path`]). Respects `ENGRAMDB_CONFIG_DIR` env var for
/// testing isolation.
pub fn global_config_dir() -> Result<PathBuf> {
    if let Ok(path) = std::env::var("ENGRAMDB_CONFIG_DIR") {
        return Ok(PathBuf::from(path));
    }
    dirs::config_dir()
        .ok_or_else(|| StorageError::Validation("Could not determine config directory".to_string()))
        .map(|p| p.join("engramdb"))
}

/// Returns the path of the global, per-user config file:
/// `<global_config_dir>/config.toml`.
///
/// It holds settings that belong to the user rather than to one project —
/// today only `[daemon]`, because one daemon serves every project. A project's
/// own settings stay in `<project>/.engramdb/config.toml`. Follows
/// `ENGRAMDB_CONFIG_DIR` through [`global_config_dir`], so the test harness
/// redirects it with everything else.
pub fn global_config_path() -> Result<PathBuf> {
    Ok(global_config_dir()?.join("config.toml"))
}

/// Returns the global data directory (platform-specific).
///
/// - macOS: `~/Library/Application Support/engramdb/`
/// - Linux: `$XDG_DATA_HOME/engramdb/` (default `~/.local/share/engramdb/`)
///
/// Used for per-project personal memories and index environments.
pub fn global_data_dir() -> Result<PathBuf> {
    if let Ok(path) = std::env::var("ENGRAMDB_DATA_DIR") {
        return Ok(PathBuf::from(path));
    }
    dirs::data_dir()
        .ok_or_else(|| StorageError::Validation("Could not determine data directory".to_string()))
        .map(|p| p.join("engramdb"))
}

/// Returns the directory that holds hosted projects:
/// `<global_data_dir>/hosted/`.
///
/// A hosted project is a project with no checkout on this machine (always so
/// on a server); its store is `hosted_dir()/<id>/.engramdb/`, and
/// [`crate::project_id::compute_project_id`] returns `<id>` for that
/// directory. Nothing creates this directory yet; whatever does must create
/// it owner-only (`ensure_private_dir`), like `projects/`, because a hosted
/// project's shared memories live under it.
pub fn hosted_dir() -> Result<PathBuf> {
    Ok(global_data_dir()?.join(crate::project_id::HOSTED_DIR_NAME))
}

/// Returns the directory of the hosted project `project_id`:
/// `<global_data_dir>/hosted/<project_id>/`.
///
/// Refuses an id that is not canonical (sixteen lowercase hex digits), so a
/// caller cannot build a path outside `hosted/` from an id it was sent, and
/// the directory it names is one the hosted-id rule recognizes.
pub fn hosted_project_dir(project_id: &str) -> Result<PathBuf> {
    if !crate::project_id::is_canonical_project_id(project_id) {
        return Err(StorageError::Validation(format!(
            "not a project id (16 lowercase hex digits): {project_id:?}"
        )));
    }
    Ok(hosted_dir()?.join(project_id))
}

/// Returns the model cache directory.
///
/// Resolution order:
/// 1. `ENGRAMDB_MODEL_CACHE_DIR` if set (used verbatim — lets tests point at a
///    throwaway dir so model-presence assertions don't depend on whatever the
///    developer happens to have cached, mirroring `ENGRAMDB_DATA_DIR`).
/// 2. Platform cache dir otherwise:
///    - macOS: `~/Library/Caches/engramdb/models/`
///    - Linux: `$XDG_CACHE_HOME/engramdb/models/` (default `~/.cache/engramdb/models/`)
///
/// Used for embedding models, reranker models, and NLI models.
pub fn model_cache_dir() -> Result<PathBuf> {
    if let Ok(path) = std::env::var("ENGRAMDB_MODEL_CACHE_DIR") {
        return Ok(PathBuf::from(path));
    }
    dirs::cache_dir()
        .ok_or_else(|| StorageError::Validation("Could not determine cache directory".to_string()))
        .map(|p| p.join("engramdb").join("models"))
}

/// Returns the dashboard's layout cache directory.
///
/// 1. `ENGRAMDB_DASHBOARD_CACHE_DIR` if set (used verbatim; tests and the
///    browser bench point it at a throwaway dir, mirroring
///    `ENGRAMDB_MODEL_CACHE_DIR`).
/// 2. `<platform cache dir>/engramdb/dashboard/layouts/` otherwise.
///
/// Holds `engramdb dashboard`'s computed graph layouts (positions only, no
/// memory text): the dashboard's one write outside a store, never under a
/// store, `.engramdb/` or the data dir (`engram-dashboard`'s `layout::cache`).
pub fn dashboard_layout_cache_dir() -> Result<PathBuf> {
    if let Ok(path) = std::env::var("ENGRAMDB_DASHBOARD_CACHE_DIR") {
        return Ok(PathBuf::from(path));
    }
    dirs::cache_dir()
        .ok_or_else(|| StorageError::Validation("Could not determine cache directory".to_string()))
        .map(|p| p.join("engramdb").join("dashboard").join("layouts"))
}

/// Whether EngramDB is in offline mode (`ENGRAMDB_OFFLINE` set to a truthy
/// value: `1`, `true`, `yes`, or `on`, case-insensitive).
///
/// In offline mode the model loaders refuse to hit the network: a model that
/// isn't already in [`model_cache_dir`] fails fast instead of being downloaded.
/// Combined with `ENGRAMDB_MODEL_CACHE_DIR` this makes model *presence*
/// deterministic in tests regardless of what the developer has cached.
pub fn offline_enabled() -> bool {
    matches!(
        std::env::var("ENGRAMDB_OFFLINE")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// Whether a HuggingFace Hub repo is already present in [`model_cache_dir`].
///
/// Checks the hf-hub cache layout (`<cache>/models--<org>--<repo>/snapshots/`),
/// which is the layout `hf-hub` writes. Used by the
/// model loaders to decide, in [`offline_enabled`] mode, whether a load can be
/// served from cache or would require a (forbidden) download.
pub fn hf_repo_cached(repo_id: &str) -> bool {
    let Ok(cache_dir) = model_cache_dir() else {
        return false;
    };
    let repo_dir = cache_dir.join(format!("models--{}", repo_id.replace('/', "--")));
    // A fully-pulled repo has at least one snapshot revision with files in it.
    match std::fs::read_dir(repo_dir.join("snapshots")) {
        Ok(mut entries) => entries.any(|e| e.is_ok()),
        Err(_) => false,
    }
}

/// Create a per-store data directory owner-only, or tighten an existing one.
///
/// `<data>/projects/<id>/`, `<data>/groups/<id>/` and `<data>/global/` hold
/// conversation-derived data: personal memories, the `conversations` table
/// (first prompts and summaries verbatim), the usage tables and the
/// transcript copies. Created with the umask default they were readable by
/// every local account; only `transcripts/` inside was ever restricted.
///
/// - Missing: created `0700` (parents with the default mode — the data-dir
///   root is deliberately left alone, `ENGRAMDB_DATA_DIR` may point at a
///   directory the user keeps for other reasons).
/// - Exists, owned by this user, with group/other bits: tightened to `0700`.
///   A failure to tighten is a warning, never an error.
/// - Owned by someone else, or not a directory: left as it is. The opens that
///   follow report whatever is wrong with it.
///
/// Only the writable opens and the write lock call this; a read-only open
/// changes no mode. One `lstat` when there is nothing to do. No-op off unix.
pub fn ensure_private_dir(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
        match std::fs::symlink_metadata(path) {
            Ok(meta) => {
                let loose = meta.mode() & 0o077 != 0;
                // SAFETY: `geteuid` has no preconditions and cannot fail.
                let ours = meta.uid() == unsafe { libc::geteuid() };
                if meta.is_dir() && loose && ours {
                    if let Err(e) =
                        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700))
                    {
                        tracing::warn!(
                            "could not restrict {} to its owner ({e}); it stays mode {:o}",
                            path.display(),
                            meta.mode() & 0o777
                        );
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                if let Some(parent) = path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                match std::fs::DirBuilder::new().mode(0o700).create(path) {
                    Ok(()) => {}
                    // Lost a race with another process creating it: check it.
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                        return ensure_private_dir(path);
                    }
                    Err(e) => return Err(e.into()),
                }
            }
            Err(e) => return Err(e.into()),
        }
    }
    #[cfg(not(unix))]
    std::fs::create_dir_all(path)?;
    Ok(())
}

/// [`ensure_private_dir`] on the parent of `path` (a store's `lancedb/`
/// directory, whose parent is the store's data directory in every layout).
pub fn ensure_private_parent(path: &Path) -> Result<()> {
    match path.parent() {
        Some(parent) => ensure_private_dir(parent),
        None => Ok(()),
    }
}

/// What is wrong with a per-store data directory's permissions, if anything.
///
/// Read-only, for `doctor`: `None` when the directory is missing (nothing to
/// protect yet) or owner-only. Never changes a mode.
pub fn private_dir_problem(path: &Path) -> Option<String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let meta = std::fs::symlink_metadata(path).ok()?;
        if !meta.is_dir() {
            return Some(format!("{} is not a directory", path.display()));
        }
        // SAFETY: `geteuid` has no preconditions and cannot fail.
        let me = unsafe { libc::geteuid() };
        if meta.uid() != me {
            return Some(format!(
                "{} is owned by uid {}, not by the current user (uid {me})",
                path.display(),
                meta.uid()
            ));
        }
        if meta.mode() & 0o077 != 0 {
            return Some(format!(
                "{} is accessible by other accounts (mode {:o}); it holds personal memories, \
                 conversation summaries and transcript copies and should be 0700",
                path.display(),
                meta.mode() & 0o777
            ));
        }
        None
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        None
    }
}

/// Returns the personal project directory for a given project ID
pub fn personal_dir(project_id: &str) -> Result<PathBuf> {
    Ok(global_data_dir()?
        .join("projects")
        .join(project_id)
        .join("personal"))
}

/// Returns the personal memories directory for a given project ID
pub fn personal_memories_dir(project_id: &str) -> Result<PathBuf> {
    Ok(personal_dir(project_id)?.join("memories"))
}

/// Returns the transcript-archive directory for a given project ID.
///
/// **Deliberately in the global data dir, never under the project's
/// `.engramdb/`.** `.engramdb/memories/` is repo-adjacent and travels with a
/// `git clone` — the `.gitignore` written there covers only `state/` — so anything placed
/// inside it is liable to be committed. Session transcripts routinely contain
/// environment variables echoed by commands, keys pasted into chat, and the
/// contents of untracked files; committing them to a shared repository would
/// be a serious and hard-to-reverse leak. Archives therefore live beside
/// `personal/`, which is non-repo-adjacent for exactly the same reason.
pub fn transcript_archive_dir(project_id: &str) -> Result<PathBuf> {
    Ok(global_data_dir()?
        .join("projects")
        .join(project_id)
        .join("transcripts"))
}

/// Returns a project store's `lancedb/` path. The name is historical (the
/// index of 0.10 and earlier); the index now sits beside it in `db/`
/// ([`index_dir_for`]), and this path is the anchor both are found from.
pub fn lancedb_dir(project_id: &str) -> Result<PathBuf> {
    Ok(global_data_dir()?
        .join("projects")
        .join(project_id)
        .join("lancedb"))
}

/// Well-known project ID for the global memory store.
///
/// This is 16 characters (matching the project ID format) but starts with
/// underscores so it can never collide with a real SHA-256-derived hex ID.
pub const GLOBAL_PROJECT_ID: &str = "__global_store__";

/// Returns the root directory for the global memory store.
///
/// Layout mirrors a normal project:
///   `<global_data_dir>/global/.engramdb/memories/`
///   `<global_data_dir>/global/.engramdb/manifest.toml`
///   `<global_data_dir>/global/.engramdb/config.toml`
pub fn global_store_dir() -> Result<PathBuf> {
    Ok(global_data_dir()?.join("global"))
}

/// Returns the global store's `lancedb/` path (see [`lancedb_dir`]).
pub fn global_lancedb_dir() -> Result<PathBuf> {
    Ok(global_data_dir()?.join("global").join("lancedb"))
}

/// Returns the root directory for a named group memory store.
///
/// A *group store* is the generalization of the global store: an ordinary
/// machine-local `MemoryStore` shared by a set of subscribed projects. Each
/// group lives under `<global_data_dir>/groups/<group_id>/` and mirrors a
/// normal project layout (`.engramdb/memories/`, `manifest.toml`, …) so every
/// `MemoryStore` method works unchanged.
pub fn group_store_dir(group_id: &str) -> Result<PathBuf> {
    Ok(global_data_dir()?.join("groups").join(group_id))
}

/// Returns a group store's `lancedb/` path (see [`lancedb_dir`]).
pub fn group_lancedb_dir(group_id: &str) -> Result<PathBuf> {
    Ok(global_data_dir()?
        .join("groups")
        .join(group_id)
        .join("lancedb"))
}

/// The per-machine data directory of a store: `projects/<id>/` for a
/// project, `global/` for the global store, `groups/<id>/` for a group. It
/// holds the store's `lancedb/` and everything else that describes this
/// machine's copy rather than the shared memories.
pub fn store_data_dir(store_id: &str) -> Result<PathBuf> {
    if store_id == GLOBAL_PROJECT_ID {
        global_store_dir()
    } else if is_group_id(store_id) {
        group_store_dir(store_id)
    } else {
        Ok(global_data_dir()?.join("projects").join(store_id))
    }
}

/// Name of the file, beside a store's `lancedb/`, that records the state of
/// this machine's index (schema and normalizer stamps, the embedding
/// fingerprint, the memory count). See [`crate::index_state`].
pub const INDEX_STATE_FILE: &str = "index_state.toml";

/// Path of a store's [`INDEX_STATE_FILE`] (see [`store_data_dir`]).
pub fn index_state_path(store_id: &str) -> Result<PathBuf> {
    Ok(store_data_dir(store_id)?.join(INDEX_STATE_FILE))
}

/// Compute a stable group ID from a human-readable group name.
///
/// The ID is 16 characters (matching the project ID width) but carries a
/// `__g_` prefix so it can *never* collide with a real 16-hex project ID (hex
/// digits never start with `_`) nor with [`GLOBAL_PROJECT_ID`] (`__global…`).
/// [`is_group_id`] recognizes it by that prefix.
///
/// The name is trimmed and lowercased before hashing, so `"Backend Family"`,
/// `" backend family "`, and `"backend family"` all resolve to the same group
/// — group identity is name-based and case/whitespace-insensitive, like a
/// slug. Twelve hex chars (6 bytes of SHA-256) follow the 4-char prefix for a
/// total width of 16.
pub fn compute_group_id(name: &str) -> String {
    let normalized = name.trim().to_lowercase();
    let mut hasher = Sha256::new();
    hasher.update(normalized.as_bytes());
    let result = hasher.finalize();
    // Format the leading bytes explicitly rather than via `{:x}`: sha2 0.11's
    // `finalize` returns a `hybrid_array::Array` that no longer implements
    // `LowerHex` (see `project_id::hash_string`). Six bytes → twelve hex chars.
    let hex = engram_types::hex::lower_hex(&result[..6]);
    format!("__g_{hex}")
}

/// Whether `id` is a group store ID (as produced by [`compute_group_id`]).
pub fn is_group_id(id: &str) -> bool {
    id.starts_with("__g_")
}

/// Whether `id` is *exactly* a group id [`compute_group_id`] can produce:
/// `__g_` followed by twelve lowercase hex digits. [`is_group_id`] checks
/// only the prefix, which is enough for an id this binary computed; an id
/// read from a file someone else wrote (a memory edge's `store`) must pass
/// this before it reaches [`group_store_dir`], or `__g_/../..` names an
/// arbitrary directory.
pub fn is_canonical_group_id(id: &str) -> bool {
    id.strip_prefix("__g_").is_some_and(|hex| {
        hex.len() == 12 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    })
}

/// Whether `id` is a well-formed store id: [`GLOBAL_PROJECT_ID`], a
/// canonical group id ([`is_canonical_group_id`]), or a 16-hex-digit
/// project id. Anything else must be refused before it is used to find a
/// store on disk.
pub fn is_canonical_store_id(id: &str) -> bool {
    id == GLOBAL_PROJECT_ID
        || is_canonical_group_id(id)
        || (id.len() == 16 && id.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// Returns the global registry path (`<global_config_dir>/registry.json`).
///
/// Respects `ENGRAMDB_REGISTRY_PATH` env var for testing isolation.
pub fn registry_path() -> Result<PathBuf> {
    if let Ok(path) = std::env::var("ENGRAMDB_REGISTRY_PATH") {
        return Ok(PathBuf::from(path));
    }
    Ok(global_config_dir()?.join("registry.json"))
}

/// Returns the memory file path for a given memory ID
/// Note: This function tries to find the memory in both shared and personal directories
/// by checking for files that start with the given ID prefix.
pub async fn memory_path(dir: &Path, id: &str) -> Option<PathBuf> {
    // Try shared memories first
    let shared_dir = memories_dir(dir);
    if let Some(path) = find_memory_in_dir(&shared_dir, id).await {
        return Some(path);
    }

    // Try personal memories
    // We need to compute project_id to find personal dir
    // For simplicity, we'll use the compute_project_id from project_id module
    use crate::project_id::compute_project_id;
    let project_id = compute_project_id(dir);
    if let Ok(personal_dir) = personal_memories_dir(&project_id) {
        return find_memory_in_dir(&personal_dir, id).await;
    }
    None
}

/// Helper function to find a memory file by ID prefix in a directory.
///
/// Handles both old (`<uuid>.md`) and new (`<slug>_<uuid>.md`) filename formats.
///
/// Matching strategy:
/// 1. Extract the UUID part from each `.md` file's stem and check for exact or
///    prefix match. Any other file is not a memory: an editor's backup of one
///    (`<slug>_<uuid>.md~`, `.bak`, `.swp`) carries the same id.
/// 2. If exactly one match is found, return it.
/// 3. If multiple matches are found, return `None` (ambiguous).
/// 4. If no matches are found, or `id` is blank (a prefix of every id),
///    return `None`.
pub async fn find_memory_in_dir(dir: &Path, id: &str) -> Option<PathBuf> {
    if id.trim().is_empty() || !dir.exists() {
        return None;
    }

    let Ok(mut entries) = async_fs::read_dir(dir).await else {
        return None;
    };

    let mut prefix_matches: Vec<PathBuf> = Vec::new();

    while let Ok(Some(entry)) = entries.next_entry().await {
        let path = entry.path();
        // Memory files only: an editor's `<id>.bak` has the same stem.
        if path.extension().and_then(|s| s.to_str()) != Some("md") {
            continue;
        }
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
            if super::memory_file::stem_matches_id_prefix(stem, id) {
                let id_part = super::memory_file::extract_id_from_stem(stem);
                if id_part == id {
                    // Exact match — return immediately, no ambiguity.
                    return Some(path);
                }
                prefix_matches.push(path);
            }
        }
    }

    // Only return a prefix match if it's unambiguous (exactly one match).
    if prefix_matches.len() == 1 {
        return prefix_matches.into_iter().next();
    }

    None
}

/// The folder a store's index lives in, given the store's `lancedb/`
/// folder path: the `db/` folder beside it. A read-only probe checks this
/// folder, never `lancedb/` itself (an older release's, no longer read).
pub fn index_dir_for(lancedb_dir: &Path) -> PathBuf {
    crate::backend::index_dir(lancedb_dir)
}

/// Whether `<data>/projects/<id>/` still holds data that exists nowhere else.
///
/// `dir` is the project data directory, not the memories dir. An unreadable
/// directory counts as holding something: the alternative is deleting blind.
///
/// Two payloads qualify, and the test is the same for both — *is this the only
/// copy?*
///
/// - `personal/memories/*.md`, which have no counterpart in any project tree,
///   and the `*.md.duplicate` files moved aside there: other text under the
///   same id, and the only copy of it.
/// - `transcripts/*.jsonl.zst`. Claude Code prunes its own transcripts, which
///   is the entire reason [`crate::transcript_archive`] takes a copy at
///   `SessionEnd`; by the time a sweep runs, the archive is routinely the last
///   surviving copy of the conversation behind a memory's provenance.
/// - `db/conversations` (and `lancedb/conversations.lance`, which 0.12 no
///   longer reads but 0.11 can still copy). Everything else in the index
///   rebuilds from the `.md` files, but this table's `summary_vec` holds
///   curated per-session summaries that a human or an agent wrote. Nothing
///   else stores them — the ledger deliberately carries no summary — which
///   is why `reindex --archive-only` reads them off the table and puts them
///   back rather than regenerating them. Two ordinary configurations reach a state
///   with summaries and no transcripts to imply them: `[harvest] archive =
///   false`, and any project old enough for archive eviction to have run.
///   Presence of the table is enough to retain; counting rows would mean
///   opening an index on a path a sweep is about to delete, and over-retaining
///   is the safe direction here.
///
/// This is the single predicate behind every "may I remove this data
/// directory?" decision — `ops::projects::prune_stale_projects`, its orphan
/// sweep, `ops::projects::delete_project`, `doctor`'s orphan count, and
/// `worktree::consolidate_worktree_into_main`. They must agree: a directory one
/// of them retains and another deletes is a data-loss bug, and a directory
/// prune retains but doctor still counts as reclaimable is a warning the user
/// can never clear. **Anything added under `<data>/projects/<id>/` that is not
/// rebuildable from the project tree has to be added here too**, or the next
/// sweep silently eats it.
///
/// **Declared loss.** The telemetry tables (`db/telemetry`: `memory_events`,
/// the `memory_usage` rollup, `hook_events`) are *not* protected, by decision:
/// retaining them would keep the data directory of every abandoned project
/// that ever recorded a hook. Deleting a project's checkouts therefore costs
/// its usage counts and hook stats. A missing registry row alone does not say
/// that a project is gone, so the sweeps ask `store::data_dir_use` first: no
/// sweep takes the directory of a recorded checkout that is still there, and
/// the unattended one also keeps a directory that records no checkout, or
/// that was used within the last 30 days
/// (`ops::projects::prune_unattended`).
pub async fn holds_irreplaceable_data(dir: &Path) -> bool {
    let personal = dir.join("personal").join("memories");
    holds_files_with_extension(&personal, "md").await
        || holds_files(&personal, crate::store::is_set_aside).await
        || holds_files_with_extension(&dir.join("transcripts"), transcript_archive::ARCHIVE_EXT)
            .await
        || CONVERSATION_INDEXES
            .iter()
            .any(|rel| dir.join(rel).try_exists().unwrap_or(true))
}

/// Where a store's harvest index is, relative to its data directory: the
/// LMDB `db/conversations/` environment, and the LanceDB `conversations`
/// table an older release left. That table is no longer read, but it holds
/// curated summaries that engramdb 0.11 can still import, so it keeps the
/// directory too. `conversation_index_paths_name_both_backends` holds the
/// list to the index's own path.
const CONVERSATION_INDEXES: [&str; 2] = ["lancedb/conversations.lance", "db/conversations"];

/// Whether a directory holds at least one file with the given extension.
///
/// A read error other than "not found" counts as `true`: EACCES or a dead
/// mount must not read as "nothing of value here".
pub(crate) async fn holds_files_with_extension(dir: &Path, ext: &str) -> bool {
    // `ARCHIVE_EXT` is `jsonl.zst`, a compound suffix that `Path::extension`
    // reports as just `zst`, so match on the file name rather than the parsed
    // extension.
    holds_files(dir, |name| {
        name.strip_suffix(ext)
            .is_some_and(|stem| stem.ends_with('.') && stem.len() > 1)
    })
    .await
}

/// Whether a directory holds at least one file whose name `matches`; a read
/// error counts as in [`holds_files_with_extension`].
async fn holds_files(dir: &Path, matches: impl Fn(&str) -> bool) -> bool {
    match tokio::fs::read_dir(dir).await {
        Ok(mut entries) => {
            while let Ok(Some(entry)) = entries.next_entry().await {
                if entry.file_name().to_str().is_some_and(&matches) {
                    return true;
                }
            }
            false
        }
        Err(e) => e.kind() != std::io::ErrorKind::NotFound,
    }
}

/// Remove a project data directory unless it still holds irreplaceable data.
///
/// Returns whether it was removed. Personal memories and archived transcripts
/// exist *only* here — there is no copy in any project tree — and no caller can
/// prove the directory is theirs alone: a project ID derived from a git remote
/// is shared by every clone of that remote, and the registry keeps one row per
/// ID, so a sibling clone is structurally invisible.
///
/// A retained directory is kept **whole**, index included. Reclaiming just the
/// index looks free — it rebuilds from the `.md` files — but the directory is
/// being retained precisely because something may still be using it, and an
/// unregistered sibling's index would then be wiped on every sweep, leaving a
/// healthy project silently unsearchable until someone re-embedded it by hand.
pub async fn reclaim_project_data_dir(dir: &Path) -> Reclaim {
    if holds_irreplaceable_data(dir).await {
        return Reclaim::Retained;
    }
    match tokio::fs::remove_dir_all(dir).await {
        Ok(()) => Reclaim::Removed,
        Err(e) => Reclaim::Failed(e.to_string()),
    }
}

/// What [`reclaim_project_data_dir`] did.
///
/// Three outcomes, not two. A `bool` collapsed `Retained` and `Failed` into
/// one `false`, and every caller read that as `Retained` — so an orphan
/// directory that `remove_dir_all` could not unlink (owned by another uid
/// after a `sudo` run, an NFS silly-rename, an immutable file) was reported
/// to the user as "kept because it holds personal memories" it did not have,
/// while `doctor` went on counting it as reclaimable. Telling someone the
/// wrong reason for an outcome is worse than telling them nothing: it sends
/// them looking for memories that were never there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reclaim {
    /// The directory was removed.
    Removed,
    /// Kept deliberately: it still holds data with no other copy.
    Retained,
    /// Removal was attempted and failed. Carries the error, because "it
    /// failed" with no reason is not something a user can act on.
    Failed(String),
}

impl Reclaim {
    /// Whether the directory is gone.
    pub fn removed(&self) -> bool {
        matches!(self, Reclaim::Removed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // A data directory holding only archived transcripts must survive a sweep.
    // Claude Code prunes its own transcripts, so by the time prune runs the
    // archive is routinely the last copy of the conversation a memory cites —
    // and it lives beside `personal/` in the very directory being reclaimed.
    #[tokio::test]
    async fn transcripts_alone_keep_a_data_directory() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("proj");
        let transcripts = dir.join("transcripts");
        tokio::fs::create_dir_all(&transcripts).await.unwrap();
        tokio::fs::write(
            transcripts.join(format!("abc123.{}", transcript_archive::ARCHIVE_EXT)),
            b"z",
        )
        .await
        .unwrap();

        assert!(holds_irreplaceable_data(&dir).await);
        assert_eq!(reclaim_project_data_dir(&dir).await, Reclaim::Retained);
        assert!(
            dir.exists(),
            "prune destroyed the only copy of a transcript"
        );
    }

    // Derived data alone is reclaimable — otherwise a genuinely dead project's
    // index would pin disk forever and `doctor`'s orphan warning could never
    // be cleared.
    #[tokio::test]
    async fn a_directory_with_only_derived_data_is_reclaimed() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("proj");
        tokio::fs::create_dir_all(dir.join("lancedb"))
            .await
            .unwrap();
        // An empty archive dir is not a reason to keep anything.
        tokio::fs::create_dir_all(dir.join("transcripts"))
            .await
            .unwrap();

        assert!(!holds_irreplaceable_data(&dir).await);
        assert_eq!(reclaim_project_data_dir(&dir).await, Reclaim::Removed);
        assert!(!dir.exists());
    }

    // The harvest index keeps the directory, and so does the index table
    // an older release left (0.11 can still import its summaries).
    #[tokio::test]
    async fn either_backends_conversation_index_keeps_a_data_directory() {
        for rel in CONVERSATION_INDEXES {
            let tmp = tempfile::tempdir().unwrap();
            let dir = tmp.path().join("proj");
            tokio::fs::create_dir_all(dir.join(rel)).await.unwrap();
            assert!(holds_irreplaceable_data(&dir).await, "{rel}");
            assert_eq!(reclaim_project_data_dir(&dir).await, Reclaim::Retained);
        }
    }

    #[test]
    fn conversation_index_paths_name_both_backends() {
        let dir = Path::new("/data/projects/p");
        let lance = dir.join("lancedb");
        let own = crate::index::conversations::ConversationIndex::table_path_in(&lance);
        assert!(
            CONVERSATION_INDEXES.iter().any(|rel| dir.join(rel) == own),
            "{} is not in CONVERSATION_INDEXES",
            own.display()
        );
    }

    // A removal that FAILS is not retention. The two shared one `false`, and
    // every caller read it as retention — so an orphan nobody could unlink was
    // reported as "kept because it holds personal memories" it did not have.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_failed_removal_is_not_reported_as_retention() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = tempfile::tempdir().unwrap();
        let parent = tmp.path().join("parent");
        let dir = parent.join("proj");
        // Derived data only: nothing here is a reason to retain.
        tokio::fs::create_dir_all(dir.join("lancedb"))
            .await
            .unwrap();

        // A read-only PARENT is what blocks the unlink; the directory itself
        // stays readable so `holds_irreplaceable_data` still answers "no".
        let set_mode = |mode: u32| {
            let mut perms = std::fs::metadata(&parent).unwrap().permissions();
            perms.set_mode(mode);
            std::fs::set_permissions(&parent, perms).unwrap();
        };
        set_mode(0o500);
        let blocked = std::fs::create_dir(parent.join("probe")).is_err();

        let outcome = reclaim_project_data_dir(&dir).await;
        set_mode(0o755);

        // Root ignores the mode bits; CI runs as a normal user.
        if blocked {
            assert!(
                matches!(outcome, Reclaim::Failed(_)),
                "an unlink failure must be distinguishable from a deliberate keep: {outcome:?}"
            );
            assert!(dir.exists());
        }
    }

    // `ARCHIVE_EXT` is a compound suffix (`jsonl.zst`). `Path::extension`
    // reports only `zst`, so a naive extension match would also retain a
    // directory holding unrelated `.zst` files — and, worse, an exact-suffix
    // match without the dot check would treat a file literally named
    // `jsonl.zst` as an archive.
    #[tokio::test]
    async fn only_real_archive_names_count() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("proj");
        let transcripts = dir.join("transcripts");
        tokio::fs::create_dir_all(&transcripts).await.unwrap();
        tokio::fs::write(transcripts.join("scratch.zst"), b"z")
            .await
            .unwrap();
        tokio::fs::write(transcripts.join("session.jsonl"), b"z")
            .await
            .unwrap();
        assert!(!holds_irreplaceable_data(&dir).await);

        tokio::fs::write(transcripts.join("s1.jsonl.zst"), b"z")
            .await
            .unwrap();
        assert!(holds_irreplaceable_data(&dir).await);
    }

    // An unreadable directory counts as holding something: the alternative is
    // deleting blind on a transient EACCES or a dead mount.
    #[cfg(unix)]
    #[tokio::test]
    async fn an_unreadable_archive_dir_is_not_read_as_empty() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("proj");
        let transcripts = dir.join("transcripts");
        tokio::fs::create_dir_all(&transcripts).await.unwrap();

        let set_mode = |mode: u32| {
            let mut perms = std::fs::metadata(&transcripts).unwrap().permissions();
            perms.set_mode(mode);
            std::fs::set_permissions(&transcripts, perms).unwrap();
        };
        set_mode(0o000);

        // Root ignores the mode bits, so there is no unreadable directory to
        // observe — skip rather than assert something this environment cannot
        // produce. (CI containers routinely run as root.)
        let denied = tokio::fs::read_dir(&transcripts).await.is_err();
        let held = holds_irreplaceable_data(&dir).await;
        set_mode(0o755);

        if denied {
            assert!(held, "an unreadable directory must not read as empty");
        }
    }

    #[test]
    fn test_project_dir() {
        let path = Path::new("/tmp/my_project");
        let result = project_dir(path);
        assert_eq!(result, PathBuf::from("/tmp/my_project/.engramdb"));
    }

    // Scope matching is purely textual, so the natural relative spellings
    // (`./src/...`, doubled slashes) must be normalized or they silently
    // match no repo-relative scope at all.
    #[test]
    fn test_relativize_path_normalizes_relative_spellings() {
        let project = Path::new("/nonexistent/project");
        assert_eq!(
            relativize_path("./src/api/auth.rs", project),
            "src/api/auth.rs"
        );
        assert_eq!(
            relativize_path("src//api/auth.rs", project),
            "src/api/auth.rs"
        );
        assert_eq!(
            relativize_path("src/./api/auth.rs", project),
            "src/api/auth.rs"
        );
        // Plain relative paths pass through untouched.
        assert_eq!(
            relativize_path("src/api/auth.rs", project),
            "src/api/auth.rs"
        );
        // A dot inside a segment name is not a `.` segment.
        assert_eq!(relativize_path("x./y", project), "x./y");
        // `..` is preserved (matches no repo-relative scope, by design).
        assert_eq!(relativize_path("../other/f.rs", project), "../other/f.rs");
    }

    #[test]
    fn test_memories_dir() {
        let path = Path::new("/tmp/my_project");
        let result = memories_dir(path);
        assert_eq!(result, PathBuf::from("/tmp/my_project/.engramdb/memories"));
    }

    // Suffix assertions use component-wise `Path::ends_with` (like
    // `test_model_cache_dir_default_when_unset` below), NOT a stringified
    // comparison against a forward-slash literal — Windows renders these
    // paths with backslashes, so the string form fails there.
    #[test]
    fn test_personal_dir() {
        let result = personal_dir("abc123").unwrap();
        assert!(result.ends_with("projects/abc123/personal"), "{result:?}");
    }

    #[test]
    fn test_personal_memories_dir() {
        let result = personal_memories_dir("abc123").unwrap();
        assert!(result.ends_with("personal/memories"), "{result:?}");
    }

    #[test]
    fn test_lancedb_dir() {
        let result = lancedb_dir("abc123").unwrap();
        assert!(result.ends_with("projects/abc123/lancedb"), "{result:?}");
    }

    // Group store paths mirror the global-store layout under `groups/<id>/`.
    // Suffix assertions are component-wise (`Path::ends_with`) so they hold on
    // Windows, exactly like `test_lancedb_dir` above.
    #[test]
    fn test_group_store_dir() {
        let result = group_store_dir("__g_abc123def456").unwrap();
        assert!(result.ends_with("groups/__g_abc123def456"), "{result:?}");
    }

    #[test]
    fn test_group_lancedb_dir() {
        let result = group_lancedb_dir("__g_abc123def456").unwrap();
        assert!(
            result.ends_with("groups/__g_abc123def456/lancedb"),
            "{result:?}"
        );
    }

    #[test]
    fn test_compute_group_id_shape() {
        let id = compute_group_id("Backend Family");
        assert_eq!(id.len(), 16, "group id must be 16 chars: {id}");
        assert!(id.starts_with("__g_"), "group id must be prefixed: {id}");
        // The 12 chars after the prefix are lowercase hex.
        assert!(id[4..].chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn test_compute_group_id_stable_and_normalized() {
        // Stable across calls, and case/whitespace-insensitive (name-based
        // identity, like a slug).
        let base = compute_group_id("Backend Family");
        assert_eq!(base, compute_group_id("Backend Family"));
        assert_eq!(base, compute_group_id("  backend family  "));
        assert_eq!(base, compute_group_id("BACKEND FAMILY"));
        // A different name must produce a different id.
        assert_ne!(base, compute_group_id("Frontend Family"));
    }

    #[test]
    fn test_is_group_id() {
        assert!(is_group_id(&compute_group_id("anything")));
        assert!(is_group_id("__g_0123456789ab"));
        assert!(!is_group_id("abc123def4567890")); // real 16-hex project id
        assert!(!is_group_id(GLOBAL_PROJECT_ID)); // the global store is not a group
    }

    #[test]
    fn canonical_store_ids_refuse_anything_path_like() {
        assert!(is_canonical_group_id(&compute_group_id("anything")));
        assert!(is_canonical_store_id(&compute_group_id("anything")));
        assert!(is_canonical_store_id(GLOBAL_PROJECT_ID));
        assert!(is_canonical_store_id("0123456789abcdef"));
        for bad in [
            "__g_/../../../../etc",
            "__g_..",
            "__g_0123456789AB",
            "__g_0123456789abc",
            "__g_0123456789a",
            "../0123456789abc",
            "0123456789abcdeg",
            "",
            "__global_store__/..",
        ] {
            assert!(!is_canonical_store_id(bad), "{bad:?}");
        }
    }

    #[test]
    fn test_global_data_dir() {
        let result = global_data_dir().unwrap();
        assert!(result.exists() || !result.to_string_lossy().is_empty());
    }

    #[test]
    fn test_model_cache_dir_env_override() {
        // `ENGRAMDB_MODEL_CACHE_DIR` wins over the platform cache dir and is used
        // verbatim. Safe to mutate the process env here: nextest runs each test
        // in its own process, and the var is unset elsewhere.
        std::env::set_var("ENGRAMDB_MODEL_CACHE_DIR", "/tmp/engramdb-override");
        assert_eq!(
            model_cache_dir().unwrap(),
            PathBuf::from("/tmp/engramdb-override")
        );
        std::env::remove_var("ENGRAMDB_MODEL_CACHE_DIR");
    }

    #[test]
    fn test_model_cache_dir_default_when_unset() {
        std::env::remove_var("ENGRAMDB_MODEL_CACHE_DIR");
        let result = model_cache_dir().unwrap();
        assert!(result.ends_with("engramdb/models"));
    }

    #[test]
    fn test_offline_enabled_truthy_and_falsy() {
        for truthy in ["1", "true", "TRUE", "Yes", "on", " on "] {
            std::env::set_var("ENGRAMDB_OFFLINE", truthy);
            assert!(offline_enabled(), "{truthy:?} should be offline");
        }
        for falsy in ["0", "false", "no", "off", ""] {
            std::env::set_var("ENGRAMDB_OFFLINE", falsy);
            assert!(!offline_enabled(), "{falsy:?} should not be offline");
        }
        std::env::remove_var("ENGRAMDB_OFFLINE");
        assert!(!offline_enabled(), "unset should not be offline");
    }

    #[test]
    fn test_hf_repo_cached_detects_snapshot_layout() {
        use tempfile::TempDir;
        let cache = TempDir::new().unwrap();
        std::env::set_var("ENGRAMDB_MODEL_CACHE_DIR", cache.path());

        // Absent → not cached.
        assert!(!hf_repo_cached("Some/Repo"));

        // hf-hub layout: <cache>/models--Some--Repo/snapshots/<rev>/file
        let snap = cache
            .path()
            .join("models--Some--Repo")
            .join("snapshots")
            .join("abc123");
        std::fs::create_dir_all(&snap).unwrap();
        std::fs::write(snap.join("model.onnx"), b"x").unwrap();
        assert!(hf_repo_cached("Some/Repo"));

        std::env::remove_var("ENGRAMDB_MODEL_CACHE_DIR");
    }

    #[tokio::test]
    async fn test_find_memory_in_dir_with_exact_match() {
        use tempfile::TempDir;

        let temp_dir = TempDir::new().unwrap();
        let test_id = "abc123";
        let file_path = temp_dir.path().join(format!("{}.md", test_id));
        tokio::fs::write(&file_path, "test content").await.unwrap();

        let result = find_memory_in_dir(temp_dir.path(), test_id).await;
        assert!(result.is_some());
        assert_eq!(result.unwrap(), file_path);
    }

    #[tokio::test]
    async fn test_find_memory_in_dir_with_prefix_match() {
        use tempfile::TempDir;

        let temp_dir = TempDir::new().unwrap();
        let full_id = "abc123-456-789";
        let file_path = temp_dir.path().join(format!("{}.md", full_id));
        tokio::fs::write(&file_path, "test content").await.unwrap();

        let result = find_memory_in_dir(temp_dir.path(), "abc").await;
        assert!(result.is_some());
        assert_eq!(result.unwrap(), file_path);
    }

    /// An editor's backup carries the memory's id in its name. `update -e`
    /// opened it instead of the memory whenever the directory listed it
    /// first (ST-4).
    #[tokio::test]
    async fn find_memory_in_dir_never_returns_a_file_that_is_not_md() {
        let temp_dir = tempfile::tempdir().unwrap();
        let id = "0190aaaa-bbbb-7ccc-8ddd-000000000001";
        for backup in ["md~", "bak", "md.swp"] {
            let path = temp_dir.path().join(format!("title_{id}.{backup}"));
            async_fs::write(&path, "backup").await.unwrap();
        }
        // Alone, so no directory order can hide the mistake.
        assert_eq!(find_memory_in_dir(temp_dir.path(), id).await, None);
        assert_eq!(find_memory_in_dir(temp_dir.path(), "0190aaaa").await, None);

        let memory = temp_dir.path().join(format!("title_{id}.md"));
        async_fs::write(&memory, "memory").await.unwrap();
        assert_eq!(
            find_memory_in_dir(temp_dir.path(), id).await,
            Some(memory.clone())
        );
        assert_eq!(
            find_memory_in_dir(temp_dir.path(), "0190aaaa").await,
            Some(memory)
        );
    }

    #[tokio::test]
    async fn test_find_memory_in_dir_not_found() {
        use tempfile::TempDir;

        let temp_dir = TempDir::new().unwrap();
        let result = find_memory_in_dir(temp_dir.path(), "nonexistent").await;
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn test_find_memory_in_dir_nonexistent_dir() {
        use std::path::Path;

        let nonexistent_path = Path::new("/nonexistent/directory");
        let result = find_memory_in_dir(nonexistent_path, "test").await;
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn test_find_memory_in_dir_ambiguous_prefix_returns_none() {
        use tempfile::TempDir;

        let temp_dir = TempDir::new().unwrap();
        // Create two files that share the prefix "abc"
        let file1 = temp_dir.path().join("abc-111.md");
        let file2 = temp_dir.path().join("abc-222.md");
        tokio::fs::write(&file1, "content 1").await.unwrap();
        tokio::fs::write(&file2, "content 2").await.unwrap();

        // Searching for "abc" should return None because of ambiguity
        let result = find_memory_in_dir(temp_dir.path(), "abc").await;
        assert!(
            result.is_none(),
            "Ambiguous prefix should return None, got {:?}",
            result
        );
    }

    #[tokio::test]
    async fn test_find_memory_in_dir_exact_match_over_prefix() {
        use tempfile::TempDir;

        let temp_dir = TempDir::new().unwrap();
        // Create files: "abc.md" (exact) and "abc-extra.md" (prefix)
        let exact_file = temp_dir.path().join("abc.md");
        let prefix_file = temp_dir.path().join("abc-extra.md");
        tokio::fs::write(&exact_file, "exact").await.unwrap();
        tokio::fs::write(&prefix_file, "prefix").await.unwrap();

        // Should return the exact match despite prefix matches existing
        let result = find_memory_in_dir(temp_dir.path(), "abc").await;
        assert_eq!(result, Some(exact_file));
    }

    #[cfg(unix)]
    fn mode_of(path: &Path) -> u32 {
        use std::os::unix::fs::PermissionsExt;
        std::fs::metadata(path).unwrap().permissions().mode() & 0o777
    }

    #[cfg(unix)]
    #[test]
    fn ensure_private_dir_creates_owner_only_and_leaves_the_parent_alone() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path().join("data");
        std::fs::create_dir(&root).unwrap();
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o755)).unwrap();
        let dir = root.join("projects").join("0123456789abcdef");

        assert_eq!(private_dir_problem(&dir), None, "missing is not a problem");
        ensure_private_dir(&dir).unwrap();
        assert_eq!(mode_of(&dir), 0o700);
        assert_eq!(
            mode_of(&root),
            0o755,
            "the data-dir root is not ours to change"
        );
        assert_eq!(private_dir_problem(&dir), None);

        // An existing loose one is reported, then tightened.
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        let problem = private_dir_problem(&dir).unwrap();
        // The message names the owner's uid too; the assertion does not
        // print it (CodeQL reads a printed uid as sensitive data in a log).
        assert!(problem.contains("755"), "the problem names the loose mode");
        assert_eq!(
            mode_of(&dir),
            0o755,
            "the doctor helper never changes a mode"
        );
        ensure_private_dir(&dir).unwrap();
        assert_eq!(mode_of(&dir), 0o700);
    }

    #[cfg(unix)]
    #[test]
    fn ensure_private_dir_does_not_follow_or_chmod_a_symlink() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::TempDir::new().unwrap();
        let elsewhere = tmp.path().join("elsewhere");
        std::fs::create_dir(&elsewhere).unwrap();
        std::fs::set_permissions(&elsewhere, std::fs::Permissions::from_mode(0o755)).unwrap();
        let link = tmp.path().join("link");
        std::os::unix::fs::symlink(&elsewhere, &link).unwrap();

        ensure_private_dir(&link).unwrap();
        assert_eq!(mode_of(&elsewhere), 0o755);
    }

    /// Only a memory file is found: not a backup beside it with the same
    /// stem, and nothing at all for a blank id.
    #[tokio::test]
    async fn find_memory_in_dir_ignores_other_files_and_blank_ids() {
        let tmp = tempfile::TempDir::new().unwrap();
        std::fs::write(tmp.path().join("abc-1.bak"), "old").unwrap();
        assert_eq!(find_memory_in_dir(tmp.path(), "abc-1").await, None);
        std::fs::write(tmp.path().join("abc-1.md"), "x").unwrap();
        assert_eq!(
            find_memory_in_dir(tmp.path(), "abc-1").await,
            Some(tmp.path().join("abc-1.md"))
        );
        assert_eq!(find_memory_in_dir(tmp.path(), "").await, None);
        assert_eq!(find_memory_in_dir(tmp.path(), " ").await, None);
    }
}
