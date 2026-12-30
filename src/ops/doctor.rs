//! Store health check operation.

use super::claude_code::PluginState;
use crate::storage::MemoryStore;
use anyhow::Result;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::fs as async_fs;

/// Result of a doctor/health check operation.
#[must_use]
#[derive(Debug, serde::Serialize)]
pub struct DoctorResult {
    /// Total memories in the index.
    pub indexed: usize,
    /// Total memory files on disk.
    pub on_disk: usize,
    /// IDs in index but missing from disk (stale index entries).
    pub stale_entries: Vec<String>,
    /// Files on disk but missing from index (orphaned files).
    pub orphaned_files: Vec<String>,
    /// IDs whose `.md` file no longer hashes to what the index row recorded —
    /// edited in place, or restored by git, with nothing updating the index.
    ///
    /// `None` means **not checked**, which is not the same as "none found" and
    /// must never be rendered as a clean result: the store predates schema
    /// 0.8.0 (no digests to compare), or it shares its project ID with another
    /// live checkout, where the two checkouts legitimately hold different bytes
    /// for the same id and mutual drift reports would be noise.
    pub drifted_entries: Option<Vec<String>>,
    /// IDs whose file exists but could not be read or hashed (permissions, I/O
    /// error, a FIFO left at the path).
    ///
    /// Neither stale nor orphaned nor drifted — and silently counted as clean
    /// if it had no home, which is the loss path this codebase requires to be
    /// declared rather than swallowed.
    pub undetermined: Vec<String>,
    /// Orphaned or drifted files that no longer parse, with the parser's
    /// reason — most often a merge-conflict marker in the hidden metadata
    /// block. Such a file is never rewritten (every write path reads it first
    /// and fails), so nothing in it is lost, but it is also invisible to every
    /// query until fixed by hand; naming the reason is what turns "orphaned"
    /// into something a user can act on. Checked for at most
    /// [`MAX_PARSE_PROBES`] files.
    pub unparseable: Vec<UnparseableFile>,
    /// Whether the store is healthy (no issues found).
    pub healthy: bool,
}

/// A memory file that exists but does not parse.
#[derive(Debug, Clone, serde::Serialize)]
pub struct UnparseableFile {
    pub id: String,
    pub error: String,
}

/// How many orphaned/drifted files `doctor` re-parses to explain them. Each
/// probe is two directory scans, so this bounds the cost on a store whose
/// whole index is stale (where the explanation is "reindex", not a per-file
/// reason).
pub const MAX_PARSE_PROBES: usize = 64;

/// Run a health check on the memory store.
///
/// Compares the index against actual memory files on disk to detect:
/// - Stale index entries: IDs in the index with no backing `.md` file
/// - Orphaned files: `.md` files not tracked in the index
/// - Drifted entries: files whose bytes no longer match the row's digest
pub async fn doctor(store: &MemoryStore) -> Result<DoctorResult> {
    let ids = store.list_ids().await?;
    let indexed = ids.len();

    let existing = store
        .batch_exists(&ids)
        .await
        .map_err(|e| anyhow::anyhow!("batch existence check failed: {}", e))?;
    // A row whose file another checkout of this project has is not stale.
    let held = store.held_elsewhere().await?;
    let stale_entries: Vec<String> = ids
        .iter()
        .filter(|id| !existing.contains(id.as_str()) && !held.covers(id))
        .cloned()
        .collect();

    // Scan disk for .md files not in the index
    let indexed_ids: std::collections::HashSet<&str> = ids.iter().map(|s| s.as_str()).collect();

    let mut on_disk = 0;
    let mut orphaned_files = Vec::new();

    let memories_dir = store.project_dir.join(".engramdb").join("memories");
    collect_orphans(
        &memories_dir,
        &indexed_ids,
        &mut on_disk,
        &mut orphaned_files,
    )
    .await;

    // Also check personal memories directory
    if let Ok(personal_dir) = crate::storage::paths::personal_memories_dir(&store.project_id) {
        collect_orphans(
            &personal_dir,
            &indexed_ids,
            &mut on_disk,
            &mut orphaned_files,
        )
        .await;
    }

    let (drifted_entries, undetermined) = check_content_drift(store).await;

    let mut unparseable = Vec::new();
    let mut probed = std::collections::HashSet::new();
    let probes = undetermined
        .iter()
        .chain(&orphaned_files)
        .chain(drifted_entries.iter().flatten())
        .filter(|id| probed.insert(id.as_str()))
        .take(MAX_PARSE_PROBES);
    for id in probes {
        let error = match store.read_memory_bytes(id).await {
            Ok(None) => None,
            // A byte that is not UTF-8 is why such a file is not indexed.
            Ok(Some(bytes)) => match std::str::from_utf8(&bytes) {
                Ok(text) => crate::storage::memory_file::parse_memory_file(text)
                    .err()
                    .map(|e| e.to_string()),
                Err(e) => Some(e.to_string()),
            },
            // A link in the file's place, no permission, too large.
            Err(e) => Some(format!("cannot be read: {e}")),
        };
        if let Some(error) = error {
            unparseable.push(UnparseableFile {
                id: id.clone(),
                error,
            });
        }
    }

    // `drifted_entries: None` is "not checked" and must not read as clean, so
    // it cannot contribute to `healthy` in either direction. `undetermined`
    // likewise: a file we could not read is not evidence of health.
    let healthy = stale_entries.is_empty()
        && orphaned_files.is_empty()
        && drifted_entries.as_ref().is_none_or(|d| d.is_empty())
        && undetermined.is_empty()
        && unparseable.is_empty();

    Ok(DoctorResult {
        indexed,
        on_disk,
        stale_entries,
        orphaned_files,
        drifted_entries,
        undetermined,
        unparseable,
        healthy,
    })
}

/// Compare every indexed row's recorded content digest against the bytes on
/// disk, returning `(drifted, undetermined)`.
///
/// Returns `(None, vec![])` when the comparison cannot be made meaningfully:
///
/// - **A shared project ID.** Two checkouts of one remote share this index, and
///   on different branches the same memory id legitimately resolves to
///   different bytes in each. Reporting that as breakage would leave both
///   checkouts permanently unhealthy, each "fixable" only by a reindex that
///   makes the other unhealthy — and with skipping enabled, a re-embed loop
///   alternating which branch's text the shared vectors describe. It is
///   reported as information elsewhere, never as a fault here.
/// - **No digests at all**, i.e. a store whose rows all predate schema 0.8.0
///   and has not been reindexed since. Nothing to compare.
///
/// Reading the files is the cost here — one open + hash per memory. That is why
/// this lives in `doctor`, which is throttled or explicitly invoked, and not in
/// `check_staleness`, which runs on every query.
async fn check_content_drift(store: &MemoryStore) -> (Option<Vec<String>>, Vec<String>) {
    if store.checkout_conflict().await.is_some() {
        return (None, Vec::new());
    }
    let digests = match store.index_digests().await {
        Ok(d) => d,
        // "Not checked", and it must stay distinguishable from "checked and
        // clean" all the way to the surface — see `DoctorResult::drifted_entries`.
        // Warn rather than swallow: an index that cannot be read is worth
        // knowing about even though it cannot flip `healthy` on its own.
        Err(e) => {
            tracing::warn!("content drift check skipped: cannot read index digests: {e}");
            return (None, Vec::new());
        }
    };
    // Every row unknown ⇒ nothing to compare. A store with *some* digests is
    // checked: the unknown rows simply do not contribute.
    //
    // `!is_empty()` matters: `all()` is vacuously true for an empty store, and
    // an empty store has genuinely been checked — reporting "not run" there
    // would put a spurious caveat on every brand-new project.
    if !digests.is_empty() && digests.iter().all(|d| d.content_sha256.is_none()) {
        return (None, Vec::new());
    }

    // One batched filesystem pass. `read_memory_bytes` per row is a full
    // `read_dir` of two directories each, which made this quadratic over the
    // store — and `doctor` runs it on every invocation.
    let (on_disk, unreadable) = match store.file_digests().await {
        Ok(v) => v,
        Err(e) => {
            tracing::warn!("content drift check skipped: cannot read memory files: {e}");
            return (None, Vec::new());
        }
    };

    let mut drifted = Vec::new();
    for row in digests {
        let Some(recorded) = row.content_sha256.as_deref() else {
            continue;
        };
        // A missing file is `stale_entries`' business, not ours — reporting
        // it twice would double-count one problem.
        if let Some(actual) = on_disk.get(&row.memory_id) {
            if actual.sha256 != recorded {
                drifted.push(row.memory_id);
            }
        }
    }
    drifted.sort();
    (Some(drifted), unreadable)
}

/// The "Memory edges" check (schema 0.9.0). `None` for a store with no
/// edges, so a store that never linked anything sees no new line.
///
/// Never a failure: a dangling edge (its target was deleted), an edge into a
/// store this machine cannot open, and a newer binary's edge kind are all
/// legal states (`ops::links` module docs). The one finding worth a Warn
/// beyond dangling edges is a committed file naming a personal memory — the
/// leak the link rules prevent, reachable by a visibility change made after
/// linking. A challenge that names one is the same leak and is reported here
/// too, also in a store with no edges.
async fn check_memory_edges(store: &MemoryStore) -> Option<EnvironmentCheck> {
    let health = match super::links::edge_health(store).await {
        Ok(h) => h,
        Err(e) => {
            return Some(EnvironmentCheck {
                name: "Memory edges".to_string(),
                passed: true,
                message: format!("not checked: {e:#}"),
                suggestion: Some("Run `engramdb reindex` to rebuild the edges table".to_string()),
                details: vec![],
                status: Some(CheckStatus::Warn),
            })
        }
    };
    if health.total == 0 && health.table_drift == 0 && health.challenge_leaks.is_empty() {
        return None;
    }
    let mut details = vec![format!("edges: {}", health.total)];
    if health.table_drift > 0 {
        details.push(format!(
            "edges table out of step with the memory files: {} row(s)",
            health.table_drift
        ));
    }
    for e in health.dangling.iter().take(10) {
        details.push(format!("dangling: {} {} {}", e.src, e.kind, e.dst));
    }
    if health.dangling.len() > 10 {
        details.push(format!(
            "… and {} more dangling",
            health.dangling.len() - 10
        ));
    }
    for e in &health.personal_leaks {
        details.push(format!(
            "committed file names a personal memory: {} {} {}",
            e.src, e.kind, e.dst
        ));
    }
    for (shared, personal) in &health.challenge_leaks {
        details.push(format!(
            "a challenge in the committed file of {shared} names personal memory {personal}"
        ));
    }
    for (by, target) in health.open_superseded.iter().take(10) {
        details.push(format!("still open: {target}, which {by} supersedes"));
    }
    if health.open_superseded.len() > 10 {
        details.push(format!(
            "… and {} more still open",
            health.open_superseded.len() - 10
        ));
    }
    for cycle in health.supersedes_cycles.iter().take(10) {
        details.push(format!(
            "supersede each other, so queries return none of them: {} supersedes {}",
            cycle.join(" supersedes "),
            cycle[0]
        ));
    }
    if health.unknown > 0 {
        details.push(format!(
            "unknown (target store not available here): {}",
            health.unknown
        ));
    }
    if health.unknown_kinds > 0 {
        details.push(format!(
            "kinds this binary does not know (kept as written): {}",
            health.unknown_kinds
        ));
    }
    let leaks = health.personal_leaks.len() + health.challenge_leaks.len();
    let warn = !health.dangling.is_empty()
        || leaks > 0
        || health.table_drift > 0
        || !health.open_superseded.is_empty()
        || !health.supersedes_cycles.is_empty();
    let message = if warn {
        let mut parts = Vec::new();
        if health.table_drift > 0 {
            parts.push(format!("{} table row(s) out of step", health.table_drift));
        }
        if !health.dangling.is_empty() {
            parts.push(format!("{} dangling", health.dangling.len()));
        }
        if leaks > 0 {
            parts.push(format!(
                "{leaks} naming a personal memory from a committed file"
            ));
        }
        if !health.open_superseded.is_empty() {
            parts.push(format!(
                "{} superseded but still open",
                health.open_superseded.len()
            ));
        }
        if !health.supersedes_cycles.is_empty() {
            parts.push(format!(
                "{} group(s) of memories that supersede each other",
                health.supersedes_cycles.len()
            ));
        }
        parts.join(", ")
    } else {
        "consistent".to_string()
    };
    Some(EnvironmentCheck {
        name: "Memory edges".to_string(),
        passed: true,
        message,
        suggestion: warn.then(|| {
            "Dangling edges point at deleted memories and are hidden from queries; remove them \
             with `engramdb unlink`. A committed memory naming a personal one leaks that id into \
             git: unlink it and re-link from the personal side, or settle the challenge with \
             `engramdb review`. An edges table out of step \
             with the files is rebuilt by `engramdb reindex`."
                .to_string()
                + if health.open_superseded.is_empty() {
                    ""
                } else {
                    " A memory that is still open although another one supersedes it is closed \
                     by `engramdb link <superseding> supersedes <open>`; if it is still true, \
                     `engramdb unlink <superseding> supersedes <open>` keeps it open."
                }
                + if health.supersedes_cycles.is_empty() {
                    ""
                } else {
                    " Memories that supersede each other are all hidden: choose the one that is \
                     true now, and run `engramdb unlink <other> supersedes <that one>`."
                }
        }),
        details,
        status: warn.then_some(CheckStatus::Warn),
    })
}

/// The "Memories without a file" check: live in sync, but git took the file
/// out of this checkout and no delete was sent. `None` when there are none or
/// sync is off. Normal on a branch that never had them, so Info: the point is
/// that a removal the user meant is not lost without a word.
async fn check_absent_memories(store: &MemoryStore) -> Option<EnvironmentCheck> {
    const LISTED: usize = 10;
    let absent = match store.absent_memories().await {
        Ok(absent) => absent,
        Err(e) => {
            return Some(EnvironmentCheck {
                name: "Memories without a file".to_string(),
                passed: true,
                message: format!("not checked: {e}"),
                suggestion: None,
                details: vec![],
                status: Some(CheckStatus::Warn),
            })
        }
    };
    if absent.is_empty() {
        return None;
    }
    let mut details: Vec<String> = absent
        .iter()
        .take(LISTED)
        .map(|a| match &a.summary {
            Some(summary) => format!("{} ({})", a.id, super::harvest::defang_metadata(summary)),
            None => a.id.clone(),
        })
        .collect();
    if absent.len() > LISTED {
        details.push(format!("and {} more", absent.len() - LISTED));
    }
    Some(EnvironmentCheck {
        name: "Memories without a file".to_string(),
        passed: true,
        message: format!(
            "{} live in sync, but not in this checkout (git took the file away, for example \
             with another branch)",
            absent.len()
        ),
        suggestion: Some(
            "If you meant to delete one: `engramdb delete <id>` deletes it on every device."
                .to_string(),
        ),
        details,
        status: Some(CheckStatus::Info),
    })
}

/// The "Handoff links" check (plan D16). `None` for a store with no
/// handoffs. A Warn, never a failure: a missing marker shows a continued
/// handoff as open, a stale one hides an open handoff; `doctor --fix`
/// rewrites the predecessors' `successors` sets
/// (`ops::handoff::repair_markers`).
async fn check_handoff_markers(store: &MemoryStore) -> Option<EnvironmentCheck> {
    let health = match super::handoff::marker_health(store).await {
        Ok(h) => h,
        Err(e) => {
            return Some(EnvironmentCheck {
                name: "Handoff links".to_string(),
                passed: true,
                message: format!("not checked: {e:#}"),
                suggestion: None,
                details: vec![],
                status: Some(CheckStatus::Warn),
            })
        }
    };
    if health.handoffs == 0 {
        return None;
    }
    if health.is_clean() {
        return Some(EnvironmentCheck {
            name: "Handoff links".to_string(),
            passed: true,
            message: format!(
                "{} handoff(s), every successor marker in place",
                health.handoffs
            ),
            suggestion: None,
            details: vec![],
            status: None,
        });
    }
    let mut details = Vec::new();
    for m in health.missing.iter().take(10) {
        details.push(format!(
            "missing: {} does not record its successor {}",
            m.predecessor, m.successor
        ));
    }
    for m in health.stale.iter().take(10) {
        details.push(format!(
            "stale: {} records {} as a successor, which does not continue it",
            m.predecessor, m.successor
        ));
    }
    Some(EnvironmentCheck {
        name: "Handoff links".to_string(),
        passed: true,
        message: format!(
            "{} missing and {} stale successor marker(s)",
            health.missing.len(),
            health.stale.len()
        ),
        suggestion: Some(
            "Run `engramdb doctor --fix` to rewrite the markers from the handoffs' predecessors"
                .to_string(),
        ),
        details,
        status: Some(CheckStatus::Warn),
    })
}

/// Scan a directory for `.md` memory files, counting total and collecting orphans.
async fn collect_orphans(
    dir: &Path,
    indexed_ids: &std::collections::HashSet<&str>,
    on_disk: &mut usize,
    orphaned: &mut Vec<String>,
) {
    if !dir.exists() {
        return;
    }
    let mut read_dir = match async_fs::read_dir(dir).await {
        Ok(rd) => rd,
        Err(e) => {
            tracing::warn!("Failed to read directory {}: {}", dir.display(), e);
            return;
        }
    };
    while let Ok(Some(entry)) = read_dir.next_entry().await {
        let path = entry.path();
        if path.extension().is_some_and(|ext| ext == "md") {
            *on_disk += 1;
            if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                let id = crate::storage::memory_file::extract_id_from_stem(stem);
                if !indexed_ids.contains(id) {
                    orphaned.push(id.to_string());
                }
            }
        }
    }
}

/// Visual status for an environment check.
///
/// Most checks are binary pass/fail. `Info` is used for purely informational
/// items that should render with an indicative icon instead of the usual
/// pass/fail markers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckStatus {
    Pass,
    Fail,
    Warn,
    Info,
}

/// A single environment check result.
#[derive(Debug, Clone, serde::Serialize)]
pub struct EnvironmentCheck {
    pub name: String,
    pub passed: bool,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suggestion: Option<String>,
    /// Sub-lines rendered below the check with extra indentation.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub details: Vec<String>,
    /// Visual status override. When `None`, the formatter uses `passed` to
    /// decide between pass and fail icons. Set to `Some(CheckStatus::Info)` for
    /// informational items that should not appear as failures.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<CheckStatus>,
}

/// A group of related environment checks under a section heading.
#[derive(Debug, Clone, serde::Serialize)]
pub struct DoctorSection {
    pub name: String,
    pub checks: Vec<EnvironmentCheck>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub subsections: Vec<DoctorSubSection>,
}

/// A named sub-group within a section.
#[derive(Debug, Clone, serde::Serialize)]
pub struct DoctorSubSection {
    pub name: String,
    pub checks: Vec<EnvironmentCheck>,
}

/// Full environment doctor result including all checks.
#[must_use]
#[derive(Debug, serde::Serialize)]
pub struct EnvironmentDoctorResult {
    pub sections: Vec<DoctorSection>,
    pub all_passed: bool,
    pub store_check: Option<DoctorResult>,
}

impl EnvironmentDoctorResult {
    /// Flatten all checks from all sections and subsections into a single vec.
    pub fn all_checks(&self) -> Vec<&EnvironmentCheck> {
        self.sections
            .iter()
            .flat_map(|s| {
                s.checks
                    .iter()
                    .chain(s.subsections.iter().flat_map(|ss| &ss.checks))
            })
            .collect()
    }
}

/// Run a full environment diagnostic organized into sections.
///
/// Sections, in order: Project (current project's stats & health),
/// Projects (all registered projects), Global settings & models
/// (binaries, integration, embeddings, the active models, and the daemon),
/// and Stats (global disk usage).
///
/// `daemon_check` and `supported_hooks` are injected by the caller to keep the
/// module graph a DAG: the daemon probe lives in `daemon` and the `hook`
/// subcommand list is derived from `engram-cli`'s clap enum, and `ops` must
/// never depend upward on either.
pub async fn doctor_environment(
    dir: &Path,
    store: Option<&MemoryStore>,
    daemon_check: EnvironmentCheck,
    supported_hooks: &[String],
) -> EnvironmentDoctorResult {
    let mut sections = Vec::new();
    // The global store and the groups are no project: they have no registry
    // entry, no git, no `.mcp.json`, no harvest and an id that no path hashes
    // to. A check that asks for those answers for a store that does not
    // exist, and the harvest one opened (so created) it.
    let is_global = store.map_or_else(
        || crate::storage::paths::global_store_dir().is_ok_and(|g| g == dir),
        MemoryStore::is_global,
    );
    let is_shared = is_global || store.is_some_and(MemoryStore::is_group);
    let project_id = match store {
        Some(s) if is_shared => s.project_id.clone(),
        _ if is_global => crate::storage::paths::GLOBAL_PROJECT_ID.to_string(),
        _ => crate::storage::project_id::compute_project_id(dir),
    };

    // --- Load registry once for Project gating and the Projects section ---
    let mut registry_info = load_registry_info(dir).await;
    if is_shared {
        registry_info.conflicting_checkout = None;
        registry_info.drifted_registration = None;
    }
    let store_initialized = dir.join(".engramdb").exists();

    // When this project has no EngramDB setup, none of the project-level
    // checks apply and the global sections (registry, models, stats) are noise
    // for someone who just wants to know "is this set up?". Show only the
    // single "not set up" notice and stop.
    if !store_initialized {
        sections.push(DoctorSection {
            name: "Project".to_string(),
            checks: vec![EnvironmentCheck {
                name: "Store initialized".to_string(),
                passed: false,
                message: "not found".to_string(),
                suggestion: Some("Run `engramdb init` to set up this project".to_string()),
                details: vec![],
                status: None,
            }],
            subsections: vec![],
        });
        return EnvironmentDoctorResult {
            sections,
            all_passed: false,
            store_check: None,
        };
    }

    // === 1. Project section (current project's stats & health) ===
    let store_path = dir
        .canonicalize()
        .unwrap_or_else(|_| dir.to_path_buf())
        .join(".engramdb");

    let store_check = {
        let mut project_checks = Vec::new();

        project_checks.push(EnvironmentCheck {
            name: "Store initialized".to_string(),
            passed: true,
            message: ".engramdb/ exists".to_string(),
            suggestion: None,
            details: vec![format!("path: {}", store_path.display())],
            status: None,
        });

        // Second clone of the same git remote: both checkouts hash to the
        // same project ID, so they share one index, write lock, and
        // personal-memories dir while keeping separate .engramdb/memories/.
        if let Some(other) = &registry_info.conflicting_checkout {
            project_checks.push(EnvironmentCheck {
                name: "Checkout identity".to_string(),
                passed: true,
                message: format!(
                    "project ID {} is shared with another checkout at {}",
                    project_id,
                    other.display()
                ),
                suggestion: Some(
                    "Two checkouts of the same remote share one index: it holds the \
                     memories of both, and reindex here removes nothing. Sync is off in this checkout: only the \
                     registered one replicates. Prefer running engramdb from the registered \
                     checkout, or remove it and run `engramdb init` here to take over."
                        .to_string(),
                ),
                details: vec![],
                status: Some(CheckStatus::Warn),
            });
        }

        let sc = if let Some(s) = store {
            match doctor(s).await {
                Ok(result) => {
                    project_checks.push(EnvironmentCheck {
                        name: "Store health".to_string(),
                        passed: result.healthy,
                        message: if result.healthy {
                            "healthy".to_string()
                        } else {
                            "mismatch detected".to_string()
                        },
                        suggestion: if result.healthy {
                            None
                        } else if !result.unparseable.is_empty() {
                            // A reindex cannot fix these: it keeps their old
                            // rows and vectors, and they stay flagged until
                            // the file itself is repaired.
                            Some(
                                "Fix the memory file(s) that do not parse (an unresolved merge \
                                 conflict?), then run `engramdb reindex`"
                                    .to_string(),
                            )
                        } else {
                            Some("Run `engramdb reindex` to repair".to_string())
                        },
                        details: {
                            let mut d = vec![
                                format!("indexed: {}", result.indexed),
                                format!("on disk: {}", result.on_disk),
                            ];
                            // Name every finding that can flip `passed`, or an
                            // unhealthy store shows two in-sync counts and no
                            // reason. Drift is reported only when it was
                            // actually checked — `None` is "not checked", and
                            // rendering it as 0 would assert an absence this
                            // run cannot support.
                            if !result.stale_entries.is_empty() {
                                d.push(format!("stale entries: {}", result.stale_entries.len()));
                            }
                            if !result.orphaned_files.is_empty() {
                                d.push(format!("orphaned files: {}", result.orphaned_files.len()));
                            }
                            match result.drifted_entries.as_ref() {
                                Some(drifted) if !drifted.is_empty() => {
                                    d.push(format!("changed since indexing: {}", drifted.len()));
                                }
                                None => d.push("content check: not run".to_string()),
                                Some(_) => {}
                            }
                            if !result.undetermined.is_empty() {
                                d.push(format!("unreadable: {}", result.undetermined.len()));
                            }
                            for bad in &result.unparseable {
                                d.push(format!("does not parse: {} ({})", bad.id, bad.error));
                            }
                            d
                        },
                        status: None,
                    });
                    Some(result)
                }
                Err(e) => {
                    project_checks.push(EnvironmentCheck {
                        name: "Store health".to_string(),
                        passed: false,
                        message: format!("check failed: {}", e),
                        suggestion: Some("Run `engramdb reindex` to repair".to_string()),
                        details: vec![],
                        status: None,
                    });
                    None
                }
            }
        } else {
            None
        };

        if let Some(s) = store {
            project_checks.push(check_manifest_stats(dir, s).await);
        }
        if let Some(s) = store {
            project_checks.push(check_chunk_orphans(s).await);
            if let Some(check) = check_memory_vectors(s).await {
                project_checks.push(check);
            }
            if let Some(check) = check_store_data_dir(s) {
                project_checks.push(check);
            }
            if let Some(check) = check_index_space(s).await {
                project_checks.push(check);
            }
            if let Some(check) = check_legacy_lance(s).await {
                project_checks.push(check);
            }
            if let Some(check) = check_interrupted_lance_delete(s).await {
                project_checks.push(check);
            }
            if let Some(check) = check_memory_edges(s).await {
                project_checks.push(check);
            }
            if let Some(check) = check_handoff_markers(s).await {
                project_checks.push(check);
            }
            if let Some(check) = check_absent_memories(s).await {
                project_checks.push(check);
            }
            if let Some(check) = check_cross_dir_duplicates(s).await {
                project_checks.push(check);
            }
            if let Some(check) = check_files_set_aside(s).await {
                project_checks.push(check);
            }
        }

        // Three cases, not two. A re-keyed project is registered — just under
        // the wrong ID — so it must keep the per-project checks below AND get
        // told what actually happened. Treating it as "not registered" both
        // dropped those checks and suggested `init`, which pushes a SECOND
        // registry row for the same path.
        if let Some(stale_id) = &registry_info.drifted_registration {
            // Two different defects wear the same `drifted_registration`. State
            // A: the stale row is the ONLY row, so the live ID is unregistered
            // and the memories really are missing from queries. State B: a
            // correct row exists too (what `init` on an already-drifted project
            // produces) and the leftover is a duplicate — memories are
            // reachable, and saying otherwise sends the user hunting for a
            // problem they don't have. `repair` is the fix either way.
            let (message, suggestion) = if registry_info.in_registry {
                (
                    format!("a leftover registry entry ({stale_id}) still names this path alongside the live one ({project_id})"),
                    "Two rows for one path: group subscriptions resolve to whichever comes first, so some may silently stop fanning in. Run `engramdb projects repair` to fold them into one.",
                )
            } else {
                (
                    format!("registered as {stale_id} but now hashes to {project_id}"),
                    "A git remote added after `engramdb init` re-keys the project: its memories disappear from queries and its group subscriptions detach. Run `engramdb projects repair` (NOT `init`, which would add a second registry entry).",
                )
            };
            project_checks.push(EnvironmentCheck {
                name: "Project identity".to_string(),
                passed: true,
                message,
                suggestion: Some(suggestion.to_string()),
                details: vec![],
                status: Some(CheckStatus::Warn),
            });
        }
        if is_shared {
            project_checks.push(check_config_file(dir).await);
            project_checks.push(check_write_lock(&project_id).await);
            project_checks.push(check_project_disk_usage(dir, &project_id).await);
        } else if registry_info.in_registry || registry_info.drifted_registration.is_some() {
            project_checks.push(check_config_file(dir).await);
            project_checks.push(check_mcp_config_deep(dir));
            project_checks.push(check_write_lock(&project_id).await);
            project_checks.push(check_project_gitignore(dir));
            project_checks.push(check_project_disk_usage(dir, &project_id).await);
        } else {
            // With sync on, an unregistered checkout does not sync: which
            // clone of the project owns its op log is unknown until one is
            // registered (`registry::claim_sync_owner`).
            let global = crate::storage::config::load_global_config_or_default().await;
            let hosted = crate::storage::paths::hosted_project_dir(&project_id)
                .ok()
                .and_then(|h| h.canonicalize().ok());
            let sync_off = crate::storage::store::sync::sync_options(&project_id, &global)
                .is_some()
                && hosted != dir.canonicalize().ok();
            project_checks.push(EnvironmentCheck {
                name: "Registry".to_string(),
                passed: true,
                message: if sync_off {
                    "not registered; sync is off for this project until it is registered"
                        .to_string()
                } else {
                    "not registered".to_string()
                },
                suggestion: Some("Run `engramdb init` to register this project".to_string()),
                details: vec![],
                status: Some(CheckStatus::Warn),
            });
        }
        // Group subscriptions (multi-project memories): one check per subscribed
        // group — readability + embedding-fingerprint alignment. Omitted
        // entirely when the project subscribes to no groups.
        let group_checks = if is_shared {
            vec![]
        } else {
            check_subscribed_groups(dir).await
        };
        let mut project_subsections = if group_checks.is_empty() {
            vec![]
        } else {
            vec![DoctorSubSection {
                name: "Group subscriptions".to_string(),
                checks: group_checks,
            }]
        };
        // Harvest: index backlog, ledger compaction, expired evidence, pinned
        // bytes. Omitted entirely for a project that has never harvested, so it
        // costs nothing to read and nothing to compute.
        let harvest = if is_shared {
            None
        } else {
            gather_harvest_health(dir).await
        };
        if let Some(health) = harvest {
            project_subsections.push(DoctorSubSection {
                name: "Harvest".to_string(),
                checks: build_harvest_checks(&health),
            });
        }

        sections.push(DoctorSection {
            name: "Project".to_string(),
            checks: project_checks,
            subsections: project_subsections,
        });
        sc
    };

    // === 2. Projects section (all registered projects) ===
    sections.push(DoctorSection {
        name: "Projects".to_string(),
        checks: build_registry_checks(&registry_info),
        subsections: vec![],
    });

    // === 3. Global settings & models ===
    //
    // Machine-wide settings (binary, global gitignore, agent integration,
    // auto-maintenance status), the embedding config/health, the active models
    // with a short description of what each is used for, and the optional
    // shared inference daemon. The
    // daemon probe is built by the caller (`daemon::doctor::check_daemon`) and
    // injected here so that `ops` does not depend "upward" on `daemon`. The
    // daemon is optional and auto-spawned, so it never counts as a failure.
    let global_checks = vec![
        check_binary_on_path().await,
        check_global_gitignore(),
        check_claude_plugin(dir),
        check_hook_config(dir, supported_hooks),
        check_maintenance(dir).await,
        check_global_settings().await,
        daemon_check,
    ];

    let mut embeddings_checks = Vec::new();
    embeddings_checks.push(check_embedding_backend(dir).await);
    embeddings_checks.push(check_embedding_model_identity(dir, &project_id, store).await);
    let cache_dir = crate::storage::paths::model_cache_dir()
        .unwrap_or_else(|_| std::path::PathBuf::from(".cache/engramdb/models"));
    embeddings_checks.push(check_embedding_model_cached(dir, &cache_dir).await);
    #[cfg(feature = "ollama")]
    embeddings_checks.push(check_ollama_connectivity(dir).await);

    sections.push(DoctorSection {
        name: "Global settings & models".to_string(),
        checks: global_checks,
        subsections: vec![
            DoctorSubSection {
                name: "Embeddings".to_string(),
                checks: embeddings_checks,
            },
            DoctorSubSection {
                name: "Models".to_string(),
                checks: check_active_models(dir).await,
            },
        ],
    });

    // === 4. Stats section (global disk usage) ===
    let stats_check = match (
        crate::storage::paths::global_data_dir(),
        crate::storage::paths::model_cache_dir(),
    ) {
        (Ok(data_dir), Ok(cache_dir)) => check_global_disk_usage(&data_dir, &cache_dir).await,
        _ => EnvironmentCheck {
            name: "Global disk usage".to_string(),
            passed: false,
            message: "could not determine global data/cache directories".to_string(),
            suggestion: Some("Check platform directory configuration".to_string()),
            details: vec![],
            status: None,
        },
    };
    sections.push(DoctorSection {
        name: "Stats".to_string(),
        checks: vec![stats_check],
        subsections: vec![],
    });

    if is_global {
        name_the_global_store(&mut sections);
    }

    let all_passed = sections
        .iter()
        .flat_map(|s| {
            s.checks
                .iter()
                .chain(s.subsections.iter().flat_map(|ss| &ss.checks))
        })
        .all(|c| c.passed);

    EnvironmentDoctorResult {
        sections,
        all_passed,
        store_check,
    }
}

/// Adds `--global` to the repairs the checks of the global store name:
/// without it they act on the project in the current directory.
fn name_the_global_store(sections: &mut [DoctorSection]) {
    for check in sections.iter_mut().flat_map(|s| {
        s.checks
            .iter_mut()
            .chain(s.subsections.iter_mut().flat_map(|ss| ss.checks.iter_mut()))
    }) {
        if let Some(text) = &mut check.suggestion {
            for command in [
                "engramdb reindex",
                "engramdb doctor",
                "engramdb link",
                "engramdb unlink",
                "engramdb review",
                "engramdb delete",
                "engramdb update",
            ] {
                *text = text
                    .replace(command, &format!("{command} --global"))
                    .replace("--global --global", "--global");
            }
        }
    }
}

/// Check if `engramdb` binary is on PATH.
async fn check_binary_on_path() -> EnvironmentCheck {
    match tokio::process::Command::new("engramdb")
        .arg("--version")
        .output()
        .await
    {
        Ok(output) if output.status.success() => {
            let version = String::from_utf8_lossy(&output.stdout).trim().to_string();
            EnvironmentCheck {
                name: "Binary on PATH".to_string(),
                passed: true,
                message: version,
                suggestion: None,
                details: vec![],
                status: None,
            }
        }
        // Advisory: the MCP server and Claude Code hooks invoke an absolute
        // binary path, so `engramdb` not being on PATH breaks nothing. Render
        // it as a warning, not a failure that would flip the exit code.
        _ => EnvironmentCheck {
            name: "Binary on PATH".to_string(),
            passed: true,
            message: "not found".to_string(),
            suggestion: Some("Install with `brew install engramdb`".to_string()),
            details: vec![],
            status: Some(CheckStatus::Warn),
        },
    }
}

/// The Claude Code plugin's state for the project at `dir`.
///
/// Shared by [`check_claude_plugin`] and the `.mcp.json` check: the plugin
/// registers the MCP server itself, so a project it serves is correctly
/// configured without an `.mcp.json` and warning about that is noise. The
/// same answer `setup` acts on ([`super::claude_code::plugin_serves`]).
fn claude_plugin(dir: &Path) -> PluginState {
    crate::storage::transcripts::claude_home().map_or(PluginState::NotInstalled, |home| {
        super::claude_code::plugin_state(&home, Some(dir))
    })
}

/// How to install the plugin, as README.md and docs/users/claude-code.md give
/// it: the marketplace is `engramdb` (`.claude-plugin/marketplace.json`) and
/// the plugin in it `engram`.
const PLUGIN_INSTALL_HINT: &str = "Install in Claude Code with `/plugin marketplace add egeapak/engramdb`, then `/plugin install engram@engramdb`";

/// Check if the Claude Code plugin serves this project.
fn check_claude_plugin(dir: &Path) -> EnvironmentCheck {
    plugin_check(claude_plugin(dir))
}

fn plugin_check(state: PluginState) -> EnvironmentCheck {
    let (message, suggestion) = match state {
        PluginState::Serves => ("installed", None),
        PluginState::Disabled => (
            "installed, but disabled for this project",
            Some("Enable it with `/plugin` in Claude Code, or run `engramdb setup`"),
        ),
        PluginState::ElsewhereOnly => (
            "installed for another project only",
            Some("Install it for this project or for your user with `/plugin` in Claude Code, or run `engramdb setup`"),
        ),
        PluginState::NotInstalled => ("not found", Some(PLUGIN_INSTALL_HINT)),
    };
    EnvironmentCheck {
        name: "Claude Code plugin".to_string(),
        passed: true,
        message: message.to_string(),
        suggestion: suggestion.map(str::to_string),
        details: vec![],
        status: (state != PluginState::Serves).then_some(CheckStatus::Warn),
    }
}

/// Pre-loaded registry information shared between Project gating and Registry section.
struct RegistryInfo {
    in_registry: bool,
    total_projects: usize,
    reachable_projects: usize,
    orphan_dirs: usize,
    loaded: bool,
    hierarchy_dangling: usize,
    hierarchy_stale_parent: usize,
    hierarchy_cycle: usize,
    /// A different, still-existing checkout is registered as the owner of
    /// this project ID (second clone of the same git remote). The two
    /// checkouts share one index, write lock, and personal-memories
    /// dir while keeping separate `.engramdb/memories/` trees.
    conflicting_checkout: Option<PathBuf>,
    /// This path IS registered, but under a project ID it no longer hashes to
    /// (a git remote added after `init` re-keys a project). Carries the stale
    /// ID. Distinct from `in_registry`, which is computed by ID and is
    /// therefore `false` in exactly this case.
    drifted_registration: Option<String>,
}

/// Load registry info once for reuse across sections.
async fn load_registry_info(dir: &Path) -> RegistryInfo {
    use crate::storage::{FileRegistry, RegistryBackend};
    let project_id = crate::storage::project_id::compute_project_id(dir);
    let registry = match FileRegistry::global() {
        Ok(r) => r,
        Err(_) => {
            return RegistryInfo {
                in_registry: false,
                total_projects: 0,
                reachable_projects: 0,
                orphan_dirs: 0,
                loaded: false,
                hierarchy_dangling: 0,
                hierarchy_stale_parent: 0,
                hierarchy_cycle: 0,
                conflicting_checkout: None,
                drifted_registration: None,
            };
        }
    };
    match registry.load().await {
        Ok(reg) => {
            let in_registry = reg.projects.iter().any(|e| e.project_id == project_id);
            let total_projects = reg.projects.len();
            // Share `prune`'s liveness predicate rather than re-deriving one.
            // A plain `<path>/.engramdb` test counts every linked worktree as
            // stale (a sub-project's storage lives at its parent, so it has no
            // `.engramdb/` of its own), which made `doctor` report stale
            // entries that `prune` then correctly declined to remove — an
            // unresolvable warning.
            let reachable_projects = reg
                .projects
                .iter()
                .filter(|e| crate::ops::projects::registry_entry_alive(e))
                .count();

            // Count orphan data directories (on disk but not in registry).
            // Shares `prune`'s widened predicate rather than re-deriving one:
            // counting a re-keyed project's live data dir as an orphan here
            // would invite the user to run the prune that deletes it. It must
            // also share prune's RETENTION rule — a directory still holding
            // personal memories is kept, so counting it would warn about an
            // orphan that no prune will ever clear.
            let registered_ids = crate::storage::protected_project_ids(&reg);
            let mut orphan_dirs = 0usize;
            if let Ok(projects_dir) =
                crate::storage::paths::global_data_dir().map(|d| d.join("projects"))
            {
                if let Ok(mut entries) = tokio::fs::read_dir(&projects_dir).await {
                    while let Ok(Some(entry)) = entries.next_entry().await {
                        let path = entry.path();
                        if !path.is_dir()
                            || registered_ids.contains(entry.file_name().to_string_lossy().as_ref())
                        {
                            continue;
                        }
                        let id = entry.file_name().to_string_lossy().into_owned();
                        if crate::ops::projects::is_orphan_dir(
                            &id,
                            &path,
                            crate::ops::projects::PruneBy::Doctor,
                        )
                        .await
                        {
                            orphan_dirs += 1;
                        }
                    }
                }
            }

            let issues = crate::ops::projects::scan_hierarchy_issues(&reg);

            let conflicting_checkout =
                crate::storage::conflicting_checkout_path(&reg, &project_id, dir);

            // Same shared predicate `discover` and `projects repair` use, so
            // the three can't disagree about what counts as a re-keyed project.
            let drifted_registration =
                crate::storage::stale_registrations_for(&reg, dir, &project_id)
                    .first()
                    .map(|e| e.project_id.clone());

            RegistryInfo {
                in_registry,
                total_projects,
                reachable_projects,
                orphan_dirs,
                loaded: true,
                hierarchy_dangling: issues.dangling.len(),
                hierarchy_stale_parent: issues.stale_parent.len(),
                hierarchy_cycle: issues.cycle_members.len(),
                conflicting_checkout,
                drifted_registration,
            }
        }
        Err(_) => RegistryInfo {
            in_registry: false,
            total_projects: 0,
            reachable_projects: 0,
            orphan_dirs: 0,
            loaded: false,
            hierarchy_dangling: 0,
            hierarchy_stale_parent: 0,
            hierarchy_cycle: 0,
            conflicting_checkout: None,
            drifted_registration: None,
        },
    }
}

/// The four facts the Harvest subsection reports, gathered once.
///
/// Split from the checks that render them so the wording and the severities are
/// testable without a project, a ledger and a set of transcript copies on disk
/// — the same split `filter_sessions` and `due_sessions` already use.
#[derive(Debug, Clone, Default)]
pub struct HarvestHealth {
    /// Sessions with bytes behind them that no `conversations` row covers yet.
    /// Until one exists, `harvest search` cannot find that conversation and a
    /// miss is indistinguishable from the topic never coming up.
    pub pending_index: usize,
    /// Sessions the automatic index pass failed on and has not indexed
    /// since; it retries each at most once a day.
    pub index_failed: usize,
    /// Ledger lines, and the entries a compaction would keep: live sessions
    /// plus the removal tombstones kept within the 365-day window.
    pub ledger_lines: usize,
    pub ledger_entries: usize,
    /// Cited conversations with no bytes left, and the memories citing them.
    pub expired: Vec<crate::ops::harvest_pin::ExpiredEvidence>,
    /// Transcript copies pinned by a memory, and their total size.
    pub pinned_count: usize,
    pub pinned_bytes: u64,
    /// `[harvest] archive_max_bytes`; `0` disables the size limit.
    pub archive_max_bytes: u64,
}

impl HarvestHealth {
    /// Nothing to say: no ledger, no pins, nothing waiting.
    fn is_quiet(&self) -> bool {
        self.pending_index == 0
            && self.index_failed == 0
            && self.ledger_lines == 0
            && self.expired.is_empty()
            && self.pinned_count == 0
    }
}

/// Render the harvest facts as checks.
///
/// None of these flips `passed`. Every one of them describes a state the
/// harvest flow reaches in normal use — an index pass that has not run yet, a
/// log that has not been appended to since it grew, a retention window that
/// finally closed — and a `doctor` that exits non-zero over any of them would
/// be telling users their store is broken when it is working exactly as
/// designed.
pub fn build_harvest_checks(health: &HarvestHealth) -> Vec<EnvironmentCheck> {
    let mut checks = Vec::new();

    checks.push(if health.pending_index == 0 {
        EnvironmentCheck {
            name: "Conversation index".to_string(),
            passed: true,
            message: "every session with bytes behind it is indexed".to_string(),
            suggestion: None,
            details: vec![],
            status: None,
        }
    } else {
        EnvironmentCheck {
            name: "Conversation index".to_string(),
            passed: true,
            message: format!(
                "{} session(s) are due for indexing and not yet searchable",
                health.pending_index
            ),
            suggestion: Some(
                "Run `engramdb harvest index --all`, or leave it to the next \
                 auto-maintenance pass."
                    .to_string(),
            ),
            details: vec![],
            status: Some(CheckStatus::Warn),
        }
    });

    if health.index_failed > 0 {
        checks.push(EnvironmentCheck {
            name: "Conversation index failures".to_string(),
            passed: true,
            message: format!(
                "{} session{} could not be indexed (retried daily)",
                health.index_failed,
                if health.index_failed == 1 { "" } else { "s" }
            ),
            suggestion: Some(
                "Run `engramdb harvest index <session>` on one to see why it fails.".to_string(),
            ),
            details: vec![],
            status: Some(CheckStatus::Warn),
        });
    }

    let pending_compaction = crate::storage::harvest_state::compaction_is_pending(
        health.ledger_lines,
        health.ledger_entries,
    );
    checks.push(EnvironmentCheck {
        name: "Harvest ledger".to_string(),
        passed: true,
        message: format!(
            "{} line(s), which compact to {} entr{} (sessions plus kept removal records){}",
            health.ledger_lines,
            health.ledger_entries,
            if health.ledger_entries == 1 {
                "y"
            } else {
                "ies"
            },
            if pending_compaction {
                " — compaction pending"
            } else {
                ""
            }
        ),
        suggestion: pending_compaction.then(|| {
            "The log is rewritten by the next harvest write that crosses the size gate; \
             nothing is lost in the meantime."
                .to_string()
        }),
        details: vec![],
        status: pending_compaction.then_some(CheckStatus::Info),
    });

    if !health.expired.is_empty() {
        let memories: usize = health
            .expired
            .iter()
            .flat_map(|e| &e.memory_ids)
            .collect::<std::collections::HashSet<_>>()
            .len();
        checks.push(EnvironmentCheck {
            name: "Harvest evidence".to_string(),
            passed: true,
            message: format!(
                "evidence expired for {} conversation(s) cited by {} memor{}",
                health.expired.len(),
                memories,
                if memories == 1 { "y" } else { "ies" }
            ),
            suggestion: Some(
                "Nothing is broken and nothing needs repairing: those memories still hold, \
                 the copies behind them simply aged out of `[harvest] archive_retention_days` \
                 (or were never collected on this machine), so `harvest show` can no longer \
                 reproduce what was said."
                    .to_string(),
            ),
            details: health
                .expired
                .iter()
                .map(|e| format!("{} — cited by {}", e.session_id, e.memory_ids.join(", ")))
                .collect(),
            status: Some(CheckStatus::Info),
        });
    }

    if health.pinned_count > 0 {
        let over_budget =
            health.archive_max_bytes > 0 && health.pinned_bytes > health.archive_max_bytes;
        checks.push(EnvironmentCheck {
            name: "Pinned transcripts".to_string(),
            passed: true,
            message: format!(
                "{} held by {} copy(ies) backing memories{}",
                format_bytes(health.pinned_bytes),
                health.pinned_count,
                if over_budget {
                    format!(
                        " — over the {} budget",
                        format_bytes(health.archive_max_bytes)
                    )
                } else {
                    String::new()
                }
            ),
            suggestion: over_budget.then(|| {
                "Pinned copies are exempt from `[harvest] archive_max_bytes` rather than \
                 evicted against it, so this is a state to know about, not a limit being \
                 breached. `engramdb harvest ledger rm <id> --unpin` releases one."
                    .to_string()
            }),
            details: vec![],
            status: Some(if over_budget {
                CheckStatus::Warn
            } else {
                CheckStatus::Info
            }),
        });
    }

    checks
}

/// Gather [`HarvestHealth`] for `dir`'s scope.
///
/// Returns `None` when the harvest flow is not in play for this project (no
/// ledger, no pins, nothing pending) or when the scope cannot be resolved —
/// `doctor` should not grow a section about a feature the user has not used,
/// and a registry that will not load is already reported by the Projects
/// section.
async fn gather_harvest_health(dir: &Path) -> Option<HarvestHealth> {
    use crate::storage::{FileRegistry, RegistryBackend};
    let registry: Box<dyn RegistryBackend> = Box::new(FileRegistry::global().ok()?);
    let scope = crate::ops::harvest::session_scope(dir, registry.as_ref())
        .await
        .ok()?;

    let (ledger_lines, ledger_entries) =
        crate::storage::harvest_state::compaction_pressure(&scope.root_dir);

    let config_path = crate::storage::paths::project_dir(dir).join("config.toml");
    let config = crate::storage::config::load_config_or_default(&config_path).await;

    // Due-ness uses the same `index_after_hours` the automatic pass does, so
    // the count doctor reports is exactly what that pass would pick up.
    let after = config.harvest.index_after();
    let pending_index =
        crate::ops::harvest_index::pending_sessions(&scope, after, chrono::Utc::now())
            .map(|v| v.len())
            .unwrap_or(0);
    let index_failed = crate::ops::harvest_index::index_failures(&scope);

    // Both fallible halves bail rather than default. An empty `with_bytes`
    // would report every citation in the store as expired evidence, which is
    // the most alarming thing this subsection can say — and it would be saying
    // it because the transcript directory could not be listed, not because
    // anything expired.
    let links = crate::ops::harvest_pin::evidence_links(&scope).await.ok()?;
    let with_bytes = crate::ops::harvest_pin::sessions_with_bytes(&scope).ok()?;
    let expired = crate::ops::harvest_pin::expired_evidence(&links, &with_bytes);

    let pinned = links.pinned_sessions();
    let (pinned_count, pinned_bytes) =
        crate::storage::transcript_archive::list_archives(&scope.root_project_id)
            .map(|archives| {
                archives
                    .into_iter()
                    .filter(|a| pinned.contains(&a.session_id))
                    .fold((0usize, 0u64), |(n, b), a| (n + 1, b + a.bytes))
            })
            .unwrap_or((0, 0));

    let health = HarvestHealth {
        pending_index,
        index_failed,
        ledger_lines,
        ledger_entries,
        expired,
        pinned_count,
        pinned_bytes,
        archive_max_bytes: config.harvest.archive_max_bytes,
    };
    (!health.is_quiet()).then_some(health)
}

/// The sections of a project config that are read only from the global
/// config file (`[daemon]`, `[security]`) and are set here anyway: their
/// names joined for a headline, and one message per section.
fn ignored_sections(
    config_path: &Path,
    config: &crate::types::EngramConfig,
) -> Option<(String, Vec<String>)> {
    let mut names = Vec::new();
    let mut details = Vec::new();
    if let Some(message) = crate::storage::config::legacy_daemon_message(config_path, config) {
        names.push("[daemon]");
        details.push(message);
    }
    if let Some(message) = crate::storage::config::legacy_security_message(config_path, config) {
        names.push("[security]");
        details.push(message);
    }
    if let Some(message) = crate::storage::config::legacy_global_message(config_path, config) {
        names.push("[server]/[remote]/[sync]/[dashboard]");
        details.push(message);
    }
    match names.as_slice() {
        [] => None,
        [one] => Some((one.to_string(), details)),
        [init @ .., last] => Some((format!("{} and {last}", init.join(", ")), details)),
    }
}

/// A project config that turns NLI on with a repository the model policy
/// refuses: the message for `doctor`, or `None`.
fn refused_nli_model(config: &crate::types::EngramConfig) -> Option<String> {
    if !config.nli.enabled {
        return None;
    }
    super::model_policy::nli_repo_permitted(
        &config.nli.model,
        super::model_policy::custom_repos_allowed(),
    )
    .err()
}

/// The "Config file" result for a config that parsed and validated: valid,
/// or a Warn carrying every warning that applies (never a Fail: each of these
/// loads and runs, so none flips the exit code). One warning keeps its own
/// message and suggestion; several are listed together so none masks another.
fn config_warnings(config_path: &Path, config: &crate::types::EngramConfig) -> EnvironmentCheck {
    // (message, suggestion, details)
    let mut warnings: Vec<(String, String, Vec<String>)> = Vec::new();
    // A leftover `[daemon]` or `[security]` table is ignored, not invalid:
    // warn (the user's settings are silently not applying).
    if let Some((sections, details)) = ignored_sections(config_path, config) {
        warnings.push((
            format!(".engramdb/config.toml sets {sections} keys that are ignored"),
            format!(
                "Move the {sections} keys to the global config file and delete them \
                 from .engramdb/config.toml"
            ),
            details,
        ));
    }
    if !config.retired_keys().is_empty() {
        warnings.push((
            ".engramdb/config.toml sets keys that are no longer read".to_string(),
            "Delete the listed keys from .engramdb/config.toml; they have no effect".to_string(),
            crate::storage::config::retired_keys_message(config_path, config)
                .into_iter()
                .collect(),
        ));
    }
    if let Some(refused) = refused_nli_model(config) {
        warnings.push((
            ".engramdb/config.toml selects an NLI model that is not loaded".to_string(),
            "Use a built-in [nli].model, or set [security] \
             allow_custom_model_repos = true in the global config file"
                .to_string(),
            vec![refused],
        ));
    }
    // An unknown provider or a width mismatch loads and runs (embeddings are
    // off, or vector writes are refused), so it is a Warn, not a Fail.
    if let Some(detail) = crate::storage::config::embeddings_problems_message(config_path, config) {
        let (message, suggestion) =
            match crate::types::embedding_provider_dimensions(&config.embeddings.provider) {
                None => (
                    ".engramdb/config.toml names an unknown [embeddings].provider".to_string(),
                    "Set [embeddings].provider to a known provider (or \"none\" to turn \
                     embeddings off on purpose)"
                        .to_string(),
                ),
                Some(width) => (
                    ".engramdb/config.toml sets an [embeddings].dimensions that does not \
                     match the provider"
                        .to_string(),
                    format!(
                        "Set [embeddings].dimensions = {width} or delete the key, then run \
                         `engramdb reindex --embeddings-only`"
                    ),
                ),
            };
        warnings.push((message, suggestion, vec![detail]));
    }

    let mut check = EnvironmentCheck {
        name: "Config file".to_string(),
        passed: true,
        message: ".engramdb/config.toml valid".to_string(),
        suggestion: None,
        details: vec![],
        status: None,
    };
    match warnings.len() {
        0 => {}
        1 => {
            let (message, suggestion, details) = warnings.remove(0);
            check.message = message;
            check.suggestion = Some(suggestion);
            check.details = details;
            check.status = Some(CheckStatus::Warn);
        }
        n => {
            check.message = format!(".engramdb/config.toml has {n} problems");
            let mut suggestions = Vec::new();
            for (message, suggestion, details) in warnings {
                check.details.push(message);
                check.details.extend(details);
                suggestions.push(suggestion);
            }
            check.suggestion = Some(suggestions.join(". "));
            check.status = Some(CheckStatus::Warn);
        }
    }
    check
}

/// Check `.engramdb/config.toml` syntax and values.
async fn check_config_file(dir: &Path) -> EnvironmentCheck {
    let config_path = dir.join(".engramdb").join("config.toml");
    if !config_path.exists() {
        return EnvironmentCheck {
            name: "Config file".to_string(),
            passed: true,
            message: "not present (using defaults)".to_string(),
            suggestion: None,
            details: vec![],
            status: None,
        };
    }
    match crate::storage::config::load_config(&config_path).await {
        Ok(config) => match config.validate() {
            // A leftover `[daemon]` or `[security]` table is ignored, not
            // invalid: warn (the user's settings are silently not applying)
            // without failing the check or the exit code.
            Ok(()) => config_warnings(&config_path, &config),
            Err(e) => EnvironmentCheck {
                name: "Config file".to_string(),
                passed: false,
                message: format!("invalid values: {}", e),
                suggestion: Some("Fix the values in .engramdb/config.toml".to_string()),
                details: vec![],
                status: None,
            },
        },
        Err(e) => EnvironmentCheck {
            name: "Config file".to_string(),
            passed: false,
            message: format!("parse error: {}", e),
            suggestion: Some("Fix the syntax in .engramdb/config.toml".to_string()),
            details: vec![],
            status: None,
        },
    }
}

/// One `engramdb hook <subcommand>` wiring found in a Claude Code config.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ConfiguredHook {
    /// The Claude Code event it is wired to, e.g. `UserPromptSubmit`.
    event: String,
    /// The `hook` subcommand it invokes, e.g. `user-prompt-submit`.
    subcommand: String,
    /// Where the wiring lives, for the details lines.
    source: String,
}

/// Extract the `hook` subcommand from a configured command line.
///
/// Recognizes `engramdb`, an absolute path to it, and `engramdb.exe`, then
/// takes the first bare token after `hook`. Anything that is not a plausible
/// subcommand name (lowercase kebab-case) yields `None` rather than a guess —
/// that way a shape this parser does not model, such as a global flag's value
/// in `engramdb hook --dir . pre-tool-use`, is skipped instead of being
/// reported as an unsupported hook.
fn hook_subcommand_of(command: &str) -> Option<&str> {
    let mut tokens = command.split_whitespace();
    let program = tokens.next()?;
    let stem = Path::new(program).file_stem()?.to_str()?;
    if stem != "engramdb" {
        return None;
    }
    // Skip anything before `hook` (global flags may precede the subcommand).
    tokens.by_ref().find(|t| *t == "hook")?;
    let candidate = tokens.find(|t| !t.starts_with('-'))?;
    let plausible = !candidate.is_empty()
        && candidate.starts_with(|c: char| c.is_ascii_lowercase())
        && candidate
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-');
    plausible.then_some(candidate)
}

/// Collect the engramdb hook wirings out of a Claude Code `hooks` object,
/// which has the shape `{"<Event>": [{"hooks": [{"command": "..."}]}]}`.
fn collect_hooks_from(hooks: &serde_json::Value, source: &str, out: &mut Vec<ConfiguredHook>) {
    let Some(events) = hooks.as_object() else {
        return;
    };
    for (event, matchers) in events {
        let Some(matchers) = matchers.as_array() else {
            continue;
        };
        for matcher in matchers {
            let Some(entries) = matcher.get("hooks").and_then(|h| h.as_array()) else {
                continue;
            };
            for entry in entries {
                let Some(command) = entry.get("command").and_then(|c| c.as_str()) else {
                    continue;
                };
                if let Some(subcommand) = hook_subcommand_of(command) {
                    out.push(ConfiguredHook {
                        event: event.clone(),
                        subcommand: subcommand.to_string(),
                        source: source.to_string(),
                    });
                }
            }
        }
    }
}

/// Read a JSON file and harvest its top-level `hooks` object, if any.
fn collect_hooks_from_file(path: &Path, source: &str, out: &mut Vec<ConfiguredHook>) {
    let Ok(contents) = crate::storage::bounded_read::read_text(
        path,
        crate::storage::bounded_read::MAX_CONFIG_BYTES,
    ) else {
        return;
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(&contents) else {
        return;
    };
    if let Some(hooks) = value.get("hooks") {
        collect_hooks_from(hooks, source, out);
    }
}

/// Find the installed engram plugin's `plugin.json` under `~/.claude/plugins/`.
///
/// The marketplace decides the on-disk layout, so rather than hardcode a path
/// this walks a bounded depth looking for `.claude-plugin/plugin.json`.
///
/// Plugin sources are git checkouts, so the walk prunes the directories that
/// would otherwise dominate it (`node_modules`, `.git`, `target`) — doctor runs
/// interactively and must not spend its time in someone's dependency tree.
fn find_installed_plugin_manifests(plugins_dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth == 0 {
        return;
    }
    let manifest = plugins_dir.join(".claude-plugin").join("plugin.json");
    if manifest.is_file() {
        out.push(manifest);
    }
    let Ok(entries) = std::fs::read_dir(plugins_dir) else {
        return;
    };
    for entry in entries.flatten() {
        if !entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
            continue;
        }
        let name = entry.file_name();
        // `.claude-plugin` is handled above; don't descend into it again.
        if matches!(
            name.to_str(),
            Some(".claude-plugin") | Some("node_modules") | Some(".git") | Some("target")
        ) {
            continue;
        }
        find_installed_plugin_manifests(&entry.path(), depth - 1, out);
    }
}

/// Gather every engramdb hook wiring Claude Code could act on for this project.
///
/// Covers user scope (`~/.claude/`, or `CLAUDE_CONFIG_DIR`), project scope (`<dir>/.claude/`, written
/// by a plain `engramdb setup`), the `.local.json` overlays, and the installed
/// plugin's manifest. The plugin is the source that most often runs ahead of
/// the binary: `/plugin update` re-reads the repo while the binary only moves
/// on an explicit reinstall.
fn collect_configured_hooks(dir: &Path) -> Vec<ConfiguredHook> {
    let mut found = Vec::new();

    if let Ok(claude) = crate::storage::transcripts::claude_home() {
        collect_hooks_from_file(
            &claude.join("settings.json"),
            "~/.claude/settings.json",
            &mut found,
        );
        collect_hooks_from_file(
            &claude.join("settings.local.json"),
            "~/.claude/settings.local.json",
            &mut found,
        );

        let mut manifests = Vec::new();
        find_installed_plugin_manifests(&claude.join("plugins"), 5, &mut manifests);
        for manifest in manifests {
            collect_hooks_from_file(&manifest, "installed plugin", &mut found);
        }
    }

    let project_claude = dir.join(".claude");
    collect_hooks_from_file(
        &project_claude.join("settings.json"),
        ".claude/settings.json",
        &mut found,
    );
    collect_hooks_from_file(
        &project_claude.join("settings.local.json"),
        ".claude/settings.local.json",
        &mut found,
    );

    found
}

/// Check the Claude Code hook configuration against what this binary can serve.
///
/// The hook wiring and the binary are installed by independent mechanisms — a
/// plugin marketplace update versus `cargo install` — so a config can name a
/// `hook` subcommand this build never shipped. Claude Code treats a non-zero
/// hook exit as *blocking*, so that skew used to reject every prompt with
/// `unrecognized subcommand`. The binary now fails open on an unknown event
/// (see `warn_unknown_hook` in `engram-cli`); this check is what makes the
/// skew visible instead of silently dropping the hook.
///
/// `supported` is injected by the caller because the subcommand list is
/// derived from `engram-cli`'s clap enum, and `ops` must not depend upward on
/// the CLI — the same reason `daemon_check` is passed in.
///
/// Reported as a `Warn`, never a failure: a stale hook degrades context but
/// breaks nothing, and flipping doctor's exit code for it would be wrong.
fn check_hook_config(dir: &Path, supported: &[String]) -> EnvironmentCheck {
    let configured = collect_configured_hooks(dir);
    let name = "Hook configuration".to_string();

    if configured.is_empty() {
        return EnvironmentCheck {
            name,
            passed: true,
            message: "not configured".to_string(),
            suggestion: Some(
                "Install the Claude Code plugin to configure hooks automatically".to_string(),
            ),
            details: vec![],
            status: Some(CheckStatus::Warn),
        };
    }

    let unsupported: Vec<&ConfiguredHook> = configured
        .iter()
        .filter(|h| !supported.iter().any(|s| s == &h.subcommand))
        .collect();

    if unsupported.is_empty() {
        return EnvironmentCheck {
            name,
            passed: true,
            message: format!("configured ({} hooks)", configured.len()),
            suggestion: None,
            details: vec![],
            status: None,
        };
    }

    let details = unsupported
        .iter()
        .map(|h| {
            format!(
                "{}: `engramdb hook {}` not supported by this binary (from {})",
                h.event, h.subcommand, h.source
            )
        })
        .collect();

    EnvironmentCheck {
        name,
        passed: true,
        message: format!(
            "{} of {} configured hooks unsupported by engramdb {}",
            unsupported.len(),
            configured.len(),
            env!("CARGO_PKG_VERSION"),
        ),
        suggestion: Some(
            "Your Claude Code hook configuration is newer than this binary. Reinstall with \
             `cargo install --locked --git https://github.com/egeapak/engramdb engram-cli --force`"
                .to_string(),
        ),
        details,
        status: Some(CheckStatus::Warn),
    }
}

/// Check whether the store's stored embedding fingerprint matches the
/// model the current config would use. A mismatch/untracked store means
/// search is served from stale or mixed vectors until a reindex.
async fn check_embedding_model_identity(
    dir: &Path,
    project_id: &str,
    store: Option<&MemoryStore>,
) -> EnvironmentCheck {
    use crate::storage::{embedding_status, EmbeddingModelStatus};

    let name = "Embedding model identity".to_string();
    let config_path = dir.join(".engramdb").join("config.toml");
    let config = crate::storage::config::load_config_or_default(&config_path).await;
    // This machine's index state, never the committed manifest (ST-2).
    let stored = match crate::storage::paths::index_state_path(project_id) {
        Ok(path) => crate::storage::index_state::read(&path, dir)
            .await
            .and_then(|s| s.embedding),
        Err(_) => None,
    };

    let Some(expected) = super::expected_embedding_fingerprint(&config) else {
        return EnvironmentCheck {
            name,
            passed: true,
            message: "no local or Ollama embedding model resolved from config".to_string(),
            suggestion: None,
            details: vec![],
            status: None,
        };
    };

    let reindex = "run `engramdb reindex --embeddings-only` to re-embed and stamp the store";
    // No vector at all (a fresh clone, an empty store) is not a store whose
    // vectors nobody can name.
    let no_vectors = match store {
        Some(s) => matches!(s.has_any_chunks().await, Ok(false)),
        None => false,
    };
    // `Untracked` is advisory: the fingerprint is only stamped by `reindex`,
    // never by `add`, so every normally-used store is "untracked (legacy
    // store)" until its first reindex even though semantic search works fine.
    // Render it as a warning so it never flips the exit code. `Mismatch` and
    // `DimensionMismatch` are genuine correctness bugs (search served from
    // stale/mixed vectors) and stay hard failures.
    let (passed, message, suggestion, status) = match embedding_status(
        stored.as_ref(),
        &expected.model,
        expected.dimensions,
        expected.composition.as_deref(),
    ) {
        EmbeddingModelStatus::Match => (true, format!("ok: {}", expected.model), None, None),
        EmbeddingModelStatus::Untracked { current } if no_vectors => (
            true,
            format!("no vectors yet; current model {current}"),
            None,
            Some(CheckStatus::Info),
        ),
        EmbeddingModelStatus::Untracked { current } => (
            true,
            format!("untracked (legacy store); current model {current}"),
            Some(reindex.to_string()),
            Some(CheckStatus::Warn),
        ),
        EmbeddingModelStatus::Mismatch { stored, current } => (
            false,
            format!(
                "MISMATCH: stored {stored}, current {current} — search uses stale/mixed vectors"
            ),
            Some(reindex.to_string()),
            None,
        ),
        EmbeddingModelStatus::DimensionMismatch { stored, current } => (
            false,
            format!("DIMENSION MISMATCH: stored {stored}d vs current {current}d"),
            Some(reindex.to_string()),
            None,
        ),
        // Advisory like Untracked: old vectors still work, they just lack the
        // metadata row (or unexpectedly carry one) — ranking skew, not
        // corruption. Warn without flipping the exit code.
        EmbeddingModelStatus::CompositionMismatch { stored, current } => (
            true,
            format!(
                "composition changed: stored {}, current {} — old memories rank \
                 without title/tag signal",
                stored.as_deref().unwrap_or("legacy"),
                current.as_deref().unwrap_or("legacy")
            ),
            Some(reindex.to_string()),
            Some(CheckStatus::Warn),
        ),
    };
    EnvironmentCheck {
        name,
        passed,
        message,
        suggestion,
        details: vec![],
        status,
    }
}

/// For each group this project subscribes to, check that the group store is
/// readable and that its embedding fingerprint aligns with the project's own.
///
/// A **drift** (the group embedded its vectors with a different model than the
/// project) means cross-store scores are computed by different models and are
/// not directly comparable — the merged ranking can be skewed. P2's post-merge
/// rerank equalization is the model-agnostic fix; until then, reindexing the
/// group (or the project) onto a shared embedding model realigns them. An
/// **unreadable** subscribed store means that group's memories silently vanish
/// from this project's queries, so it is surfaced here rather than only logged
/// on the hot path. Both are advisory (never flip the exit code): the project's
/// own operation is unaffected.
///
/// Returns an empty vec when the project subscribes to no groups, so the caller
/// can omit the whole subsection.
async fn check_subscribed_groups(dir: &Path) -> Vec<EnvironmentCheck> {
    use crate::storage::registry::subscriptions_of;
    use crate::storage::RegistryBackend;

    let project_id = crate::storage::project_id::compute_project_id(dir);
    let Some(reg) = (match crate::storage::FileRegistry::global() {
        Ok(r) => r.load().await.ok(),
        Err(_) => None,
    }) else {
        return Vec::new();
    };
    let subs = subscriptions_of(&reg, &project_id);
    if subs.is_empty() {
        return Vec::new();
    }

    // The project's *expected* (config-derived) embedding fingerprint is the
    // yardstick each subscribed group is compared against. We deliberately use
    // expected rather than the project's *stored* manifest fingerprint: the
    // common case is an untracked project store (only `reindex` stamps a
    // fingerprint) that nonetheless embeds with the default model, and expected
    // captures that where stored would be `None`. The one case this misses — a
    // project whose stored vectors drifted from its config — is already
    // hard-failed by `check_embedding_model_identity`, and using expected keeps
    // this check consistent with the P2 equalizer
    // (`cross_store_equalization_needed`), which is config-only. `None` here ⇒
    // the project resolves no embedding model (keyword-only), so there is
    // nothing to drift from and we report readability only.
    let config_path = dir.join(".engramdb").join("config.toml");
    let config = crate::storage::config::load_config_or_default(&config_path).await;
    let project_fp = super::expected_embedding_fingerprint(&config);

    let mut checks = Vec::new();
    for gid in subs {
        let name = reg
            .groups
            .iter()
            .find(|g| &g.group_id == gid)
            .map(|g| g.name.clone())
            .unwrap_or_else(|| gid.clone());
        checks.push(check_one_group(gid, &name, project_fp.as_ref()).await);
    }
    checks
}

/// Readability + fingerprint-alignment check for a single subscribed group.
/// See [`check_subscribed_groups`] for the rationale and severities.
async fn check_one_group(
    gid: &str,
    name: &str,
    project_fp: Option<&crate::storage::manifest::EmbeddingFingerprint>,
) -> EnvironmentCheck {
    use crate::storage::{embedding_status, EmbeddingModelStatus};

    let check_name = format!("Group '{name}'");
    let store_dir = match crate::storage::paths::group_store_dir(gid) {
        Ok(d) => d,
        Err(e) => {
            // Advisory like every other branch here — a path-resolution failure
            // must not flip the exit code (see the fn doc: cross-store issues
            // never fail the project's own run).
            return EnvironmentCheck {
                name: check_name,
                passed: true,
                message: format!("cannot resolve group store path: {e}"),
                suggestion: None,
                details: vec![],
                status: Some(CheckStatus::Warn),
            };
        }
    };
    let engramdb_dir = crate::storage::paths::project_dir(&store_dir);

    // Never written to → empty, not a problem (and don't create it just to
    // count). This is the empty side of the empty-vs-corrupt distinction.
    if !engramdb_dir.exists() {
        return EnvironmentCheck {
            name: check_name,
            passed: true,
            message: format!("subscribed (id: {gid}); no memories yet"),
            suggestion: None,
            details: vec![],
            status: Some(CheckStatus::Info),
        };
    }

    // Readability: a store dir that exists but won't open/count is corrupt —
    // its memories silently drop out of fan-in.
    let count = match crate::storage::MemoryStore::open_group(gid).await {
        Ok(store) => store.count().await.unwrap_or(0),
        Err(e) => {
            return EnvironmentCheck {
                name: check_name,
                passed: true,
                message: format!("UNREADABLE (id: {gid}): {e}"),
                suggestion: Some(
                    "the group store is corrupt; its memories drop out of this project's \
                     queries. Recreate or reindex the group store."
                        .to_string(),
                ),
                details: vec![],
                status: Some(CheckStatus::Warn),
            };
        }
    };

    // Fingerprint alignment. With no project-side model resolved there's
    // nothing to compare — report readability only.
    let Some(pfp) = project_fp else {
        return EnvironmentCheck {
            name: check_name,
            passed: true,
            message: format!("subscribed (id: {gid}); {count} memories"),
            suggestion: None,
            details: vec![],
            status: Some(CheckStatus::Info),
        };
    };

    let group_fp = match crate::storage::paths::index_state_path(gid) {
        Ok(path) => crate::storage::index_state::read(&path, &store_dir)
            .await
            .and_then(|s| s.embedding),
        Err(_) => None,
    };

    let realign = "reindex the group (or the project) onto a shared embedding model, or rely on \
                   the post-merge rerank pass to equalize scores";
    let (passed, message, suggestion, status) = match embedding_status(
        group_fp.as_ref(),
        &pfp.model,
        pfp.dimensions,
        pfp.composition.as_deref(),
    ) {
        EmbeddingModelStatus::Match => (
            true,
            format!("aligned on {}; {count} memories", pfp.model),
            None,
            Some(CheckStatus::Pass),
        ),
        // The group store predates fingerprint stamping. Its vectors may or may
        // not match; we can't tell, so advise a reindex but don't alarm.
        EmbeddingModelStatus::Untracked { .. } => (
            true,
            format!("group store not fingerprinted (legacy); {count} memories"),
            Some("run `engramdb reindex --embeddings-only` on the group to stamp it".to_string()),
            Some(CheckStatus::Info),
        ),
        EmbeddingModelStatus::Mismatch { stored, current } => (
            true,
            format!(
                "MODEL DRIFT: group embedded with {stored}, project uses {current} — cross-store \
                 ranking may be skewed ({count} memories)"
            ),
            Some(realign.to_string()),
            Some(CheckStatus::Warn),
        ),
        EmbeddingModelStatus::DimensionMismatch { stored, current } => (
            true,
            format!(
                "DIMENSION DRIFT: group {stored}d vs project {current}d — cross-store ranking may \
                 be skewed ({count} memories)"
            ),
            Some(realign.to_string()),
            Some(CheckStatus::Warn),
        ),
        // Composition-only drift (title/tag signal) is minor ranking skew, not
        // model incompatibility.
        EmbeddingModelStatus::CompositionMismatch { .. } => (
            true,
            format!(
                "composition differs from project's; minor cross-store ranking skew ({count} \
                 memories)"
            ),
            Some(realign.to_string()),
            Some(CheckStatus::Info),
        ),
    };
    EnvironmentCheck {
        name: check_name,
        passed,
        message,
        suggestion,
        details: vec![],
        status,
    }
}

/// Render a duration as a coarse "N unit(s)" string, picking the single largest
/// whole unit. Diagnostics only, so it favors readability over precision.
fn humanize_interval(d: Duration) -> String {
    let secs = d.as_secs();
    let (value, unit) = if secs < 60 {
        (secs, "second")
    } else if secs < 3600 {
        (secs / 60, "minute")
    } else if secs < 86_400 {
        (secs / 3600, "hour")
    } else {
        (secs / 86_400, "day")
    };
    format!("{value} {unit}{}", if value == 1 { "" } else { "s" })
}

/// Report auto-maintenance status (the `[maintenance]` section): whether the
/// throttled main-worktree housekeeping pass is enabled, its interval, and when
/// it last ran. Always informational — auto-maintenance is best-effort, so it
/// never counts as a failure.
async fn check_maintenance(dir: &Path) -> EnvironmentCheck {
    let config_path = dir.join(".engramdb").join("config.toml");
    let config = crate::storage::config::load_config_or_default(&config_path).await;
    let status = crate::ops::maintenance_status(&config.maintenance).await;

    if !status.enabled {
        return EnvironmentCheck {
            name: "Auto-maintenance".to_string(),
            passed: true,
            message: "disabled".to_string(),
            suggestion: None,
            details: vec![],
            status: Some(CheckStatus::Info),
        };
    }

    let last_run = match status.last_run {
        Some(t) => t
            .elapsed()
            .map(|e| format!("{} ago", humanize_interval(e)))
            .unwrap_or_else(|_| "just now".to_string()),
        None => "never".to_string(),
    };

    EnvironmentCheck {
        name: "Auto-maintenance".to_string(),
        passed: true,
        message: format!("enabled (every {})", humanize_interval(status.interval)),
        suggestion: None,
        details: vec![format!("last run: {last_run}")],
        status: Some(CheckStatus::Info),
    }
}

/// The `[security]` switches in force in this process, where each came
/// from, and any `ENGRAMDB_*` setting variable that does not parse (a Fail:
/// the setting it names is not applying).
async fn check_global_settings() -> EnvironmentCheck {
    let profile = crate::storage::config::security_profile();
    let config = crate::storage::config::load_global_config_or_default().await;
    global_settings_check(&config, profile, &invalid_setting_variables(profile))
}

/// The invalid setting variables of this process, as messages.
fn invalid_setting_variables(profile: crate::types::SecurityProfile) -> Vec<String> {
    let mut scratch = crate::types::GlobalConfig::default();
    scratch
        .apply_env(profile, &crate::storage::config::process_env)
        .iter()
        .map(ToString::to_string)
        .collect()
}

/// The "Global settings" check for `config`, resolved in a process of
/// `profile`, with `invalid` the variables that did not parse.
fn global_settings_check(
    config: &crate::types::GlobalConfig,
    profile: crate::types::SecurityProfile,
    invalid: &[String],
) -> EnvironmentCheck {
    let security = config.effective_security(profile);
    let mut details: Vec<String> = security
        .switches()
        .iter()
        .map(|s| format!("{} = {} ({})", s.key, s.value, s.source))
        .collect();
    if profile == crate::types::SecurityProfile::Local {
        let ignored: Vec<&str> = crate::types::SecurityConfig::SETTINGS
            .iter()
            .map(|s| s.env)
            .filter(|env| crate::storage::config::process_env(env).is_some())
            .collect();
        if !ignored.is_empty() {
            details.push(format!(
                "ignored here (only `serve --listen` reads them): {}",
                ignored.join(", ")
            ));
        }
    }
    if !invalid.is_empty() {
        details.extend(invalid.iter().map(|e| format!("invalid: {e}")));
        return EnvironmentCheck {
            name: "Global settings".to_string(),
            passed: false,
            message: format!("{} invalid ENGRAMDB_* setting variable(s)", invalid.len()),
            suggestion: Some(
                "Fix or unset the variables listed; each one is ignored until it parses"
                    .to_string(),
            ),
            details,
            status: None,
        };
    }
    EnvironmentCheck {
        name: "Global settings".to_string(),
        passed: true,
        message: format!("{profile} profile"),
        suggestion: None,
        details,
        status: Some(CheckStatus::Info),
    }
}

/// Informational check showing the active embedding backend and model from config.
async fn check_embedding_backend(dir: &Path) -> EnvironmentCheck {
    let config_path = dir.join(".engramdb").join("config.toml");
    let config = crate::storage::config::load_config_or_default(&config_path).await;

    EnvironmentCheck {
        name: "Embedding backend".to_string(),
        passed: true,
        message: format!(
            "{} (model: {})",
            config.embeddings.backend,
            super::provider_display_name(&config.embeddings.provider)
        ),
        suggestion: None,
        details: vec![],
        status: None,
    }
}

/// Describe each model EngramDB will load for the current config: which
/// model it is and what it is used for.
///
/// All entries are informational (`CheckStatus::Info`) — they report the
/// configured setup, never a pass/fail. The embedding model is always
/// listed; the reranker, NLI, and title models only appear when their
/// feature is enabled in config (otherwise no model is loaded for them).
async fn check_active_models(dir: &Path) -> Vec<EnvironmentCheck> {
    let config_path = dir.join(".engramdb").join("config.toml");
    let config = crate::storage::config::load_config_or_default(&config_path).await;

    let info = |name: &str, message: String, detail: &str| EnvironmentCheck {
        name: name.to_string(),
        passed: true,
        message,
        suggestion: None,
        details: vec![detail.to_string()],
        status: Some(CheckStatus::Info),
    };

    let mut checks = Vec::new();

    // Embedding model — always loaded; powers semantic search.
    let embed_model = super::expected_embedding_fingerprint(&config)
        .map(|fp| fp.model)
        .unwrap_or_else(|| config.embeddings.provider.clone());
    checks.push(info(
        "Embedding model",
        format!("{embed_model} ({}d)", config.embeddings.dimensions),
        "Local bi-encoder; embeds memories and queries into vectors so \
         search can rank by semantic similarity.",
    ));

    // Reranker — optional; refines the initial ranking.
    if config.rerank.enabled {
        checks.push(info(
            "Reranker model",
            config.rerank.model.clone(),
            "Cross-encoder that re-scores the top candidates by jointly reading \
             query and document — slower but sharper relevance than the bi-encoder.",
        ));
    }

    // NLI — optional; drives the challenge/contradiction flow.
    if config.nli.enabled {
        checks.push(info(
            "NLI model",
            config.nli.model.clone(),
            "Natural-language-inference model; flags memories that contradict \
             each other for the `challenge` review flow.",
        ));
    }

    // Title generation — keyword needs no model; T5 loads one; none disables it.
    match config.title.strategy {
        crate::types::TitleStrategy::T5 => checks.push(info(
            "Title model",
            "Xenova/t5-small (int8)".to_string(),
            "T5-small abstractive summarizer; generates a memory title when the \
             caller doesn't supply one.",
        )),
        crate::types::TitleStrategy::Keyword => checks.push(info(
            "Title generation",
            "keyword (RAKE)".to_string(),
            "In-process RAKE keyword extraction; no model is loaded.",
        )),
        crate::types::TitleStrategy::None => checks.push(info(
            "Title generation",
            "disabled".to_string(),
            "Automatic title generation is off; no model is loaded.",
        )),
    }

    checks
}

/// Load every model the current config would use (plus any optional model
/// that is already downloaded) and run a tiny inference to confirm it works.
///
/// Returns one [`EnvironmentCheck`] per model role:
/// - `Pass` — the model loaded and a test inference succeeded.
/// - `Fail` — the model is present/enabled but loading or inference failed.
/// - `Info` — nothing to validate (the model is neither enabled nor
///   downloaded), so it is skipped.
///
/// A model that is enabled in config *or* already downloaded is exercised, so
/// a model you pulled but haven't switched on yet is still checked. Download
/// detection uses the HuggingFace cache layout for hub models (embedding, NLI,
/// T5); the reranker is keyed off `[rerank].enabled` and checked by
/// loading it.
pub async fn validate_models(config: &crate::types::EngramConfig) -> Vec<EnvironmentCheck> {
    use std::time::Instant;

    let mut vcfg = config.clone();
    vcfg.nli.enabled =
        config.nli.enabled || crate::storage::paths::hf_repo_cached(&config.nli.model);
    // T5 titling needs the local engine; without it the `t5` module is
    // compiled out.
    #[cfg(feature = "burn")]
    if config.title.strategy != crate::title::TitleStrategy::T5
        && crate::storage::paths::hf_repo_cached(crate::title::t5::DEFAULT_T5_MODEL.repo)
    {
        vcfg.title.strategy = crate::title::TitleStrategy::T5;
    }

    // One heavyweight load of the whole bundle (embedding always; the others
    // per the flags above). The CLI is one-shot, so a single session each.
    let providers = super::resolve_engine_providers(&vcfg, None, 1);

    let pass = |name: &str, message: String| EnvironmentCheck {
        name: name.to_string(),
        passed: true,
        message,
        suggestion: None,
        details: vec![],
        status: Some(CheckStatus::Pass),
    };
    let fail = |name: &str, message: String, hint: &str| EnvironmentCheck {
        name: name.to_string(),
        passed: false,
        message,
        suggestion: Some(hint.to_string()),
        details: vec![],
        status: None,
    };
    let skip = |name: &str, message: String| EnvironmentCheck {
        name: name.to_string(),
        passed: true,
        message,
        suggestion: None,
        details: vec![],
        status: Some(CheckStatus::Info),
    };

    let mut checks = Vec::new();

    // Embedding — always loaded.
    match &providers.embedding {
        Some(p) => {
            let t = Instant::now();
            match p.embed("EngramDB model validation probe").await {
                Ok(v)
                    if !v.is_empty()
                        && v.len() == p.dimensions()
                        && v.iter().all(|f| f.is_finite()) =>
                {
                    checks.push(pass(
                        "Embedding model",
                        format!(
                            "ok — {} ({}d) in {}ms",
                            p.model_id(),
                            v.len(),
                            t.elapsed().as_millis()
                        ),
                    ))
                }
                Ok(v) => checks.push(fail(
                    "Embedding model",
                    format!(
                        "produced an unusable vector ({} dims, expected {})",
                        v.len(),
                        p.dimensions()
                    ),
                    "Run `engramdb reindex --embeddings-only` after fixing the model",
                )),
                Err(e) => checks.push(fail(
                    "Embedding model",
                    format!("inference failed: {e}"),
                    "Re-download the embedding model with `engramdb init`",
                )),
            }
        }
        None => checks.push(fail(
            "Embedding model",
            "failed to load".to_string(),
            "Run `engramdb init` to (re)download the embedding model",
        )),
    }

    // NLI — enabled or downloaded.
    if vcfg.nli.enabled {
        match &providers.nli {
            Some(p) => {
                let t = Instant::now();
                match p.classify("The sky is blue.", "The sky is not blue.").await {
                    Ok(_) => checks.push(pass(
                        "NLI model",
                        format!("ok — {} in {}ms", config.nli.model, t.elapsed().as_millis()),
                    )),
                    Err(e) => checks.push(fail(
                        "NLI model",
                        format!("inference failed: {e}"),
                        "Re-download the NLI model",
                    )),
                }
            }
            None => checks.push(fail(
                "NLI model",
                "present but failed to load".to_string(),
                "Re-download the NLI model",
            )),
        }
    } else {
        checks.push(skip(
            "NLI model",
            "not enabled and not downloaded (skipped)".to_string(),
        ));
    }

    // Reranker — keyed off config and checked by loading it.
    if config.rerank.enabled {
        match &providers.reranker {
            Some(p) => {
                let t = Instant::now();
                let docs = vec![
                    "a relevant document about memory stores".to_string(),
                    "unrelated text".to_string(),
                ];
                match p.rerank("memory store health", &docs).await {
                    Ok(_) => checks.push(pass(
                        "Reranker model",
                        format!(
                            "ok — {} in {}ms",
                            config.rerank.model,
                            t.elapsed().as_millis()
                        ),
                    )),
                    Err(e) => checks.push(fail(
                        "Reranker model",
                        format!("inference failed: {e}"),
                        "Re-download the reranker model",
                    )),
                }
            }
            None => checks.push(fail(
                "Reranker model",
                "enabled but failed to load".to_string(),
                "Re-download the reranker model",
            )),
        }
    } else {
        checks.push(skip(
            "Reranker model",
            "disabled in config (skipped)".to_string(),
        ));
    }

    // T5 title — enabled or downloaded.
    if vcfg.title.strategy == crate::title::TitleStrategy::T5 {
        match &providers.title {
            Some(p) => {
                let t = Instant::now();
                match p
                    .generate(
                        "EngramDB is a project-scoped persistent memory store for coding agents.",
                    )
                    .await
                {
                    Ok(_) => checks.push(pass(
                        "Title model",
                        format!("ok — Xenova/t5-small in {}ms", t.elapsed().as_millis()),
                    )),
                    Err(e) => checks.push(fail(
                        "Title model",
                        format!("inference failed: {e}"),
                        "Re-download the T5 title model",
                    )),
                }
            }
            None => checks.push(fail(
                "Title model",
                "present but failed to load".to_string(),
                "Re-download the T5 title model",
            )),
        }
    } else {
        checks.push(skip(
            "Title model",
            "keyword titling (no model) — skipped".to_string(),
        ));
    }

    checks
}

/// Check Ollama connectivity with a 3-second timeout.
#[cfg(feature = "ollama")]
async fn check_ollama_connectivity(dir: &Path) -> EnvironmentCheck {
    let config_path = dir.join(".engramdb").join("config.toml");
    let config = crate::storage::config::load_config_or_default(&config_path).await;
    let ollama_is_backend = config.embeddings.backend == crate::types::EmbeddingBackend::Ollama;

    let client = match reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(3))
        .build()
    {
        Ok(c) => c,
        Err(_) => {
            return EnvironmentCheck {
                name: "Ollama connectivity".to_string(),
                passed: !ollama_is_backend,
                message: "HTTP client error".to_string(),
                suggestion: Some("Check reqwest/TLS configuration".to_string()),
                details: vec![],
                status: None,
            };
        }
    };

    match client.get("http://localhost:11434").send().await {
        Ok(resp) if resp.status().is_success() => EnvironmentCheck {
            name: "Ollama connectivity".to_string(),
            passed: true,
            message: "reachable at http://localhost:11434".to_string(),
            suggestion: None,
            details: vec![],
            status: None,
        },
        _ => {
            if ollama_is_backend {
                EnvironmentCheck {
                    name: "Ollama connectivity".to_string(),
                    passed: false,
                    message: "unreachable".to_string(),
                    suggestion: Some(
                        "Start Ollama with `ollama serve` or check connection".to_string(),
                    ),
                    details: vec![],
                    status: None,
                }
            } else {
                EnvironmentCheck {
                    name: "Ollama connectivity".to_string(),
                    passed: true,
                    message: "unreachable (not configured as backend)".to_string(),
                    suggestion: None,
                    details: vec![],
                    status: None,
                }
            }
        }
    }
}

/// Build registry checks from pre-loaded registry info.
fn build_registry_checks(info: &RegistryInfo) -> Vec<EnvironmentCheck> {
    let mut checks = Vec::new();

    if !info.loaded {
        checks.push(EnvironmentCheck {
            name: "Registered projects".to_string(),
            passed: true,
            message: "registry unavailable".to_string(),
            suggestion: None,
            details: vec![],
            status: Some(CheckStatus::Warn),
        });
        return checks;
    }

    let stale = info.total_projects - info.reachable_projects;
    let mut details = vec![
        format!("registered: {}", info.total_projects),
        format!("reachable: {}", info.reachable_projects),
    ];
    if stale > 0 {
        details.push(format!("stale: {}", stale));
    }
    if info.orphan_dirs > 0 {
        details.push(format!("orphan data dirs: {}", info.orphan_dirs));
    }
    let needs_prune = stale > 0 || info.orphan_dirs > 0;
    checks.push(EnvironmentCheck {
        name: "Registered projects".to_string(),
        passed: true,
        message: format!("{} registered", info.total_projects),
        suggestion: if needs_prune {
            Some("Run `engramdb projects prune` to clean up".to_string())
        } else {
            None
        },
        details,
        status: if needs_prune {
            Some(CheckStatus::Warn)
        } else {
            None
        },
    });

    let total_hierarchy_issues =
        info.hierarchy_dangling + info.hierarchy_stale_parent + info.hierarchy_cycle;
    if total_hierarchy_issues > 0 {
        let mut h_details = Vec::new();
        if info.hierarchy_dangling > 0 {
            h_details.push(format!("dangling parent: {}", info.hierarchy_dangling));
        }
        if info.hierarchy_stale_parent > 0 {
            h_details.push(format!("stale parent: {}", info.hierarchy_stale_parent));
        }
        if info.hierarchy_cycle > 0 {
            h_details.push(format!("cycle: {}", info.hierarchy_cycle));
        }
        checks.push(EnvironmentCheck {
            name: "Project hierarchy".to_string(),
            passed: true,
            message: format!("{} sub-project(s) with broken parent link", total_hierarchy_issues),
            suggestion: Some(
                "Run `engramdb projects prune` to clear broken links (promotes affected sub-projects back to roots)".to_string(),
            ),
            details: h_details,
            status: Some(CheckStatus::Warn),
        });
    } else {
        checks.push(EnvironmentCheck {
            name: "Project hierarchy".to_string(),
            passed: true,
            message: "healthy".to_string(),
            suggestion: None,
            details: vec![],
            status: None,
        });
    }

    checks
}

/// Directory statistics from a single walk.
struct DirStats {
    total_size: u64,
    file_count: usize,
}

/// Compute directory stats (total size and file count) over every regular
/// file below `path`, hidden ones included.
///
/// Optionally filters by file extension (e.g. `Some("md")`).
/// Returns zeros if the directory doesn't exist or is unreadable; an
/// unreadable entry below it is skipped and the rest is still counted.
///
/// **Symlinks are never followed or counted.** `DirEntry::file_type` does not
/// traverse them, so a symlink is neither a file nor a directory here. The
/// model cache is a Hugging Face layout whose `snapshots/` entries are
/// symlinks into `blobs/`: following them would count every model twice, and
/// a directory symlink could point at an ancestor.
///
/// A plain sequential walk. This was `jwalk` (parallel), which is
/// unmaintained as of 0.9; the directories `doctor` sizes hold at most a few
/// thousand files, where the thread pool bought nothing measurable.
fn dir_stats(path: &Path, extension: Option<&str>) -> DirStats {
    let mut stats = DirStats {
        total_size: 0,
        file_count: 0,
    };
    let mut pending = vec![path.to_path_buf()];
    while let Some(dir) = pending.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            if file_type.is_dir() {
                pending.push(entry.path());
                continue;
            }
            if !file_type.is_file() {
                continue;
            }
            if let Some(ext) = extension {
                if Path::new(&entry.file_name())
                    .extension()
                    .and_then(|e| e.to_str())
                    != Some(ext)
                {
                    continue;
                }
            }
            if let Ok(meta) = entry.metadata() {
                stats.total_size += meta.len();
                stats.file_count += 1;
            }
        }
    }
    stats
}

/// Compute total size of a directory. Convenience wrapper around `dir_stats`.
fn dir_size(path: &Path) -> u64 {
    dir_stats(path, None).total_size
}

/// List top-level subdirectories with their sizes.
fn subdir_sizes(path: &Path) -> Vec<(String, u64)> {
    let mut results = Vec::new();
    if !path.exists() {
        return results;
    }
    let Ok(entries) = std::fs::read_dir(path) else {
        return results;
    };
    for entry in entries.filter_map(|e| e.ok()) {
        if entry.path().is_dir() {
            let name = entry.file_name().to_string_lossy().to_string();
            let size = dir_size(&entry.path());
            results.push((name, size));
        }
    }
    results
}

/// Format a byte count as a human-readable string (KB/MB/GB).
fn format_bytes(bytes: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = 1024 * KB;
    const GB: u64 = 1024 * MB;

    if bytes >= GB {
        format!("{:.1} GB", bytes as f64 / GB as f64)
    } else if bytes >= MB {
        format!("{:.1} MB", bytes as f64 / MB as f64)
    } else if bytes >= KB {
        format!("{:.1} KB", bytes as f64 / KB as f64)
    } else {
        format!("{} B", bytes)
    }
}

/// Check the recorded stats against the actual store count. The stats are
/// this machine's index state ([`crate::storage::index_state`]); the
/// committed manifest is still loaded so an unparseable one (a merge
/// conflict) is reported here.
async fn check_manifest_stats(dir: &Path, store: &MemoryStore) -> EnvironmentCheck {
    let manifest_path = dir.join(".engramdb").join("manifest.toml");
    if let Err(e) = crate::storage::manifest::load_manifest(&manifest_path).await {
        return EnvironmentCheck {
            name: "Manifest stats".to_string(),
            passed: false,
            message: format!("failed to load manifest: {}", e),
            suggestion: Some(
                "Fix .engramdb/manifest.toml (a merge conflict?), or delete it and run \
                 `engramdb init` to recreate it"
                    .to_string(),
            ),
            details: vec![],
            status: None,
        };
    }

    let actual_count = match store.count().await {
        Ok(c) => c,
        Err(e) => {
            return EnvironmentCheck {
                name: "Manifest stats".to_string(),
                passed: false,
                message: format!("failed to count memories: {}", e),
                suggestion: Some("Run `engramdb reindex` to repair".to_string()),
                details: vec![],
                status: None,
            };
        }
    };

    let recorded = store.index_state().await.map(|s| s.stats.memory_count);
    if recorded == Some(actual_count) {
        EnvironmentCheck {
            name: "Manifest stats".to_string(),
            passed: true,
            message: format!("memory_count {} matches index", actual_count),
            suggestion: None,
            details: vec![],
            status: None,
        }
    } else {
        EnvironmentCheck {
            name: "Manifest stats".to_string(),
            passed: true,
            message: match recorded {
                Some(n) => format!(
                    "index state says {} memories, index has {}",
                    n, actual_count
                ),
                None => format!("no index state recorded; index has {}", actual_count),
            },
            suggestion: Some("Run `engramdb reindex` to fix".to_string()),
            details: vec![],
            status: Some(CheckStatus::Warn),
        }
    }
}

/// Check for stale write locks.
async fn check_write_lock(project_id: &str) -> EnvironmentCheck {
    let lock_path = match crate::storage::paths::global_data_dir() {
        Ok(d) => d.join("projects").join(project_id).join("write.lock"),
        Err(_) => {
            return EnvironmentCheck {
                name: "Write lock".to_string(),
                passed: true,
                message: "could not determine data dir".to_string(),
                suggestion: None,
                details: vec![],
                status: None,
            };
        }
    };

    if !lock_path.exists() {
        return EnvironmentCheck {
            name: "Write lock".to_string(),
            passed: true,
            message: "no lock file".to_string(),
            suggestion: None,
            details: vec![],
            status: None,
        };
    }

    // Try to acquire an exclusive lock (non-blocking)
    match std::fs::File::options()
        .read(true)
        .write(true)
        .open(&lock_path)
    {
        Ok(file) => match file.try_lock() {
            Ok(()) => {
                let _ = file.unlock();
                EnvironmentCheck {
                    name: "Write lock".to_string(),
                    passed: true,
                    message: "no active writer".to_string(),
                    suggestion: None,
                    details: vec![],
                    status: None,
                }
            }
            Err(std::fs::TryLockError::WouldBlock) => EnvironmentCheck {
                name: "Write lock".to_string(),
                passed: true,
                message: "write lock held by active process".to_string(),
                suggestion: Some(
                    "Another process is writing; concurrent access may cause issues".to_string(),
                ),
                details: vec![],
                status: Some(CheckStatus::Warn),
            },
            Err(e) => EnvironmentCheck {
                name: "Write lock".to_string(),
                passed: false,
                message: format!("lock check failed: {}", e),
                suggestion: Some("Remove stale lock file or investigate the error".to_string()),
                details: vec![],
                status: None,
            },
        },
        Err(e) => EnvironmentCheck {
            name: "Write lock".to_string(),
            passed: false,
            message: format!("could not open lock file: {}", e),
            suggestion: Some("Check file permissions on the lock file".to_string()),
            details: vec![],
            status: None,
        },
    }
}

/// Ids with a file in both the shared and the personal directory
/// (`MemoryStore::cross_dir_duplicates`). One copy is indexed and read; the
/// other stays on disk, shadowed, because which one the user meant is not
/// something an unattended pass may decide. A `Warn`: nothing is lost yet,
/// but an edit to the shadowed copy would be invisible. `None` when there
/// are none.
async fn check_cross_dir_duplicates(store: &MemoryStore) -> Option<EnvironmentCheck> {
    let duplicates = match store.cross_dir_duplicates().await {
        Ok(d) if d.is_empty() => return None,
        Ok(d) => d,
        Err(e) => {
            return Some(EnvironmentCheck {
                name: "Shared/personal duplicates".to_string(),
                passed: true,
                message: format!("not checked: {e}"),
                suggestion: None,
                details: vec![],
                status: Some(CheckStatus::Warn),
            })
        }
    };
    let details = duplicates
        .iter()
        .map(|d| {
            let (kept, shadowed) = match d.winner {
                crate::storage::CrossDirWinner::Shared => (&d.shared, &d.personal),
                crate::storage::CrossDirWinner::Personal => (&d.personal, &d.shared),
            };
            format!(
                "{}: using {}, shadowed {}",
                d.id,
                kept.display(),
                shadowed.display()
            )
        })
        .collect();
    Some(EnvironmentCheck {
        name: "Shared/personal duplicates".to_string(),
        passed: true,
        message: format!(
            "{} memor{} a file in both the shared and the personal directory",
            duplicates.len(),
            if duplicates.len() == 1 {
                "y has"
            } else {
                "ies have"
            }
        ),
        suggestion: Some(
            "Only the newer copy (the personal one on a tie) is read. Delete the copy you do not \
             want; an `engramdb update` of the memory also removes the other one."
                .to_string(),
        ),
        details,
        status: Some(CheckStatus::Warn),
    })
}

/// Memory files moved aside because another file had their id
/// (`MemoryStore::files_set_aside`): only the user knows whether one is an
/// old version or a memory of its own. `None` when there are none.
async fn check_files_set_aside(store: &MemoryStore) -> Option<EnvironmentCheck> {
    let files = store.files_set_aside().await.ok()?;
    if files.is_empty() {
        return None;
    }
    Some(EnvironmentCheck {
        name: "Files moved aside".to_string(),
        passed: true,
        message: format!(
            "{} memory file{} had the same id as another one",
            files.len(),
            if files.len() == 1 { "" } else { "s" }
        ),
        suggestion: Some(
            "EngramDB does not read these files. If one holds a memory you want, add its content \
             again with `engramdb add`. Then delete the file."
                .to_string(),
        ),
        details: files.iter().map(|f| f.display().to_string()).collect(),
        status: Some(CheckStatus::Warn),
    })
}

/// Live memories with no vectors are invisible to semantic search.
///
/// Reported only for a store that uses embeddings (a recorded fingerprint, any
/// chunk row, or a config that names a model, as in a fresh clone, whose
/// files came with git and whose vectors did not): a store with embeddings
/// turned off legitimately has none. A `Warn`, never
/// a failure — a memory created a moment ago may still be embedding, and the
/// MCP shutdown drain is a bound, not a guarantee. A non-forced
/// `reindex --embeddings-only` embeds exactly these (no digest recorded ⇒
/// rebuild); `doctor --fix` forces a re-embed, which repairs it too.
async fn check_memory_vectors(store: &MemoryStore) -> Option<EnvironmentCheck> {
    let uses_embeddings = matches!(store.embedding_fingerprint().await, Ok(Some(_)))
        || matches!(store.has_any_chunks().await, Ok(true))
        || {
            let config_path = store.project_dir.join(".engramdb").join("config.toml");
            let config = crate::storage::config::load_config_or_default(&config_path).await;
            super::expected_embedding_fingerprint(&config).is_some()
        };
    if !uses_embeddings {
        return None;
    }
    // Only what has a file here: a row that belongs to another clone of the
    // project is not this checkout's to embed, so `--fix` could not clear it.
    let rows = async {
        let mut rows = store.list_for_filtering().await?;
        let here = store.local_file_ids().await?;
        rows.retain(|r| here.contains(&r.id));
        Ok::<_, crate::storage::StorageError>(rows)
    };
    let rows = match rows.await {
        Ok(rows) => rows,
        Err(e) => {
            return Some(EnvironmentCheck {
                name: "Memory vectors".to_string(),
                passed: true,
                message: format!("not checked: {e}"),
                suggestion: None,
                details: vec![],
                status: Some(CheckStatus::Warn),
            })
        }
    };
    let live: Vec<_> = rows.iter().filter(|r| r.invalidated_at.is_none()).collect();
    if live.is_empty() {
        return None;
    }
    let missing: Vec<&str> = live
        .iter()
        .filter(|r| !r.has_embedding)
        .map(|r| r.id.as_str())
        .collect();
    if missing.is_empty() {
        return Some(EnvironmentCheck {
            name: "Memory vectors".to_string(),
            passed: true,
            message: format!("all {} live memories have vectors", live.len()),
            suggestion: None,
            details: vec![],
            status: None,
        });
    }
    let mut details: Vec<String> = missing
        .iter()
        .take(5)
        // Whole: the ids of one minute share their first eight characters.
        .map(|id| (*id).to_owned())
        .collect();
    if missing.len() > 5 {
        details.push(format!("… and {} more", missing.len() - 5));
    }
    Some(EnvironmentCheck {
        name: "Memory vectors".to_string(),
        passed: true,
        message: format!(
            "{} memor{} no vectors and {} invisible to semantic search",
            missing.len(),
            if missing.len() == 1 {
                "y has"
            } else {
                "ies have"
            },
            if missing.len() == 1 { "is" } else { "are" },
        ),
        suggestion: Some("Run `engramdb reindex --embeddings-only`".to_string()),
        details,
        status: Some(CheckStatus::Warn),
    })
}

/// A per-store data directory other accounts can read (it holds personal
/// memories, conversation summaries and transcript copies). Writable opens
/// tighten one the user owns; this reports what is still loose, read-only.
fn check_store_data_dir(store: &MemoryStore) -> Option<EnvironmentCheck> {
    let root = crate::storage::paths::global_data_dir().ok()?;
    let dir = if store.is_global() {
        root.join("global")
    } else if store.is_group() {
        root.join("groups").join(&store.project_id)
    } else {
        root.join("projects").join(&store.project_id)
    };
    let problem = crate::storage::paths::private_dir_problem(&dir)?;
    Some(EnvironmentCheck {
        name: "Store data directory".to_string(),
        passed: true,
        message: problem,
        suggestion: Some(format!(
            "Restrict it to your account: `chmod 700 {}` (any writable command does this for a \
             directory you own)",
            dir.display()
        )),
        details: vec![],
        status: Some(CheckStatus::Warn),
    })
}

/// The name of [`check_legacy_lance`]'s check; `doctor --fix` offers to
/// delete the folder when it carries a suggestion.
pub const LEGACY_LANCE_CHECK: &str = "Old LanceDB data";

/// Reports a store's `lancedb/` folder, which 0.12 no longer reads (plan
/// D6): copied by 0.11 (a note; `doctor --fix` deletes it), or holding data
/// this binary lost (a warning naming it). Nothing when there is none.
async fn check_legacy_lance(store: &MemoryStore) -> Option<EnvironmentCheck> {
    use crate::storage::legacy_lance::LegacyLance;
    let state = store.legacy_lance().await;
    match &state {
        LegacyLance::Absent => None,
        LegacyLance::Imported { path, bytes } => {
            // A symlinked folder is never deleted through, so no fix is
            // offered for one.
            let deletable = {
                let state = state.clone();
                tokio::task::spawn_blocking(move || state.can_delete())
                    .await
                    .unwrap_or(false)
            };
            Some(EnvironmentCheck {
                name: LEGACY_LANCE_CHECK.to_string(),
                passed: true,
                message: format!(
                    "{} ({}) is no longer read: engramdb 0.11 copied what it holds into the \
                     index, or it holds nothing the index needs",
                    path.display(),
                    format_bytes(*bytes)
                ),
                suggestion: deletable
                    .then(|| "Run `engramdb doctor --fix` in a terminal to delete it".to_string()),
                details: vec![],
                status: Some(CheckStatus::Info),
            })
        }
        LegacyLance::NotImported { path, bytes, .. } | LegacyLance::Partly { path, bytes, .. } => {
            Some(EnvironmentCheck {
                name: LEGACY_LANCE_CHECK.to_string(),
                passed: true,
                message: store
                    .legacy_lost_data_message(&state)
                    .await
                    .unwrap_or_default(),
                suggestion: Some(format!(
                    "`doctor --fix` never deletes it. Once you accept the loss, delete {} by \
                     hand; this warning then stops",
                    path.display()
                )),
                details: vec![format!("{} kept", format_bytes(*bytes))],
                status: Some(CheckStatus::Warn),
            })
        }
    }
}

/// Reports what an interrupted `doctor --fix` delete of a `lancedb/` folder
/// left: it renames the folder to `lancedb.deleting-<pid>` before it
/// classifies it again and deletes it, so a crash (or a failed delete)
/// leaves the folder at a name nothing else reads. Blocking reads off the
/// runtime; a failed read reports nothing.
async fn check_interrupted_lance_delete(store: &MemoryStore) -> Option<EnvironmentCheck> {
    let data_dir = crate::storage::paths::store_data_dir(&store.project_id).ok()?;
    let left = tokio::task::spawn_blocking(move || {
        let mut left: Vec<std::path::PathBuf> = std::fs::read_dir(&data_dir)
            .ok()?
            .flatten()
            .filter(|e| {
                e.file_name()
                    .to_str()
                    .is_some_and(|n| n.starts_with("lancedb.deleting-"))
            })
            .map(|e| e.path())
            .collect();
        left.sort();
        Some(left)
    })
    .await
    .ok()??;
    if left.is_empty() {
        return None;
    }
    Some(EnvironmentCheck {
        name: LEGACY_LANCE_CHECK.to_string(),
        passed: true,
        message: format!(
            "{} folder(s) left by an interrupted delete of the old LanceDB folder",
            left.len()
        ),
        suggestion: Some(
            "When `lancedb/` is gone and engramdb 0.11 should still copy it, rename one back \
             to `lancedb`; otherwise delete it"
                .to_string(),
        ),
        details: left.iter().map(|p| p.display().to_string()).collect(),
        status: Some(CheckStatus::Warn),
    })
}

/// Reports index files with a quarter or more of their bytes free. Shown
/// only then: free pages are reused by later writes, so this is a note on
/// disk use, never a fault. A failed read shows nothing (the store checks
/// above already report an index that does not read).
async fn check_index_space(store: &MemoryStore) -> Option<EnvironmentCheck> {
    let spaces = store.index_space().await.ok()?;
    let due: Vec<_> = spaces.iter().filter(|s| s.compaction_due).collect();
    if due.is_empty() {
        return None;
    }
    let free: u64 = due.iter().map(|s| s.free_bytes).sum();
    let file: u64 = due.iter().map(|s| s.file_bytes).sum();
    Some(EnvironmentCheck {
        name: "Index files".to_string(),
        passed: true,
        message: format!(
            "{} free of {}; the file shrinks at the first writable open after a maintenance \
             pass that finds no other engramdb process using the store",
            format_bytes(free),
            format_bytes(file)
        ),
        suggestion: None,
        details: due
            .iter()
            .map(|s| {
                format!(
                    "{}: {} free of {}",
                    s.name,
                    format_bytes(s.free_bytes),
                    format_bytes(s.file_bytes)
                )
            })
            .collect(),
        status: Some(CheckStatus::Info),
    })
}

/// Check for orphaned chunks (chunk memory_ids not in the memories table).
async fn check_chunk_orphans(store: &MemoryStore) -> EnvironmentCheck {
    let memory_ids = match store.list_ids().await {
        Ok(ids) => ids,
        Err(e) => {
            return EnvironmentCheck {
                name: "Chunk index integrity".to_string(),
                passed: false,
                message: format!("failed to list memory ids: {}", e),
                suggestion: Some("Run `engramdb reindex` to repair".to_string()),
                details: vec![],
                status: None,
            };
        }
    };

    let chunk_ids = match store.list_chunk_memory_ids().await {
        Ok(ids) => ids,
        Err(e) => {
            return EnvironmentCheck {
                name: "Chunk index integrity".to_string(),
                passed: false,
                message: format!("failed to list chunk memory_ids: {}", e),
                suggestion: Some("Run `engramdb reindex` to repair".to_string()),
                details: vec![],
                status: None,
            };
        }
    };

    let memory_set: std::collections::HashSet<&str> =
        memory_ids.iter().map(|s| s.as_str()).collect();
    let orphans: Vec<&str> = chunk_ids
        .iter()
        .filter(|id| !memory_set.contains(id.as_str()))
        .map(|s| s.as_str())
        .collect();

    if orphans.is_empty() {
        EnvironmentCheck {
            name: "Chunk index integrity".to_string(),
            passed: true,
            message: format!("{} chunk memory_ids, no orphans", chunk_ids.len()),
            suggestion: None,
            details: vec![],
            status: None,
        }
    } else {
        EnvironmentCheck {
            name: "Chunk index integrity".to_string(),
            passed: false,
            message: format!(
                "{} orphaned chunk memory_id(s) not in memories table",
                orphans.len()
            ),
            suggestion: Some("Run `engramdb reindex` to clean up orphaned chunks".to_string()),
            details: vec![],
            status: None,
        }
    }
}

/// Deep validation of `.mcp.json` — parses JSON and checks structure.
fn check_mcp_config_deep(dir: &Path) -> EnvironmentCheck {
    check_mcp_config_deep_with(dir, claude_plugin(dir) == PluginState::Serves)
}

/// [`check_mcp_config_deep`] with plugin presence injected, so tests are not
/// at the mercy of whether the developer running them happens to have the
/// Claude Code plugin installed.
fn check_mcp_config_deep_with(dir: &Path, plugin_installed: bool) -> EnvironmentCheck {
    let mcp_path = dir.join(".mcp.json");
    let content = match crate::storage::bounded_read::read_text(
        &mcp_path,
        crate::storage::bounded_read::MAX_CONFIG_BYTES,
    ) {
        Ok(c) => c,
        Err(_) => {
            // Advisory: a missing project `.mcp.json` just means the user
            // hasn't run `engramdb setup` for project-scoped MCP. The MCP
            // integration works fine via absolute paths / user-scoped config,
            // so this must not flip the exit code.
            //
            // When the Claude Code plugin is installed it registers the MCP
            // server globally, so there is nothing left to remediate — the old
            // suggestion literally read "or install the Claude Code plugin"
            // while the plugin was already installed. Report it as satisfied
            // instead of warning about a file that is not needed.
            if plugin_installed {
                return EnvironmentCheck {
                    name: "MCP server configuration".to_string(),
                    passed: true,
                    message: "provided by the Claude Code plugin (no .mcp.json needed)".to_string(),
                    suggestion: None,
                    details: vec![],
                    status: Some(CheckStatus::Info),
                };
            }
            return EnvironmentCheck {
                name: "MCP server configuration".to_string(),
                passed: true,
                message: ".mcp.json not found".to_string(),
                suggestion: Some(
                    "Add engramdb to .mcp.json, or install the Claude Code plugin".to_string(),
                ),
                details: vec![],
                status: Some(CheckStatus::Warn),
            };
        }
    };

    let json: serde_json::Value = match serde_json::from_str(&content) {
        Ok(v) => v,
        Err(e) => {
            // Advisory: a malformed project `.mcp.json` is a setup issue, not
            // store corruption — the MCP integration works via absolute paths /
            // user-scoped config, so this must not flip the exit code.
            return EnvironmentCheck {
                name: "MCP server configuration".to_string(),
                passed: true,
                message: format!("invalid JSON: {}", e),
                suggestion: Some("Fix the JSON syntax in .mcp.json".to_string()),
                details: vec![],
                status: Some(CheckStatus::Warn),
            };
        }
    };

    let servers = match json.get("mcpServers") {
        Some(s) => s,
        None => {
            return EnvironmentCheck {
                name: "MCP server configuration".to_string(),
                passed: true,
                message: "missing 'mcpServers' key".to_string(),
                suggestion: Some(
                    "Add an 'mcpServers' object containing an 'engramdb' entry".to_string(),
                ),
                details: vec![],
                status: Some(CheckStatus::Warn),
            };
        }
    };

    let engramdb = match servers.get("engramdb") {
        Some(e) => e,
        None => {
            return EnvironmentCheck {
                name: "MCP server configuration".to_string(),
                passed: true,
                message: "missing 'mcpServers.engramdb' key".to_string(),
                suggestion: Some("Add an 'engramdb' entry under 'mcpServers'".to_string()),
                details: vec![],
                status: Some(CheckStatus::Warn),
            };
        }
    };

    // Check command field
    if let Some(cmd) = engramdb.get("command").and_then(|v| v.as_str()) {
        // Resolve the binary path — check if it exists
        let cmd_path = PathBuf::from(cmd);
        let resolved = if cmd_path.is_absolute() {
            cmd_path
        } else {
            dir.join(&cmd_path)
        };
        if !resolved.exists() {
            // It might be on PATH, check with which
            let on_path = std::process::Command::new("which")
                .arg(cmd)
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false);
            if !on_path {
                return EnvironmentCheck {
                    name: "MCP server configuration".to_string(),
                    passed: true,
                    message: format!("command '{}' not found on disk or PATH", cmd),
                    suggestion: Some("Check the 'command' path in .mcp.json".to_string()),
                    details: vec![],
                    status: Some(CheckStatus::Warn),
                };
            }
        }
    } else {
        return EnvironmentCheck {
            name: "MCP server configuration".to_string(),
            passed: true,
            message: "missing or invalid 'command' field".to_string(),
            suggestion: Some(
                "Add a 'command' string to mcpServers.engramdb in .mcp.json".to_string(),
            ),
            details: vec![],
            status: Some(CheckStatus::Warn),
        };
    }

    // Check args field
    if let Some(args) = engramdb.get("args") {
        if !args.is_array() {
            return EnvironmentCheck {
                name: "MCP server configuration".to_string(),
                passed: true,
                message: "'args' field is not an array".to_string(),
                suggestion: Some("Set 'args' to an array of strings in .mcp.json".to_string()),
                details: vec![],
                status: Some(CheckStatus::Warn),
            };
        }
    }
    // args is optional, so missing is fine

    EnvironmentCheck {
        name: "MCP server configuration".to_string(),
        passed: true,
        message: "configured and valid".to_string(),
        suggestion: None,
        details: vec![],
        status: None,
    }
}

/// Report global disk usage with per-model cache breakdown.
async fn check_global_disk_usage(data_dir: &Path, cache_dir: &Path) -> EnvironmentCheck {
    let projects_dir = data_dir.join("projects");
    let project_subdirs = subdir_sizes(&projects_dir);
    let project_count = project_subdirs.len();
    let projects_size: u64 = project_subdirs.iter().map(|(_, s)| s).sum();

    // Per-model breakdown in cache
    let model_subdirs = subdir_sizes(cache_dir);
    let cache_size: u64 = model_subdirs.iter().map(|(_, s)| s).sum();
    let total = projects_size + cache_size;

    let mut details = Vec::new();
    details.push(format!(
        "projects: {} ({} registered)",
        format_bytes(projects_size),
        project_count
    ));
    if model_subdirs.is_empty() {
        details.push("models: no cached models".to_string());
    } else {
        details.push(format!("models: {} total", format_bytes(cache_size)));
        for (name, size) in &model_subdirs {
            let display_name = name.strip_prefix("models--").unwrap_or(name);
            details.push(format!("  {}: {}", display_name, format_bytes(*size)));
        }
    }

    EnvironmentCheck {
        name: "Global disk usage".to_string(),
        passed: true,
        message: format_bytes(total),
        suggestion: None,
        details,
        status: None,
    }
}

/// Report project-specific disk usage with memory count.
async fn check_project_disk_usage(dir: &Path, project_id: &str) -> EnvironmentCheck {
    let shared_dir = dir.join(".engramdb").join("memories");
    let Ok(lancedb_dir) = crate::storage::paths::lancedb_dir(project_id) else {
        return EnvironmentCheck {
            name: "Project disk usage".to_string(),
            passed: false,
            message: "could not determine project data directories".to_string(),
            suggestion: Some("Check platform directory configuration".to_string()),
            details: vec![],
            status: None,
        };
    };
    let Ok(personal_dir) = crate::storage::paths::personal_memories_dir(project_id) else {
        return EnvironmentCheck {
            name: "Project disk usage".to_string(),
            passed: false,
            message: "could not determine project data directories".to_string(),
            suggestion: Some("Check platform directory configuration".to_string()),
            details: vec![],
            status: None,
        };
    };

    let shared = dir_stats(&shared_dir, Some("md"));
    // The index (`db/` beside `lancedb/`) and a LanceDB folder an older
    // release left.
    let index_dir = crate::storage::paths::index_dir_for(&lancedb_dir);
    let mut lance_size = dir_size(&index_dir);
    if index_dir != lancedb_dir {
        lance_size += dir_size(&lancedb_dir);
    }
    let personal = dir_stats(&personal_dir, Some("md"));
    let total = shared.total_size + lance_size + personal.total_size;

    EnvironmentCheck {
        name: "Project disk usage".to_string(),
        passed: true,
        message: format_bytes(total),
        suggestion: None,
        details: vec![
            format!(
                "shared: {} ({} memories)",
                format_bytes(shared.total_size),
                shared.file_count
            ),
            format!(
                "personal: {} ({} memories)",
                format_bytes(personal.total_size),
                personal.file_count
            ),
            format!("index: {}", format_bytes(lance_size)),
        ],
        status: None,
    }
}

/// Check if the embedding model is cached on disk.
async fn check_embedding_model_cached(dir: &Path, cache_dir: &Path) -> EnvironmentCheck {
    // Try to read the configured model name from the project config
    let model_name = if let Ok(config) =
        crate::storage::config::load_config(&dir.join(".engramdb").join("config.toml")).await
    {
        config.embeddings.provider
    } else {
        "all-MiniLM-L6-v2".to_string()
    };

    // Check if the cache dir exists and has at least one subdirectory (model files)
    let has_models = if cache_dir.exists() {
        match async_fs::read_dir(&cache_dir).await {
            Ok(mut entries) => entries.next_entry().await.ok().flatten().is_some(),
            Err(_) => false,
        }
    } else {
        false
    };

    // A cached built-in file whose SHA-256 does not match is refused by its
    // loader (that model then falls back as if missing), and deleting it is
    // the fix, so it is a failure. Hashing is memoized under the cache.
    let mismatches = {
        let cache_dir = cache_dir.to_path_buf();
        tokio::task::spawn_blocking(move || engram_models::integrity::check_cache(&cache_dir))
            .await
            .unwrap_or_default()
    };
    if !mismatches.is_empty() {
        return EnvironmentCheck {
            name: "Embedding model cache".to_string(),
            passed: false,
            message: format!(
                "{} cached model file(s) fail the SHA-256 check and will not load",
                mismatches.len()
            ),
            suggestion: Some(format!(
                "Delete the listed files under {} so they download again",
                cache_dir.display()
            )),
            details: mismatches
                .into_iter()
                .map(|(file, reason)| format!("{file}: {reason}"))
                .collect(),
            status: Some(CheckStatus::Fail),
        };
    }

    // Advisory: an uncached model is downloaded on first use, so a cold cache
    // doesn't mean the store is broken — render it as a warning, not a failure
    // that flips the exit code.
    EnvironmentCheck {
        name: "Embedding model cache".to_string(),
        passed: true,
        message: if has_models {
            format!("{} cached", model_name)
        } else {
            "not cached".to_string()
        },
        suggestion: if has_models {
            None
        } else {
            Some("Run `engramdb init` to download the embedding model".to_string())
        },
        details: vec![],
        status: if has_models {
            None
        } else {
            Some(CheckStatus::Warn)
        },
    }
}

/// Check if `.engramdb` is in the user's global git excludes file.
///
/// This is a notification (not a warning) — users can opt in by running
/// `git config --global core.excludesFile` and adding `.engramdb` to that file.
fn check_global_gitignore() -> EnvironmentCheck {
    // 1. Determine the global excludes file path
    let excludes_path = std::process::Command::new("git")
        .args(["config", "--global", "core.excludesFile"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| {
            let p = String::from_utf8_lossy(&o.stdout).trim().to_string();
            if p.is_empty() {
                None
            } else {
                // Expand ~ to home directory
                if p.starts_with("~/") {
                    dirs::home_dir().map(|h| h.join(&p[2..]))
                } else {
                    Some(PathBuf::from(p))
                }
            }
        })
        .or_else(|| {
            git_default_excludes_path(
                std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from),
                dirs::home_dir(),
            )
        });
    check_global_gitignore_at(excludes_path.as_deref())
}

/// Where git reads global excludes when `core.excludesFile` is unset:
/// `$XDG_CONFIG_HOME/git/ignore` when that variable is set and not empty,
/// else `~/.config/git/ignore`. Git uses this rule on every platform.
///
/// `dirs::config_dir()` is not this path off Linux (`~/Library/Application
/// Support` on macOS, `%APPDATA%` on Windows), so `doctor` told macOS and
/// Windows users to edit a file git never reads.
fn git_default_excludes_path(
    xdg_config_home: Option<PathBuf>,
    home: Option<PathBuf>,
) -> Option<PathBuf> {
    xdg_config_home
        .filter(|p| !p.as_os_str().is_empty())
        .or_else(|| home.map(|h| h.join(".config")))
        .map(|c| c.join("git").join("ignore"))
}

/// [`check_global_gitignore`] against a resolved excludes file (`None`: none
/// configured), so tests can drive it without the machine's git config.
fn check_global_gitignore_at(excludes_path: Option<&Path>) -> EnvironmentCheck {
    let Some(excludes_path) = excludes_path else {
        return EnvironmentCheck {
            name: "Global gitignore".to_string(),
            passed: true,
            message: "no global excludes file configured".to_string(),
            suggestion: Some(
                "Run `git config --global core.excludesFile ~/.config/git/ignore` \
                 and add .engramdb to ignore it globally"
                    .to_string(),
            ),
            details: vec![],
            status: Some(CheckStatus::Info),
        };
    };

    let content = std::fs::read_to_string(excludes_path).unwrap_or_default();
    let has_engramdb = content
        .lines()
        .any(|line| line.trim() == ".engramdb" || line.trim() == ".engramdb/");

    if has_engramdb {
        EnvironmentCheck {
            name: "Global gitignore".to_string(),
            passed: true,
            message: ".engramdb ignored globally".to_string(),
            suggestion: None,
            details: vec![],
            status: None,
        }
    } else {
        EnvironmentCheck {
            name: "Global gitignore".to_string(),
            passed: true,
            message: ".engramdb not in global excludes".to_string(),
            suggestion: Some(format!(
                "Add .engramdb to {} to ignore it in all repositories",
                excludes_path.display()
            )),
            details: vec![],
            status: Some(CheckStatus::Info),
        }
    }
}

/// Check `.gitignore` status for `.engramdb` in the current project.
///
/// Reports whether `.engramdb` is ignored, explicitly allowed via `!.engramdb/`,
/// or not mentioned. Always passes — this is informational, showing the current
/// state with an indicative style.
fn check_project_gitignore(dir: &Path) -> EnvironmentCheck {
    let gitignore_path = dir.join(".gitignore");
    if !gitignore_path.exists() {
        return EnvironmentCheck {
            name: "Project .gitignore".to_string(),
            passed: true,
            message: "no .gitignore file".to_string(),
            suggestion: None,
            details: vec![],
            status: Some(CheckStatus::Info),
        };
    }

    let content = match crate::storage::bounded_read::read_text(
        &gitignore_path,
        crate::storage::bounded_read::MAX_CONFIG_BYTES,
    ) {
        Ok(c) => c,
        Err(_) => {
            return EnvironmentCheck {
                name: "Project .gitignore".to_string(),
                passed: true,
                message: "could not read .gitignore".to_string(),
                suggestion: None,
                details: vec![],
                status: Some(CheckStatus::Info),
            };
        }
    };

    let is_ignored = content.lines().any(|line| {
        let trimmed = line.trim();
        trimmed == ".engramdb" || trimmed == ".engramdb/" || trimmed == "/.engramdb"
    });
    let is_negated = content.lines().any(|line| {
        let trimmed = line.trim();
        trimmed == "!.engramdb" || trimmed == "!.engramdb/" || trimmed == "!/.engramdb"
    });

    if is_negated {
        EnvironmentCheck {
            name: "Project .gitignore".to_string(),
            passed: true,
            message: ".engramdb explicitly included (!.engramdb/)".to_string(),
            suggestion: None,
            details: vec![],
            status: Some(CheckStatus::Info),
        }
    } else if is_ignored {
        EnvironmentCheck {
            name: "Project .gitignore".to_string(),
            passed: true,
            message: ".engramdb ignored by project".to_string(),
            suggestion: Some(
                "Add !.engramdb/ to .gitignore to opt in to sharing memories via git".to_string(),
            ),
            details: vec![],
            status: Some(CheckStatus::Info),
        }
    } else {
        // Not mentioned at all — might be caught by global ignore or not ignored
        EnvironmentCheck {
            name: "Project .gitignore".to_string(),
            passed: true,
            message: ".engramdb not mentioned in .gitignore".to_string(),
            suggestion: None,
            details: vec![],
            status: Some(CheckStatus::Info),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{InMemoryRegistry, MemoryStore};
    use crate::types::{Memory, MemoryType, Provenance};
    use tempfile::TempDir;

    /// A `lancedb/` folder 0.11 never copied is a Warn naming what is lost
    /// and offers no fix; one it copied completely is an Info whose fix
    /// deletes it, and one that moved after the copy is lost data again.
    #[tokio::test]
    async fn the_old_lancedb_folder_is_reported_by_what_0_11_copied() {
        let tmp = TempDir::new().unwrap();
        let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        assert!(check_legacy_lance(&store).await.is_none(), "no folder");

        let lance = crate::storage::paths::lancedb_dir(&store.project_id).unwrap();
        let versions = lance.join("chunks.lance").join("_versions");
        std::fs::create_dir_all(&versions).unwrap();
        std::fs::write(versions.join("1.manifest"), b"x").unwrap();

        // No memory lacks vectors yet: they are not named lost.
        let check = check_legacy_lance(&store).await.unwrap();
        assert_eq!(check.name, LEGACY_LANCE_CHECK);
        assert_eq!(check.status, Some(CheckStatus::Warn));
        assert!(
            !check.message.contains("memory vectors"),
            "{}",
            check.message
        );
        let suggestion = check.suggestion.as_deref().unwrap_or_default();
        assert!(suggestion.contains("never deletes"), "{check:?}");

        // A memory with no vectors: the message names the command.
        store
            .create(&Memory::new(
                MemoryType::Decision,
                "Unembedded",
                "Content",
                Provenance::human(),
            ))
            .await
            .unwrap();
        let check = check_legacy_lance(&store).await.unwrap();
        assert!(
            check.message.contains("reindex --embeddings-only"),
            "{}",
            check.message
        );

        store
            .set_lance_import_stamp_for_test(
                r#"{"tables":{"chunks":{"fp":"1:1@384","at":"2026-12-20T00:00:00Z","rows":3}}}"#,
            )
            .await
            .unwrap();
        let check = check_legacy_lance(&store).await.unwrap();
        assert_eq!(check.status, Some(CheckStatus::Info), "{check:?}");
        assert!(check.suggestion.is_some());

        // An older process wrote to the table after the copy.
        std::fs::write(versions.join("2.manifest"), b"x").unwrap();
        let check = check_legacy_lance(&store).await.unwrap();
        assert_eq!(check.status, Some(CheckStatus::Warn), "{check:?}");
        std::fs::remove_file(versions.join("2.manifest")).unwrap();

        let freed = store.delete_legacy_lance().await.unwrap();
        assert!(freed > 0);
        assert!(!lance.exists());
        assert!(check_legacy_lance(&store).await.is_none());
    }

    /// A folder an interrupted delete left at `lancedb.deleting-<pid>` is
    /// reported; nothing else reads it.
    #[tokio::test]
    async fn an_interrupted_lancedb_delete_is_reported() {
        let tmp = TempDir::new().unwrap();
        let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        assert!(check_interrupted_lance_delete(&store).await.is_none());
        let data_dir = crate::storage::paths::store_data_dir(&store.project_id).unwrap();
        let left = data_dir.join("lancedb.deleting-4242");
        std::fs::create_dir_all(left.join("chunks.lance")).unwrap();
        let check = check_interrupted_lance_delete(&store).await.unwrap();
        assert_eq!(check.status, Some(CheckStatus::Warn));
        assert_eq!(check.details, vec![left.display().to_string()]);
    }

    /// An edge row missing from the derived table (what a failed edge write
    /// leaves) is a Warn naming the drift, and `reindex` clears it.
    #[tokio::test]
    async fn doctor_reports_table_drift_and_reindex_clears_it() {
        let tmp = TempDir::new().unwrap();
        let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        let a = store
            .create(&Memory::new(
                MemoryType::Decision,
                "a",
                "c",
                Provenance::human(),
            ))
            .await
            .unwrap();
        let b = store
            .create(&Memory::new(
                MemoryType::Decision,
                "b",
                "c",
                Provenance::human(),
            ))
            .await
            .unwrap();
        store
            .update_with(&a, |m| {
                m.links.push(crate::types::Link::new(
                    b.clone(),
                    crate::types::LinkKind::Supports,
                    crate::types::LinkOrigin::Human,
                ));
                Ok(())
            })
            .await
            .unwrap();
        crate::storage::test_support::delete_edge_rows_owned_by(&store, std::slice::from_ref(&a))
            .await;

        let check = check_memory_edges(&store)
            .await
            .expect("a check is reported");
        assert_eq!(check.status, Some(CheckStatus::Warn), "{check:?}");
        assert!(
            check.message.contains("table row(s) out of step"),
            "{check:?}"
        );

        store.reindex().await.unwrap();
        let check = check_memory_edges(&store).await.expect("one edge remains");
        assert_ne!(check.status, Some(CheckStatus::Warn), "{check:?}");
        assert_eq!(check.message, "consistent");
    }

    #[tokio::test]
    async fn the_memory_edges_check_names_a_superseded_memory_that_is_open() {
        let temp_dir = TempDir::new().unwrap();
        let store = MemoryStore::init(temp_dir.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        let old = Memory::new(MemoryType::Decision, "old", "c", Provenance::human());
        let mut new = Memory::new(MemoryType::Decision, "new", "c", Provenance::human());
        new.supersedes = vec![old.id.clone()];
        store.create(&old).await.unwrap();
        store.create(&new).await.unwrap();
        let check = check_memory_edges(&store).await.expect("an open target");
        assert_eq!(check.status, Some(CheckStatus::Warn), "{check:?}");
        assert_eq!(check.message, "1 superseded but still open");
        let line = format!("still open: {}, which {} supersedes", old.id, new.id);
        assert!(check.details.contains(&line), "{check:?}");
        let repair = check.suggestion.unwrap();
        assert!(repair.contains("engramdb link <superseding>"), "{repair}");
    }

    /// Synthetic daemon check injected into `doctor_environment` in tests, so the
    /// `ops` test suite does not depend "upward" on `daemon` (the real probe is
    /// `daemon::doctor::check_daemon`, exercised from the CLI layer's tests).
    fn test_daemon_check() -> EnvironmentCheck {
        EnvironmentCheck {
            name: "Embedding daemon".to_string(),
            passed: true,
            message: "disabled in config (models load in-process per MCP)".to_string(),
            suggestion: None,
            details: vec![],
            status: Some(CheckStatus::Info),
        }
    }

    /// Hook subcommand list injected into `doctor_environment` in tests, for
    /// the same reason as [`test_daemon_check`]: the real list is derived from
    /// `engram-cli`'s clap enum, which `ops` must not depend on.
    fn test_supported_hooks() -> Vec<String> {
        [
            "pre-tool-use",
            "session-start",
            "user-prompt-submit",
            "post-tool-use",
            "session-end",
            "pre-compact",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect()
    }

    #[tokio::test]
    async fn test_doctor_healthy_store() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let mem = Memory::new(MemoryType::Decision, "Test", "Content", Provenance::human());
        store.create(&mem).await.unwrap();

        let result = doctor(&store).await.unwrap();
        assert!(result.healthy);
        assert_eq!(result.indexed, 1);
        assert_eq!(result.on_disk, 1);
        assert!(result.stale_entries.is_empty());
        assert!(result.orphaned_files.is_empty());
    }

    #[tokio::test]
    async fn test_doctor_empty_store() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let _store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let store = MemoryStore::open(temp_dir.path()).await.unwrap();
        let result = doctor(&store).await.unwrap();
        assert!(result.healthy);
        assert_eq!(result.indexed, 0);
        assert_eq!(result.on_disk, 0);
    }

    #[tokio::test]
    async fn test_doctor_detects_orphaned_file() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        // Write an orphaned .md file directly to disk
        let orphan_path = temp_dir
            .path()
            .join(".engramdb")
            .join("memories")
            .join("orphan-id-001.md");
        async_fs::write(&orphan_path, "---\nid: orphan-id-001\n---\n")
            .await
            .unwrap();

        let result = doctor(&store).await.unwrap();
        assert!(!result.healthy);
        assert_eq!(result.on_disk, 1);
        assert_eq!(result.orphaned_files, vec!["orphan-id-001"]);
        assert!(result.stale_entries.is_empty());
    }

    /// The hidden-block risk end to end: a merge conflict in the metadata
    /// block must neither reset the hidden fields nor let any write rewrite
    /// the file, and doctor must say why the memory vanished.
    #[tokio::test]
    async fn the_handoff_links_check_reports_and_suggests_a_fix() {
        let temp_dir = TempDir::new().unwrap();
        let store = MemoryStore::init(temp_dir.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        assert!(check_handoff_markers(&store).await.is_none(), "no handoffs");
        let handoff = |pred: Option<&str>| {
            let mut m = Memory::new(
                crate::types::MemoryType::Handoff,
                "h",
                "body",
                crate::types::Provenance::human(),
            );
            m.handoff = Some(crate::types::HandoffMeta::new(
                "h",
                crate::types::HandoffMeta::ORIGIN_AGENT,
            ));
            m.predecessors = pred.into_iter().map(str::to_string).collect();
            m
        };
        let a = handoff(None);
        store.create(&a).await.unwrap();
        let clean = check_handoff_markers(&store).await.unwrap();
        assert_eq!(clean.status, None, "{clean:?}");
        // A successor whose marker was never written.
        store.create(&handoff(Some(&a.id))).await.unwrap();
        let warn = check_handoff_markers(&store).await.unwrap();
        assert_eq!(warn.status, Some(CheckStatus::Warn), "{warn:?}");
        assert!(warn.message.contains("1 missing"), "{warn:?}");
        assert!(warn.suggestion.is_some());
    }

    #[tokio::test]
    async fn test_doctor_names_a_conflicted_hidden_block_and_nothing_is_reset() {
        let temp_dir = TempDir::new().unwrap();
        let store = MemoryStore::init(temp_dir.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        let mut mem = Memory::new(MemoryType::Decision, "Test", "Content", Provenance::human());
        mem.supersedes = vec!["old-1".into()];
        let id = store.create(&mem).await.unwrap();
        let path = temp_dir
            .path()
            .join(".engramdb/memories")
            .join(format!("{id}.md"));
        let clean = async_fs::read_to_string(&path).await.unwrap();
        let conflicted = clean.replace(
            "supersedes:\n- old-1\n",
            "<<<<<<< HEAD\nsupersedes:\n- old-1\n=======\nsupersedes: []\n>>>>>>> topic\n",
        );
        assert_ne!(clean, conflicted);
        async_fs::write(&path, &conflicted).await.unwrap();

        assert!(store.get(&id).await.is_err(), "a read surfaces the error");
        let mut upd = crate::types::MemoryUpdate::new();
        upd.summary = Some("rewritten".into());
        assert!(
            store.update(&id, upd).await.is_err(),
            "no write can rewrite it"
        );
        assert_eq!(async_fs::read_to_string(&path).await.unwrap(), conflicted);

        let result = doctor(&store).await.unwrap();
        assert!(!result.healthy);
        assert_eq!(result.unparseable.len(), 1, "{result:?}");
        assert_eq!(result.unparseable[0].id, id);
        assert!(result.unparseable[0].error.contains("merge conflict"));

        // A reindex keeps its row (now drifted from the bytes) rather than
        // dropping it — still named, still intact, still unhealthy.
        store.reindex().await.unwrap();
        let result = doctor(&store).await.unwrap();
        assert!(result.orphaned_files.is_empty(), "{result:?}");
        assert_eq!(result.drifted_entries.as_deref(), Some(&[id.clone()][..]));
        assert_eq!(result.unparseable[0].id, id);
        assert!(!result.healthy);
        assert_eq!(async_fs::read_to_string(&path).await.unwrap(), conflicted);

        // A link in the file's place is named with the reason, too, and is
        // no stale entry.
        #[cfg(unix)]
        {
            let real = temp_dir.path().join("real.md");
            async_fs::write(&real, &clean).await.unwrap();
            async_fs::remove_file(&path).await.unwrap();
            std::os::unix::fs::symlink(&real, &path).unwrap();
            let result = doctor(&store).await.unwrap();
            assert!(!result.healthy && result.stale_entries.is_empty());
            assert_eq!(result.unparseable.len(), 1, "{result:?}");
            assert!(result.unparseable[0].error.contains("a link"));
        }
    }

    #[tokio::test]
    async fn test_memory_edges_check_warns_on_dangling_and_is_absent_without_edges() {
        let temp_dir = TempDir::new().unwrap();
        let store = MemoryStore::init(temp_dir.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        let a = store
            .create(&Memory::new(
                MemoryType::Decision,
                "a",
                "c",
                Provenance::human(),
            ))
            .await
            .unwrap();
        let b = store
            .create(&Memory::new(
                MemoryType::Decision,
                "b",
                "c",
                Provenance::human(),
            ))
            .await
            .unwrap();
        assert!(check_memory_edges(&store).await.is_none());

        crate::ops::links::link(
            &store,
            crate::ops::links::LinkParams {
                src: a.clone(),
                kind: crate::types::LinkKind::Supports,
                dst: b.clone(),
                dst_store: None,
                confidence: None,
                origin: crate::types::LinkOrigin::Human,
                status: None,
                note: None,
            },
            crate::ops::Surface::Cli,
        )
        .await
        .unwrap();
        let ok = check_memory_edges(&store).await.unwrap();
        assert_eq!(ok.status, None);
        assert_eq!(ok.message, "consistent");

        store.delete(&b).await.unwrap();
        let warn = check_memory_edges(&store).await.unwrap();
        assert_eq!(warn.status, Some(CheckStatus::Warn));
        assert!(warn.passed, "a dangling edge is legal: Warn, never Fail");
        assert!(warn.message.contains("1 dangling"), "{}", warn.message);
    }

    #[tokio::test]
    async fn test_doctor_detects_stale_entry() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        // Create a memory normally, then delete the file behind the store's back
        let mem = Memory::new(MemoryType::Decision, "Test", "Content", Provenance::human());
        let id = store.create(&mem).await.unwrap();

        let file_path = temp_dir
            .path()
            .join(".engramdb")
            .join("memories")
            .join(format!("{}.md", id));
        async_fs::remove_file(&file_path).await.unwrap();

        let result = doctor(&store).await.unwrap();
        assert!(!result.healthy);
        assert_eq!(result.indexed, 1);
        assert_eq!(result.on_disk, 0);
        assert_eq!(result.stale_entries.len(), 1);
        assert_eq!(result.stale_entries[0], id);
    }

    // --- Content drift (schema 0.8.0) ---

    /// Rewrite a memory's `.md` behind the store's back, as a hand edit or a
    /// `git checkout` to another revision would.
    async fn edit_file_behind_store(store: &MemoryStore, id: &str, replace: (&str, &str)) {
        let dir = crate::storage::paths::memories_dir(&store.project_dir);
        let mut found = None;
        let mut rd = async_fs::read_dir(&dir).await.unwrap();
        while let Ok(Some(e)) = rd.next_entry().await {
            let p = e.path();
            if p.extension().is_some_and(|x| x == "md")
                && p.file_stem()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| s.contains(id))
            {
                found = Some(p);
                break;
            }
        }
        let path = found.expect("memory file");
        let text = async_fs::read_to_string(&path).await.unwrap();
        let edited = text.replace(replace.0, replace.1);
        assert_ne!(text, edited, "the fixture edit must actually change bytes");
        async_fs::write(&path, edited).await.unwrap();
    }

    /// THE headline case: a file edited in place is reported, even though the
    /// counts and the id set are both completely unchanged.
    #[tokio::test]
    async fn doctor_reports_a_file_edited_behind_the_store() {
        let temp_dir = TempDir::new().unwrap();
        let store = MemoryStore::init(temp_dir.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        let mem = Memory::new(
            MemoryType::Decision,
            "Summary",
            "Original content",
            Provenance::human(),
        );
        let id = store.create(&mem).await.unwrap();

        // Healthy before the edit, and the drift check DID run.
        let before = doctor(&store).await.unwrap();
        assert!(before.healthy);
        assert_eq!(before.drifted_entries.as_deref(), Some(&[][..]));

        edit_file_behind_store(&store, &id, ("Original content", "Rewritten content")).await;

        let after = doctor(&store).await.unwrap();
        assert!(!after.healthy, "an in-place edit must not read as healthy");
        assert_eq!(after.drifted_entries.as_deref(), Some(&[id.clone()][..]));
        // The pre-0.8.0 checks remain blind to it — which is the whole point.
        assert!(after.stale_entries.is_empty());
        assert!(after.orphaned_files.is_empty());
        assert_eq!(after.indexed, after.on_disk);
    }

    /// Reindexing after an edit restamps the digest, so the store returns to
    /// healthy. Without this the finding would be unclearable.
    #[tokio::test]
    async fn reindex_clears_a_drift_finding() {
        let temp_dir = TempDir::new().unwrap();
        let store = MemoryStore::init(temp_dir.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        let mem = Memory::new(MemoryType::Decision, "S", "Original", Provenance::human());
        let id = store.create(&mem).await.unwrap();
        edit_file_behind_store(&store, &id, ("Original", "Edited")).await;
        assert!(!doctor(&store).await.unwrap().healthy);

        store.reindex().await.unwrap();

        let after = doctor(&store).await.unwrap();
        assert!(after.healthy, "reindex must clear the finding");
        assert_eq!(after.drifted_entries.as_deref(), Some(&[][..]));
    }

    /// A store whose rows all predate 0.8.0 has nothing to compare. That must
    /// report as *not checked* (`None`) rather than as a clean bill of health,
    /// and must not flip `healthy` in either direction.
    #[tokio::test]
    async fn doctor_reports_not_checked_when_no_row_has_a_digest() {
        let temp_dir = TempDir::new().unwrap();
        let store = MemoryStore::init(temp_dir.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        let mem = Memory::new(MemoryType::Decision, "S", "C", Provenance::human());
        let id = store.create(&mem).await.unwrap();

        // Reproduce a pre-0.8.0 index: rows present, no recorded digests.
        let _ = id;
        crate::storage::test_support::clear_content_digests(&store)
            .await
            .unwrap();

        let result = doctor(&store).await.unwrap();
        assert_eq!(
            result.drifted_entries, None,
            "no digests to compare must read as 'not checked', never as 'none found'"
        );
        assert!(result.healthy, "not-checked must not flip healthy");
    }

    /// Under a shared project ID the two checkouts legitimately hold different
    /// bytes for the same id (different branches), so drift must NOT be
    /// reported as breakage — that would leave both checkouts permanently
    /// unhealthy, each "fixable" only by a reindex that breaks the other.
    #[tokio::test]
    async fn doctor_skips_the_drift_check_under_a_checkout_conflict() {
        let tmp = TempDir::new().unwrap();
        let make = |name: &str| {
            let dir = tmp.path().join(name);
            std::fs::create_dir_all(dir.join(".git")).unwrap();
            std::fs::write(
                dir.join(".git").join("config"),
                "[remote \"origin\"]\n\turl = https://github.com/example/drift-conflict.git\n",
            )
            .unwrap();
            dir
        };
        let a = make("clone-a");
        let b = make("clone-b");
        let registry = crate::storage::FileRegistry::global().unwrap();
        let _store_a = MemoryStore::init(&a, &registry).await.unwrap();
        let store_b = MemoryStore::init(&b, &registry).await.unwrap();

        // B's own file, then edited to hold different bytes than the shared
        // index recorded — standing in for the two checkouts being on
        // different branches.
        let mem = Memory::new(MemoryType::Decision, "S", "Original", Provenance::human());
        let id = store_b.create(&mem).await.unwrap();
        edit_file_behind_store(&store_b, &id, ("Original", "Other branch")).await;

        let result = doctor(&store_b).await.unwrap();
        assert_eq!(
            result.drifted_entries, None,
            "a shared index must not report the other checkout's bytes as drift"
        );
    }

    // --- Group 1: doctor() store health ---

    #[tokio::test]
    async fn test_doctor_multiple_stale_entries() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let mut ids = Vec::new();
        for i in 0..3 {
            let summary = format!("Stale {}", i);
            let content = format!("Content {}", i);
            let mem = Memory::new(
                MemoryType::Decision,
                &summary,
                &content,
                Provenance::human(),
            );
            ids.push(store.create(&mem).await.unwrap());
        }

        // Delete all files behind the store's back
        let memories_dir = temp_dir.path().join(".engramdb").join("memories");
        for id in &ids {
            async_fs::remove_file(memories_dir.join(format!("{}.md", id)))
                .await
                .unwrap();
        }

        let result = doctor(&store).await.unwrap();
        assert!(!result.healthy);
        assert_eq!(result.indexed, 3);
        assert_eq!(result.on_disk, 0);
        assert_eq!(result.stale_entries.len(), 3);
        for id in &ids {
            assert!(result.stale_entries.contains(id));
        }
    }

    #[tokio::test]
    async fn test_doctor_multiple_orphaned_files() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let memories_dir = temp_dir.path().join(".engramdb").join("memories");
        let orphan_names = ["orphan-aaa", "orphan-bbb", "orphan-ccc"];
        for name in &orphan_names {
            async_fs::write(
                memories_dir.join(format!("{}.md", name)),
                format!("---\nid: {}\n---\n", name),
            )
            .await
            .unwrap();
        }

        let result = doctor(&store).await.unwrap();
        assert!(!result.healthy);
        assert_eq!(result.on_disk, 3);
        assert_eq!(result.orphaned_files.len(), 3);
        for name in &orphan_names {
            assert!(
                result.orphaned_files.contains(&name.to_string()),
                "missing orphan: {}",
                name
            );
        }
        assert!(result.stale_entries.is_empty());
    }

    #[tokio::test]
    async fn test_doctor_mixed_stale_and_orphaned() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        // Create a memory then delete its file (stale)
        let mem = Memory::new(MemoryType::Decision, "Test", "Content", Provenance::human());
        let stale_id = store.create(&mem).await.unwrap();
        let memories_dir = temp_dir.path().join(".engramdb").join("memories");
        async_fs::remove_file(memories_dir.join(format!("{}.md", stale_id)))
            .await
            .unwrap();

        // Write an orphaned file (not in index)
        async_fs::write(
            memories_dir.join("orphan-mixed.md"),
            "---\nid: orphan-mixed\n---\n",
        )
        .await
        .unwrap();

        let result = doctor(&store).await.unwrap();
        assert!(!result.healthy);
        assert_eq!(result.stale_entries.len(), 1);
        assert_eq!(result.stale_entries[0], stale_id);
        assert_eq!(result.orphaned_files.len(), 1);
        assert_eq!(result.orphaned_files[0], "orphan-mixed");
    }

    #[tokio::test]
    async fn test_doctor_non_md_files_ignored() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let memories_dir = temp_dir.path().join(".engramdb").join("memories");
        // Write non-.md files — these should NOT be counted
        async_fs::write(memories_dir.join("notes.txt"), "text file")
            .await
            .unwrap();
        async_fs::write(memories_dir.join("data.json"), "{}")
            .await
            .unwrap();
        async_fs::write(memories_dir.join("noextension"), "bare file")
            .await
            .unwrap();

        // Also write one .md orphan to prove only .md is counted
        async_fs::write(
            memories_dir.join("real-orphan.md"),
            "---\nid: real-orphan\n---\n",
        )
        .await
        .unwrap();

        let result = doctor(&store).await.unwrap();
        assert!(!result.healthy);
        assert_eq!(result.on_disk, 1); // only the .md file
        assert_eq!(result.orphaned_files, vec!["real-orphan"]);
    }

    #[tokio::test]
    async fn test_doctor_many_memories_healthy() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let count = 50;
        for i in 0..count {
            let summary = format!("Summary {}", i);
            let content = format!("Content {}", i);
            let mem = Memory::new(MemoryType::Context, &summary, &content, Provenance::human());
            store.create(&mem).await.unwrap();
        }

        let result = doctor(&store).await.unwrap();
        assert!(result.healthy);
        assert_eq!(result.indexed, count);
        assert_eq!(result.on_disk, count);
        assert!(result.stale_entries.is_empty());
        assert!(result.orphaned_files.is_empty());
    }

    #[tokio::test]
    async fn test_doctor_personal_memories_orphan() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        // Write orphaned .md file in the personal memories dir
        if let Ok(personal_dir) = crate::storage::paths::personal_memories_dir(&store.project_id) {
            async_fs::create_dir_all(&personal_dir).await.unwrap();
            async_fs::write(
                personal_dir.join("personal-orphan.md"),
                "---\nid: personal-orphan\n---\n",
            )
            .await
            .unwrap();

            let result = doctor(&store).await.unwrap();
            assert!(!result.healthy);
            assert!(result
                .orphaned_files
                .contains(&"personal-orphan".to_string()));
            // on_disk should include the personal orphan
            assert!(result.on_disk >= 1);
        }
    }

    #[tokio::test]
    async fn test_doctor_empty_memories_dir() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        // Store is initialized but no memories created
        let result = doctor(&store).await.unwrap();
        assert!(result.healthy);
        assert_eq!(result.indexed, 0);
        assert_eq!(result.on_disk, 0);
        assert!(result.stale_entries.is_empty());
        assert!(result.orphaned_files.is_empty());
    }

    // --- Group 3: doctor_environment() ---

    #[tokio::test]
    async fn test_environment_returns_all_check_names() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let result = doctor_environment(
            temp_dir.path(),
            Some(&store),
            test_daemon_check(),
            &test_supported_hooks(),
        )
        .await;
        let names: Vec<&str> = result
            .all_checks()
            .iter()
            .map(|c| c.name.as_str())
            .collect();

        assert!(names.contains(&"Binary on PATH"), "missing Binary on PATH");
        assert!(
            names.contains(&"Claude Code plugin"),
            "missing Claude Code plugin"
        );
        assert!(
            names.contains(&"Store initialized"),
            "missing Store initialized"
        );
        assert!(
            names.contains(&"Embedding backend"),
            "missing Embedding backend"
        );
        assert!(names.contains(&"Store health"), "missing Store health");
    }

    #[tokio::test]
    async fn test_environment_has_expected_sections() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let result = doctor_environment(
            temp_dir.path(),
            Some(&store),
            test_daemon_check(),
            &test_supported_hooks(),
        )
        .await;
        let section_names: Vec<&str> = result.sections.iter().map(|s| s.name.as_str()).collect();

        assert_eq!(
            section_names,
            vec!["Project", "Projects", "Global settings & models", "Stats"]
        );
    }

    /// Create a fake git clone with a fixed remote URL so two directories
    /// compute the same (remote-derived) project ID.
    fn make_clone(root: &std::path::Path, name: &str, remote: &str) -> std::path::PathBuf {
        let dir = root.join(name);
        std::fs::create_dir_all(dir.join(".git")).unwrap();
        std::fs::write(
            dir.join(".git").join("config"),
            format!(
                "[remote \"origin\"]\n\turl = https://github.com/example/{}.git\n",
                remote
            ),
        )
        .unwrap();
        dir
    }

    /// A second clone of the same remote shares the registered checkout's
    /// project ID; doctor must surface this as a "Checkout identity" warning
    /// naming the other checkout's path.
    #[tokio::test]
    async fn test_environment_warns_on_shared_checkout_identity() {
        let tmp = TempDir::new().unwrap();
        let a = make_clone(tmp.path(), "clone-a", "doctor-conflict");
        let b = make_clone(tmp.path(), "clone-b", "doctor-conflict");
        // doctor reads the global file registry (redirected per-process by
        // the test-isolation arm), so register through it.
        let registry = crate::storage::FileRegistry::global().unwrap();
        MemoryStore::init(&a, &registry).await.unwrap();
        let store_b = MemoryStore::init(&b, &registry).await.unwrap();

        let result = doctor_environment(
            &b,
            Some(&store_b),
            test_daemon_check(),
            &test_supported_hooks(),
        )
        .await;
        let check = result
            .all_checks()
            .into_iter()
            .find(|c| c.name == "Checkout identity")
            .expect("shared-ID situation must surface as a doctor check");

        assert!(check.passed, "warning check must not fail the run");
        assert_eq!(check.status, Some(CheckStatus::Warn));
        let a_canon = a.canonicalize().unwrap();
        assert!(
            check.message.contains("shared with another checkout")
                && check.message.contains(&a_canon.display().to_string()),
            "message must name the other checkout, got: {}",
            check.message
        );
    }

    /// The sole (registered) checkout must NOT get a checkout-identity check.
    #[tokio::test]
    async fn test_environment_no_checkout_identity_check_for_sole_clone() {
        let tmp = TempDir::new().unwrap();
        let a = make_clone(tmp.path(), "clone-a", "doctor-no-conflict");
        let registry = crate::storage::FileRegistry::global().unwrap();
        let store = MemoryStore::init(&a, &registry).await.unwrap();

        let result = doctor_environment(
            &a,
            Some(&store),
            test_daemon_check(),
            &test_supported_hooks(),
        )
        .await;
        assert!(
            !result
                .all_checks()
                .iter()
                .any(|c| c.name == "Checkout identity"),
            "no conflict check expected for the registered owner"
        );
    }

    #[tokio::test]
    async fn test_environment_store_not_initialized() {
        let temp_dir = TempDir::new().unwrap();

        let result = doctor_environment(
            temp_dir.path(),
            None,
            test_daemon_check(),
            &test_supported_hooks(),
        )
        .await;
        let store_check = result
            .all_checks()
            .into_iter()
            .find(|c| c.name == "Store initialized")
            .unwrap();
        assert!(!store_check.passed);
        assert_eq!(store_check.message, "not found");
        assert!(store_check.suggestion.as_ref().unwrap().contains("init"));
    }

    // ---- subscribed-group checks (multi-project memories) ----

    #[tokio::test]
    async fn test_check_subscribed_groups_empty_when_no_subscriptions() {
        // A project with no group subscriptions yields no group checks at all,
        // so the doctor omits the whole subsection.
        let temp_dir = TempDir::new().unwrap();
        let checks = check_subscribed_groups(temp_dir.path()).await;
        assert!(checks.is_empty());
    }

    #[tokio::test]
    async fn test_check_subscribed_groups_reports_readable_group() {
        use crate::storage::RegistryBackend;
        use crate::types::{Memory, MemoryType, Provenance};

        let temp_dir = TempDir::new().unwrap();
        // doctor reads the global file registry (redirected per-process by the
        // test-isolation arm), so register + subscribe through it.
        let registry = crate::storage::FileRegistry::global().unwrap();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();
        let pid = store.project_id.clone();

        let gid = registry.create_group("doctor-grp").await.unwrap();
        registry.subscribe(&pid, &gid).await.unwrap();
        let group = MemoryStore::open_group(&gid).await.unwrap();
        group
            .create(&Memory::new(
                MemoryType::Convention,
                "group convention",
                "shared content",
                Provenance::human(),
            ))
            .await
            .unwrap();
        drop(group);

        let checks = check_subscribed_groups(temp_dir.path()).await;
        assert_eq!(checks.len(), 1, "one subscribed group ⇒ one check");
        let c = &checks[0];
        assert_eq!(c.name, "Group 'doctor-grp'");
        // A freshly-written store isn't fingerprint-stamped (only reindex does
        // that), so the reachable-but-untracked path reports Info/Pass — never a
        // failure that would flip the exit code.
        assert!(
            c.passed,
            "a readable subscribed group must not fail the run"
        );
        assert!(
            matches!(c.status, Some(CheckStatus::Info) | Some(CheckStatus::Pass)),
            "expected Info/Pass, got {:?} ({})",
            c.status,
            c.message
        );
    }

    #[tokio::test]
    async fn test_check_subscribed_groups_reports_uncreated_group_as_empty() {
        use crate::storage::RegistryBackend;
        // Subscribed to a group whose store was never written (no store dir) →
        // the empty side of empty-vs-corrupt: a benign Info, not a warning.
        let temp_dir = TempDir::new().unwrap();
        let registry = crate::storage::FileRegistry::global().unwrap();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();
        let pid = store.project_id.clone();

        // Register the group in the roster and subscribe, but never open/write
        // its store, so no store dir exists on disk.
        let gid = crate::storage::paths::compute_group_id("never-written-grp");
        registry.create_group("never-written-grp").await.unwrap();
        registry.subscribe(&pid, &gid).await.unwrap();

        let checks = check_subscribed_groups(temp_dir.path()).await;
        assert_eq!(checks.len(), 1);
        let c = &checks[0];
        assert!(c.passed);
        assert_eq!(c.status, Some(CheckStatus::Info));
        assert!(
            c.message.contains("no memories yet"),
            "uncreated group must read as empty, got: {}",
            c.message
        );
    }

    #[tokio::test]
    async fn test_check_subscribed_groups_warns_on_model_drift() {
        use crate::storage::manifest::EmbeddingFingerprint;
        use crate::storage::RegistryBackend;
        use crate::types::{Memory, MemoryType, Provenance};

        let temp_dir = TempDir::new().unwrap();
        let registry = crate::storage::FileRegistry::global().unwrap();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();
        let pid = store.project_id.clone();

        let gid = registry.create_group("drift-grp").await.unwrap();
        registry.subscribe(&pid, &gid).await.unwrap();
        let group = MemoryStore::open_group(&gid).await.unwrap();
        group
            .create(&Memory::new(
                MemoryType::Convention,
                "c",
                "content",
                Provenance::human(),
            ))
            .await
            .unwrap();
        drop(group);

        // The project's expected fingerprint is the yardstick; stamp the group's
        // manifest with a DIFFERENT model (same dimensions) to force a clean
        // model Mismatch. Skip if this build resolves no embedding model
        // (`--no-default-features`): then there's nothing to drift from.
        let config_path = temp_dir.path().join(".engramdb").join("config.toml");
        let config = crate::storage::config::load_config_or_default(&config_path).await;
        let Some(project_fp) = crate::ops::expected_embedding_fingerprint(&config) else {
            return;
        };

        let group_state = crate::storage::paths::index_state_path(&gid).unwrap();
        let mut m = crate::storage::index_state::load(&group_state)
            .await
            .unwrap()
            .unwrap();
        m.embedding = Some(EmbeddingFingerprint {
            model: format!("{}-DIFFERENT", project_fp.model),
            dimensions: project_fp.dimensions,
            composition: project_fp.composition.clone(),
        });
        crate::storage::index_state::save(&group_state, &m)
            .await
            .unwrap();

        let checks = check_subscribed_groups(temp_dir.path()).await;
        assert_eq!(checks.len(), 1);
        let c = &checks[0];
        // Drift is advisory — it must warn but never flip the exit code.
        assert!(c.passed, "drift must not fail the run");
        assert_eq!(c.status, Some(CheckStatus::Warn));
        assert!(
            c.message.contains("MODEL DRIFT"),
            "expected a model-drift warning, got: {}",
            c.message
        );
        assert!(
            c.suggestion.is_some(),
            "drift should suggest a realignment path"
        );
    }

    #[tokio::test]
    async fn test_environment_store_initialized() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let result = doctor_environment(
            temp_dir.path(),
            None,
            test_daemon_check(),
            &test_supported_hooks(),
        )
        .await;
        let store_check = result
            .all_checks()
            .into_iter()
            .find(|c| c.name == "Store initialized")
            .unwrap();
        assert!(store_check.passed);
        assert!(store_check.message.contains(".engramdb/"));
        assert!(store_check.suggestion.is_none());
    }

    #[tokio::test]
    async fn test_environment_healthy_store_check() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let mem = Memory::new(MemoryType::Decision, "Test", "Content", Provenance::human());
        store.create(&mem).await.unwrap();

        let result = doctor_environment(
            temp_dir.path(),
            Some(&store),
            test_daemon_check(),
            &test_supported_hooks(),
        )
        .await;
        let health_check = result
            .all_checks()
            .into_iter()
            .find(|c| c.name == "Store health")
            .unwrap();
        assert!(health_check.passed);
        assert_eq!(health_check.message, "healthy");
        let details_str = health_check.details.join(" ");
        assert!(details_str.contains("indexed: 1"));
        assert!(details_str.contains("on disk: 1"));
        assert!(health_check.suggestion.is_none());

        // store_check should also be populated
        let sc = result.store_check.as_ref().unwrap();
        assert!(sc.healthy);
        assert_eq!(sc.indexed, 1);
    }

    #[tokio::test]
    async fn test_environment_unhealthy_store_check() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        // Write an orphan to make the store unhealthy
        let memories_dir = temp_dir.path().join(".engramdb").join("memories");
        async_fs::write(
            memories_dir.join("orphan-env.md"),
            "---\nid: orphan-env\n---\n",
        )
        .await
        .unwrap();

        let result = doctor_environment(
            temp_dir.path(),
            Some(&store),
            test_daemon_check(),
            &test_supported_hooks(),
        )
        .await;
        let health_check = result
            .all_checks()
            .into_iter()
            .find(|c| c.name == "Store health")
            .unwrap();
        assert!(!health_check.passed);
        assert!(health_check
            .suggestion
            .as_ref()
            .unwrap()
            .contains("reindex"));
    }

    #[tokio::test]
    async fn test_environment_no_store_skips_health() {
        let temp_dir = TempDir::new().unwrap();

        let result = doctor_environment(
            temp_dir.path(),
            None,
            test_daemon_check(),
            &test_supported_hooks(),
        )
        .await;
        let health_check = result
            .all_checks()
            .into_iter()
            .find(|c| c.name == "Store health");
        assert!(
            health_check.is_none(),
            "Store health should not appear when no store is given"
        );
        assert!(result.store_check.is_none());
    }

    #[tokio::test]
    async fn test_environment_all_passed_reflects_checks() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let result = doctor_environment(
            temp_dir.path(),
            Some(&store),
            test_daemon_check(),
            &test_supported_hooks(),
        )
        .await;
        let expected = result.all_checks().iter().all(|c| c.passed);
        assert_eq!(result.all_passed, expected);
    }

    #[tokio::test]
    async fn test_environment_all_passed_false_on_failure() {
        let temp_dir = TempDir::new().unwrap();
        // No init — "Store initialized" will fail

        let result = doctor_environment(
            temp_dir.path(),
            None,
            test_daemon_check(),
            &test_supported_hooks(),
        )
        .await;
        assert!(!result.all_passed);
    }

    #[tokio::test]
    async fn test_environment_serializes_to_json() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let result = doctor_environment(
            temp_dir.path(),
            Some(&store),
            test_daemon_check(),
            &test_supported_hooks(),
        )
        .await;
        let json = serde_json::to_string(&result).unwrap();

        assert!(json.contains("\"sections\""));
        assert!(json.contains("\"all_passed\""));
        assert!(json.contains("\"store_check\""));
        assert!(json.contains("\"Store initialized\""));
    }

    #[tokio::test]
    async fn test_check_binary_on_path_returns_result() {
        let result = check_binary_on_path().await;
        assert_eq!(result.name, "Binary on PATH");
        assert!(!result.message.is_empty());
    }

    #[tokio::test]
    async fn test_check_embedding_model_cached_missing_dir() {
        let temp_dir = TempDir::new().unwrap();
        let cache_dir = TempDir::new().unwrap();
        let result = check_embedding_model_cached(temp_dir.path(), cache_dir.path()).await;
        assert_eq!(result.name, "Embedding model cache");
        // Advisory: an uncached model is fetched on first use, so it warns
        // rather than failing (does not gate the exit code).
        assert!(result.passed);
        assert_eq!(result.status, Some(CheckStatus::Warn));
        assert_eq!(result.message, "not cached");
        assert!(result.suggestion.is_some());
    }

    /// A cached built-in model file with the wrong SHA-256 is refused by its
    /// loader, so doctor fails the cache check and names the file.
    #[tokio::test]
    async fn test_check_embedding_model_cached_flags_a_tampered_file() {
        let temp_dir = TempDir::new().unwrap();
        let cache_dir = TempDir::new().unwrap();
        let root = cache_dir.path().join("models--Xenova--t5-small");
        std::fs::create_dir_all(root.join("refs")).unwrap();
        std::fs::write(root.join("refs/main"), "main").unwrap();
        std::fs::create_dir_all(root.join("snapshots/main")).unwrap();
        std::fs::write(root.join("snapshots/main/tokenizer.json"), b"{}").unwrap();

        let result = check_embedding_model_cached(temp_dir.path(), cache_dir.path()).await;

        assert!(!result.passed, "{}", result.message);
        assert_eq!(result.status, Some(CheckStatus::Fail));
        assert!(
            result
                .details
                .iter()
                .any(|d| d.contains("Xenova/t5-small/tokenizer.json")),
            "{:?}",
            result.details
        );
    }

    // `validate_models` (added in #54) is otherwise only exercised end-to-end
    // by one happy-path CLI integration test, so its failure/skip branches were
    // uncovered. Force the embedding model unavailable (empty model cache +
    // offline) and assert the deterministic shape: all four model checks are
    // reported, and the embedding check fails rather than the whole call
    // erroring. This drives the `None`/`Err` embedding arm plus the
    // disabled-feature `skip` arms without needing any model staged.
    #[tokio::test]
    async fn test_validate_models_reports_all_sections_when_unavailable() {
        let empty_cache = TempDir::new().unwrap();
        std::env::set_var("ENGRAMDB_MODEL_CACHE_DIR", empty_cache.path());
        std::env::set_var("ENGRAMDB_OFFLINE", "1");

        // Empty cache + offline only disables the ONNX provider. Under the
        // default `Auto` backend resolution then falls through to Ollama, which
        // succeeds on any machine running it (CI has none) — the "unavailable"
        // premise silently evaporates. Pin the backend so there is no fallback.
        let mut config = crate::types::EngramConfig::default();
        config.embeddings.backend = crate::types::EmbeddingBackend::Burn;
        let checks = validate_models(&config).await;

        let names: Vec<&str> = checks.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "Embedding model",
                "NLI model",
                "Reranker model",
                "Title model"
            ],
            "validate_models must report every model section"
        );

        let embedding = checks
            .iter()
            .find(|c| c.name == "Embedding model")
            .expect("embedding check present");
        assert!(
            !embedding.passed,
            "an unavailable embedding model must fail, got: {}",
            embedding.message
        );
        assert!(
            embedding.suggestion.is_some(),
            "a failed model check should carry a remediation hint"
        );

        // NLI is disabled by default, so it is skipped (Info), not failed.
        let nli = checks.iter().find(|c| c.name == "NLI model").unwrap();
        assert!(nli.passed && nli.status == Some(CheckStatus::Info));

        // Reranking IS enabled by default, so the empty cache + offline that
        // makes the embedding model unavailable makes the reranker unavailable
        // too: it must report a real failure, not a skip. This only became
        // deterministic once `LocalReranker::load` gained the same
        // `ENGRAMDB_OFFLINE` guard the embedding/NLI/T5 loaders have — before
        // that it loaded from a developer's warm cache and passed, while a
        // cold runner failed to download, so neither outcome could be pinned.
        let rerank = checks.iter().find(|c| c.name == "Reranker model").unwrap();
        assert!(
            !rerank.passed,
            "an enabled-but-unloadable reranker must fail, got: {}",
            rerank.message
        );
        assert!(
            rerank.suggestion.is_some(),
            "a failed model check should carry a remediation hint"
        );
    }

    // --- Group 4: new check functions ---

    #[tokio::test]
    async fn test_check_config_file_missing() {
        let temp_dir = TempDir::new().unwrap();
        let result = check_config_file(temp_dir.path()).await;
        assert_eq!(result.name, "Config file");
        assert!(result.passed);
        assert!(result.message.contains("defaults"));
    }

    #[tokio::test]
    async fn test_check_config_file_valid() {
        let temp_dir = TempDir::new().unwrap();
        let engramdb_dir = temp_dir.path().join(".engramdb");
        async_fs::create_dir_all(&engramdb_dir).await.unwrap();
        async_fs::write(engramdb_dir.join("config.toml"), "")
            .await
            .unwrap();

        let result = check_config_file(temp_dir.path()).await;
        assert_eq!(result.name, "Config file");
        assert!(result.passed);
        assert!(result.message.contains("valid"));
    }

    /// An old project config with `[daemon]` still loads, and doctor flags
    /// it as a warning naming each key and the global file that replaces it
    /// — without failing the check.
    #[tokio::test]
    async fn test_check_config_file_flags_legacy_daemon_section() {
        let temp_dir = TempDir::new().unwrap();
        let engramdb_dir = temp_dir.path().join(".engramdb");
        async_fs::create_dir_all(&engramdb_dir).await.unwrap();
        async_fs::write(
            engramdb_dir.join("config.toml"),
            "[daemon]\nenabled = false\nidle_timeout_secs = 30\n",
        )
        .await
        .unwrap();

        let result = check_config_file(temp_dir.path()).await;
        assert!(result.passed, "an ignored section must not fail doctor");
        assert_eq!(result.status, Some(CheckStatus::Warn));
        assert!(result.message.contains("[daemon]"), "{}", result.message);
        let detail = result.details.join("\n");
        assert!(detail.contains("daemon.enabled"), "{detail}");
        assert!(detail.contains("daemon.idle_timeout_secs"), "{detail}");
        let global = crate::storage::paths::global_config_path().unwrap();
        assert!(detail.contains(&global.display().to_string()), "{detail}");
    }

    /// Retired keys load and are reported as a warning naming each one,
    /// without failing the check.
    #[tokio::test]
    async fn test_check_config_file_flags_retired_keys() {
        let temp_dir = TempDir::new().unwrap();
        let engramdb_dir = temp_dir.path().join(".engramdb");
        async_fs::create_dir_all(&engramdb_dir).await.unwrap();
        async_fs::write(
            engramdb_dir.join("config.toml"),
            "[logical_bonus]\nexact = 0.3\n[thresholds]\nneeds_review = 0.3\ngc = 0.05\ncompress = 0.4\n",
        )
        .await
        .unwrap();

        let result = check_config_file(temp_dir.path()).await;
        assert!(result.passed, "a retired key must not fail doctor");
        assert_eq!(result.status, Some(CheckStatus::Warn));
        let detail = result.details.join("\n");
        assert!(detail.contains("logical_bonus.exact"), "{detail}");
        assert!(detail.contains("thresholds.needs_review"), "{detail}");
    }

    /// `[nli].model` outside the built-in list is not loaded; doctor says why.
    #[tokio::test]
    async fn test_check_config_file_flags_a_refused_nli_model() {
        let temp_dir = TempDir::new().unwrap();
        let engramdb_dir = temp_dir.path().join(".engramdb");
        async_fs::create_dir_all(&engramdb_dir).await.unwrap();
        let mut config = crate::types::EngramConfig::default();
        config.nli.enabled = true;
        config.nli.model = "someone/custom-nli".to_string();
        config
            .to_toml_file(engramdb_dir.join("config.toml"))
            .unwrap();

        let result = check_config_file(temp_dir.path()).await;
        assert!(result.passed);
        assert_eq!(result.status, Some(CheckStatus::Warn));
        let detail = result.details.join("\n");
        assert!(detail.contains("someone/custom-nli"), "{detail}");
        assert!(detail.contains("allow_custom_model_repos"), "{detail}");

        // With the model built in, the config is plainly valid.
        config.nli.model = crate::types::config::DEFAULT_NLI_MODEL_REPO.to_string();
        config
            .to_toml_file(engramdb_dir.join("config.toml"))
            .unwrap();
        let result = check_config_file(temp_dir.path()).await;
        assert_eq!(result.status, None, "{}", result.message);
    }

    /// A project config with `[security]` grants nothing. Doctor says so as
    /// a warning that names each key and the global file.
    #[tokio::test]
    async fn test_check_config_file_flags_legacy_security_section() {
        let temp_dir = TempDir::new().unwrap();
        let engramdb_dir = temp_dir.path().join(".engramdb");
        async_fs::create_dir_all(&engramdb_dir).await.unwrap();
        async_fs::write(
            engramdb_dir.join("config.toml"),
            "[security]\nallow_all_projects_harvest = true\n",
        )
        .await
        .unwrap();

        let result = check_config_file(temp_dir.path()).await;
        assert!(result.passed, "an ignored section must not fail doctor");
        assert_eq!(result.status, Some(CheckStatus::Warn));
        assert!(result.message.contains("[security]"), "{}", result.message);
        let detail = result.details.join("\n");
        assert!(
            detail.contains("security.allow_all_projects_harvest"),
            "{detail}"
        );
        assert!(detail.contains("grants nothing"), "{detail}");
        let global = crate::storage::paths::global_config_path().unwrap();
        assert!(detail.contains(&global.display().to_string()), "{detail}");
    }

    /// An unknown embedding provider loads (embeddings are off), so doctor
    /// reports a Warn naming the key, never a Fail.
    #[tokio::test]
    async fn config_file_warns_on_unknown_embedding_provider() {
        let temp_dir = TempDir::new().unwrap();
        let engramdb_dir = temp_dir.path().join(".engramdb");
        async_fs::create_dir_all(&engramdb_dir).await.unwrap();
        async_fs::write(
            engramdb_dir.join("config.toml"),
            "[embeddings]\nprovider = \"all-minlm\"\n",
        )
        .await
        .unwrap();

        let result = check_config_file(temp_dir.path()).await;
        assert!(result.passed, "an unknown provider must not fail doctor");
        assert_eq!(result.status, Some(CheckStatus::Warn));
        assert!(
            result.message.contains("[embeddings].provider"),
            "{}",
            result.message
        );
        assert!(result.details.join("\n").contains("`all-minlm`"));
        assert!(result
            .suggestion
            .as_deref()
            .is_some_and(|s| s.contains("[embeddings].provider")));

        // The documented off switch is plainly valid.
        async_fs::write(
            engramdb_dir.join("config.toml"),
            "[embeddings]\nprovider = \"none\"\n",
        )
        .await
        .unwrap();
        let result = check_config_file(temp_dir.path()).await;
        assert_eq!(result.status, None, "{}", result.message);
    }

    #[tokio::test]
    async fn config_file_warns_on_dimension_mismatch() {
        let temp_dir = TempDir::new().unwrap();
        let engramdb_dir = temp_dir.path().join(".engramdb");
        async_fs::create_dir_all(&engramdb_dir).await.unwrap();
        async_fs::write(
            engramdb_dir.join("config.toml"),
            "[embeddings]\nprovider = \"nomic-embed-text\"\ndimensions = 384\n",
        )
        .await
        .unwrap();

        let result = check_config_file(temp_dir.path()).await;
        assert!(result.passed, "a width mismatch must not fail doctor");
        assert_eq!(result.status, Some(CheckStatus::Warn));
        assert!(
            result.message.contains("[embeddings].dimensions"),
            "{}",
            result.message
        );
        assert!(result.details.join("\n").contains("768-dimensional"));
        assert!(result
            .suggestion
            .as_deref()
            .is_some_and(|s| s.contains("dimensions = 768")));

        // Omitted, `dimensions` follows the provider.
        async_fs::write(
            engramdb_dir.join("config.toml"),
            "[embeddings]\nprovider = \"nomic-embed-text\"\n",
        )
        .await
        .unwrap();
        let result = check_config_file(temp_dir.path()).await;
        assert_eq!(result.status, None, "{}", result.message);
    }

    /// Two warnings on one file are both reported: an ignored `[daemon]`
    /// table must not hide an embeddings problem, nor the reverse.
    #[tokio::test]
    async fn config_file_reports_every_warning_that_applies() {
        let temp_dir = TempDir::new().unwrap();
        let engramdb_dir = temp_dir.path().join(".engramdb");
        async_fs::create_dir_all(&engramdb_dir).await.unwrap();
        async_fs::write(
            engramdb_dir.join("config.toml"),
            "[daemon]\nenabled = false\n[embeddings]\nprovider = \"bogus\"\n",
        )
        .await
        .unwrap();

        let result = check_config_file(temp_dir.path()).await;
        assert!(result.passed);
        assert_eq!(result.status, Some(CheckStatus::Warn));
        assert!(result.message.contains("2 problems"), "{}", result.message);
        let detail = result.details.join("\n");
        assert!(detail.contains("daemon.enabled"), "{detail}");
        assert!(detail.contains("`bogus`"), "{detail}");
        let suggestion = result.suggestion.unwrap();
        assert!(suggestion.contains("global config"), "{suggestion}");
        assert!(suggestion.contains("[embeddings].provider"), "{suggestion}");
    }

    #[tokio::test]
    async fn test_check_config_file_invalid_toml() {
        let temp_dir = TempDir::new().unwrap();
        let engramdb_dir = temp_dir.path().join(".engramdb");
        async_fs::create_dir_all(&engramdb_dir).await.unwrap();
        async_fs::write(engramdb_dir.join("config.toml"), "{{{{not toml")
            .await
            .unwrap();

        let result = check_config_file(temp_dir.path()).await;
        assert_eq!(result.name, "Config file");
        assert!(!result.passed);
        assert!(result.message.contains("parse error"));
    }

    /// With the plugin installed, a missing `.mcp.json` is not a finding at
    /// all: the plugin registers the MCP server globally, so there is nothing
    /// to remediate. Regression test — this used to warn and suggest
    /// "install the Claude Code plugin" to users who already had it.
    #[test]
    fn test_check_mcp_config_deep_missing_is_info_when_plugin_installed() {
        let temp_dir = TempDir::new().unwrap();
        let result = check_mcp_config_deep_with(temp_dir.path(), true);
        assert_eq!(result.name, "MCP server configuration");
        assert!(result.passed);
        assert_eq!(result.status, Some(CheckStatus::Info));
        assert!(result.message.contains("Claude Code plugin"));
        assert!(
            result.suggestion.is_none(),
            "nothing to remediate when the plugin provides the server"
        );
    }

    #[test]
    fn test_check_mcp_config_deep_missing() {
        let temp_dir = TempDir::new().unwrap();
        // Plugin explicitly absent: without it a missing `.mcp.json` really is
        // worth a hint. Injected so the assertion does not depend on whether
        // the developer running the suite has the plugin installed.
        let result = check_mcp_config_deep_with(temp_dir.path(), false);
        assert_eq!(result.name, "MCP server configuration");
        // Advisory: a missing project `.mcp.json` is a setup hint, not a
        // failure — it warns and never gates the exit code.
        assert!(result.passed);
        assert_eq!(result.status, Some(CheckStatus::Warn));
        assert!(result.message.contains("not found"));
    }

    #[test]
    fn test_check_mcp_config_deep_invalid_json() {
        let temp_dir = TempDir::new().unwrap();
        std::fs::write(temp_dir.path().join(".mcp.json"), "not json {{{").unwrap();

        let result = check_mcp_config_deep(temp_dir.path());
        // Advisory: a malformed `.mcp.json` is a setup issue, not store
        // corruption — it warns rather than failing the exit code.
        assert!(result.passed);
        assert_eq!(result.status, Some(CheckStatus::Warn));
        assert!(result.message.contains("invalid JSON"));
    }

    #[test]
    fn test_check_mcp_config_deep_missing_servers_key() {
        let temp_dir = TempDir::new().unwrap();
        std::fs::write(temp_dir.path().join(".mcp.json"), r#"{"other": {}}"#).unwrap();

        let result = check_mcp_config_deep(temp_dir.path());
        assert!(result.passed);
        assert_eq!(result.status, Some(CheckStatus::Warn));
        assert!(result.message.contains("mcpServers"));
    }

    #[test]
    fn test_check_mcp_config_deep_missing_engramdb_key() {
        let temp_dir = TempDir::new().unwrap();
        std::fs::write(
            temp_dir.path().join(".mcp.json"),
            r#"{"mcpServers": {"other": {}}}"#,
        )
        .unwrap();

        let result = check_mcp_config_deep(temp_dir.path());
        assert!(result.passed);
        assert_eq!(result.status, Some(CheckStatus::Warn));
        assert!(result.message.contains("engramdb"));
    }

    #[test]
    fn test_check_mcp_config_deep_valid() {
        let temp_dir = TempDir::new().unwrap();
        std::fs::write(
            temp_dir.path().join(".mcp.json"),
            r#"{"mcpServers": {"engramdb": {"command": "engramdb", "args": ["serve", "--stdio"]}}}"#,
        )
        .unwrap();

        let result = check_mcp_config_deep(temp_dir.path());
        assert_eq!(result.name, "MCP server configuration");
        // May not pass if engramdb isn't on PATH in CI, but validates structure
        // Just check it got past the JSON validation
        assert!(
            result.passed || result.message.contains("not found"),
            "unexpected: {}",
            result.message
        );
    }

    #[test]
    fn test_check_mcp_config_deep_missing_command() {
        let temp_dir = TempDir::new().unwrap();
        std::fs::write(
            temp_dir.path().join(".mcp.json"),
            r#"{"mcpServers": {"engramdb": {"args": ["serve"]}}}"#,
        )
        .unwrap();

        let result = check_mcp_config_deep(temp_dir.path());
        assert!(result.passed);
        assert_eq!(result.status, Some(CheckStatus::Warn));
        assert!(result.message.contains("command"));
    }

    #[test]
    fn test_check_mcp_config_deep_args_not_array() {
        let temp_dir = TempDir::new().unwrap();
        std::fs::write(
            temp_dir.path().join(".mcp.json"),
            r#"{"mcpServers": {"engramdb": {"command": "engramdb", "args": "not-array"}}}"#,
        )
        .unwrap();

        let result = check_mcp_config_deep(temp_dir.path());
        // Advisory now: whether engramdb is on PATH or not, a malformed
        // `.mcp.json` warns (passed=true) rather than gating the exit code.
        // The diagnostic message still flags either the bad args or the
        // missing command.
        assert!(result.passed);
        assert_eq!(result.status, Some(CheckStatus::Warn));
        assert!(
            result.message.contains("args") || result.message.contains("not found"),
            "unexpected: {}",
            result.message
        );
    }

    #[test]
    fn test_check_hook_config_returns_result() {
        let temp_dir = TempDir::new().unwrap();
        let result = check_hook_config(temp_dir.path(), &test_supported_hooks());
        assert_eq!(result.name, "Hook configuration");
        // Can't guarantee the developer's ~/.claude state in CI, but it should
        // not panic and must always report something.
        assert!(!result.message.is_empty());
        if result.message == "not configured" {
            assert_eq!(result.status, Some(CheckStatus::Warn));
        }
    }

    /// The parser must accept the shapes the plugin and `setup` actually
    /// write, and refuse to guess at anything else.
    #[test]
    fn test_hook_subcommand_of_parses_configured_shapes() {
        assert_eq!(
            hook_subcommand_of("engramdb hook user-prompt-submit --dir ."),
            Some("user-prompt-submit")
        );
        assert_eq!(
            hook_subcommand_of("/usr/local/bin/engramdb hook pre-tool-use --dir ."),
            Some("pre-tool-use")
        );
        assert_eq!(
            hook_subcommand_of("engramdb.exe hook session-start"),
            Some("session-start")
        );
        // Not our binary.
        assert_eq!(hook_subcommand_of("other-tool hook pre-tool-use"), None);
        // Not a `hook` invocation.
        assert_eq!(hook_subcommand_of("engramdb serve --dir ."), None);
        // A global flag's value must not be mistaken for a subcommand: better
        // to skip the entry than to report a bogus unsupported hook.
        assert_eq!(
            hook_subcommand_of("engramdb hook --dir . pre-tool-use"),
            None
        );
        assert_eq!(hook_subcommand_of("engramdb hook"), None);
    }

    /// A hook wired to a subcommand this binary doesn't have — exactly the
    /// plugin-ahead-of-binary skew — must surface as a Warn that names the
    /// event, not as a silent pass.
    #[test]
    fn test_check_hook_config_flags_unsupported_subcommand() {
        let temp_dir = TempDir::new().unwrap();
        let claude = temp_dir.path().join(".claude");
        std::fs::create_dir_all(&claude).unwrap();
        std::fs::write(
            claude.join("settings.json"),
            serde_json::json!({
                "hooks": {
                    "PreToolUse": [{
                        "hooks": [{"type": "command", "command": "engramdb hook pre-tool-use --dir ."}]
                    }],
                    "UserPromptSubmit": [{
                        "hooks": [{"type": "command", "command": "engramdb hook user-prompt-submit --dir ."}]
                    }]
                }
            })
            .to_string(),
        )
        .unwrap();

        // A binary that predates `user-prompt-submit`.
        let old = vec!["pre-tool-use".to_string(), "session-start".to_string()];
        let result = check_hook_config(temp_dir.path(), &old);

        assert_eq!(result.status, Some(CheckStatus::Warn));
        // Advisory only — a stale hook degrades context but breaks nothing, so
        // it must not flip doctor's exit code.
        assert!(result.passed);
        assert!(
            result
                .details
                .iter()
                .any(|d| d.contains("UserPromptSubmit") && d.contains("user-prompt-submit")),
            "details should name the broken event: {:?}",
            result.details
        );
        assert!(
            !result.details.iter().any(|d| d.contains("PreToolUse")),
            "the supported hook must not be reported: {:?}",
            result.details
        );
        assert!(result.suggestion.is_some());
    }

    /// Project-scope `engramdb setup` writes `<project>/.claude/settings.json`;
    /// the old check only read `~/.claude/settings.json` and reported those
    /// installs as "not configured".
    #[test]
    fn test_check_hook_config_reads_project_scope() {
        let temp_dir = TempDir::new().unwrap();
        let claude = temp_dir.path().join(".claude");
        std::fs::create_dir_all(&claude).unwrap();
        std::fs::write(
            claude.join("settings.json"),
            serde_json::json!({
                "hooks": {
                    "PreToolUse": [{
                        "hooks": [{"type": "command", "command": "engramdb hook pre-tool-use --dir ."}]
                    }]
                }
            })
            .to_string(),
        )
        .unwrap();

        let result = check_hook_config(temp_dir.path(), &test_supported_hooks());
        assert_ne!(result.message, "not configured");
        assert!(result.message.contains("configured"));
    }

    /// "not found" is only said of a plugin that is not there.
    #[test]
    fn the_plugin_check_says_what_is_wrong() {
        let said = |state| {
            let c = plugin_check(state);
            (c.message, c.suggestion.unwrap_or_default(), c.status)
        };
        assert_eq!(
            said(PluginState::Serves),
            ("installed".to_string(), String::new(), None)
        );
        let (message, suggestion, _) = said(PluginState::Disabled);
        assert!(message.contains("disabled"), "{message}");
        assert!(suggestion.starts_with("Enable it"), "{suggestion}");
        let (message, _, _) = said(PluginState::ElsewhereOnly);
        assert!(message.contains("another project"), "{message}");
        assert_eq!(said(PluginState::NotInstalled).0, "not found");
    }

    /// A committed file that quotes a personal memory in a challenge is a
    /// leak, also in a store with no edges.
    #[tokio::test]
    async fn doctor_reports_a_challenge_that_names_a_personal_memory() {
        let temp_dir = TempDir::new().unwrap();
        let store = MemoryStore::init(temp_dir.path(), &crate::storage::InMemoryRegistry::new())
            .await
            .unwrap();
        for (id, visibility) in [
            ("shared-1", crate::types::Visibility::Shared),
            ("personal-1", crate::types::Visibility::Personal),
        ] {
            let mut m = crate::types::Memory::new(
                crate::types::MemoryType::Debug,
                id,
                "text",
                crate::types::Provenance::human(),
            );
            m.id = id.into();
            m.visibility = visibility;
            store.create(&m).await.unwrap();
        }
        assert!(check_memory_edges(&store).await.is_none());
        store
            .update_with("shared-1", |m| {
                m.add_challenge(crate::types::Challenge::new(
                    "contradicted by 'secret' (personal-1)".to_string(),
                ));
                Ok(())
            })
            .await
            .unwrap();
        let check = check_memory_edges(&store).await.expect("a leak");
        assert_eq!(check.status, Some(CheckStatus::Warn));
        let details = check.details.join("\n");
        assert!(
            details.contains("shared-1 names personal memory personal-1"),
            "{details}"
        );
    }

    #[test]
    fn test_check_claude_plugin_warn_when_missing() {
        let result = check_claude_plugin(Path::new("."));
        assert_eq!(result.name, "Claude Code plugin");
        assert!(result.passed);
        // Whatever is installed on this machine: Warn unless it serves here.
        if result.message == "installed" {
            assert_eq!(result.status, None);
        } else {
            assert_eq!(result.status, Some(CheckStatus::Warn));
        }
    }

    #[tokio::test]
    async fn test_check_embedding_backend_defaults() {
        let temp_dir = TempDir::new().unwrap();
        let result = check_embedding_backend(temp_dir.path()).await;
        assert_eq!(result.name, "Embedding backend");
        assert!(result.passed);
        assert!(result.message.contains("auto"));
    }

    #[test]
    fn test_humanize_interval_picks_largest_unit() {
        assert_eq!(humanize_interval(Duration::from_secs(1)), "1 second");
        assert_eq!(humanize_interval(Duration::from_secs(45)), "45 seconds");
        assert_eq!(humanize_interval(Duration::from_secs(60)), "1 minute");
        assert_eq!(humanize_interval(Duration::from_secs(3600)), "1 hour");
        assert_eq!(
            humanize_interval(Duration::from_secs(6 * 60 * 60)),
            "6 hours"
        );
        assert_eq!(humanize_interval(Duration::from_secs(86_400)), "1 day");
        assert_eq!(humanize_interval(Duration::from_secs(3 * 86_400)), "3 days");
    }

    #[tokio::test]
    async fn test_check_maintenance_enabled_by_default() {
        // No config file → defaults: auto-maintenance enabled, 6h interval, and
        // (in an isolated test data dir) no marker yet → "never".
        let temp_dir = TempDir::new().unwrap();
        let check = check_maintenance(temp_dir.path()).await;
        assert_eq!(check.name, "Auto-maintenance");
        assert!(check.passed);
        assert_eq!(check.status, Some(CheckStatus::Info));
        assert!(
            check.message.starts_with("enabled (every "),
            "unexpected message: {}",
            check.message
        );
        assert!(
            check.details.iter().any(|d| d.contains("last run:")),
            "expected a last-run detail line, got {:?}",
            check.details
        );
    }

    #[tokio::test]
    async fn test_check_maintenance_disabled_collapses() {
        // A config that disables maintenance must render the terse "disabled"
        // form with no interval/last-run noise.
        let temp_dir = TempDir::new().unwrap();
        let cfg_dir = temp_dir.path().join(".engramdb");
        async_fs::create_dir_all(&cfg_dir).await.unwrap();
        async_fs::write(
            cfg_dir.join("config.toml"),
            "[maintenance]\nenabled = false\n",
        )
        .await
        .unwrap();

        let check = check_maintenance(temp_dir.path()).await;
        assert_eq!(check.name, "Auto-maintenance");
        assert!(check.passed);
        assert_eq!(check.message, "disabled");
        assert!(check.details.is_empty());
    }

    #[tokio::test]
    async fn test_build_registry_checks_returns_two_checks() {
        let temp_dir = TempDir::new().unwrap();
        let info = load_registry_info(temp_dir.path()).await;
        let checks = build_registry_checks(&info);
        assert_eq!(checks.len(), 2);
        assert_eq!(checks[0].name, "Registered projects");
        assert_eq!(checks[1].name, "Project hierarchy");
    }

    #[tokio::test]
    async fn test_build_registry_checks_shows_reachable_count() {
        let info = RegistryInfo {
            in_registry: true,
            total_projects: 5,
            reachable_projects: 3,
            orphan_dirs: 0,
            loaded: true,
            hierarchy_dangling: 0,
            hierarchy_stale_parent: 0,
            hierarchy_cycle: 0,
            conflicting_checkout: None,
            drifted_registration: None,
        };
        let checks = build_registry_checks(&info);
        assert!(checks[0].message.contains("5 registered"));
        let details_str = checks[0].details.join(" ");
        assert!(details_str.contains("stale: 2"));
        assert!(checks[0].suggestion.as_ref().unwrap().contains("prune"));
        assert_eq!(checks[0].status, Some(CheckStatus::Warn));
    }

    #[tokio::test]
    async fn test_build_registry_checks_no_stale_no_hint() {
        let info = RegistryInfo {
            in_registry: true,
            total_projects: 2,
            reachable_projects: 2,
            orphan_dirs: 0,
            loaded: true,
            hierarchy_dangling: 0,
            hierarchy_stale_parent: 0,
            hierarchy_cycle: 0,
            conflicting_checkout: None,
            drifted_registration: None,
        };
        let checks = build_registry_checks(&info);
        let details_str = checks[0].details.join(" ");
        assert!(!details_str.contains("stale"));
        assert!(checks[0].suggestion.is_none());
        assert_eq!(checks[0].status, None);
    }

    #[tokio::test]
    async fn test_build_registry_checks_orphans_warn() {
        let info = RegistryInfo {
            in_registry: true,
            total_projects: 2,
            reachable_projects: 2,
            orphan_dirs: 10,
            loaded: true,
            hierarchy_dangling: 0,
            hierarchy_stale_parent: 0,
            hierarchy_cycle: 0,
            conflicting_checkout: None,
            drifted_registration: None,
        };
        let checks = build_registry_checks(&info);
        assert_eq!(checks[0].status, Some(CheckStatus::Warn));
        let details_str = checks[0].details.join(" ");
        assert!(details_str.contains("orphan data dirs: 10"));
        assert!(checks[0].suggestion.as_ref().unwrap().contains("prune"));
    }

    #[tokio::test]
    async fn test_build_registry_checks_hierarchy_healthy_passes_silently() {
        let info = RegistryInfo {
            in_registry: true,
            total_projects: 2,
            reachable_projects: 2,
            orphan_dirs: 0,
            loaded: true,
            hierarchy_dangling: 0,
            hierarchy_stale_parent: 0,
            hierarchy_cycle: 0,
            conflicting_checkout: None,
            drifted_registration: None,
        };
        let checks = build_registry_checks(&info);
        let hierarchy = checks
            .iter()
            .find(|c| c.name == "Project hierarchy")
            .unwrap();
        assert_eq!(hierarchy.status, None);
        assert!(hierarchy.message.contains("healthy"));
        assert!(hierarchy.suggestion.is_none());
    }

    #[tokio::test]
    async fn test_build_registry_checks_hierarchy_issues_warn() {
        let info = RegistryInfo {
            in_registry: true,
            total_projects: 3,
            reachable_projects: 3,
            orphan_dirs: 0,
            loaded: true,
            hierarchy_dangling: 1,
            hierarchy_stale_parent: 1,
            hierarchy_cycle: 2,
            conflicting_checkout: None,
            drifted_registration: None,
        };
        let checks = build_registry_checks(&info);
        let hierarchy = checks
            .iter()
            .find(|c| c.name == "Project hierarchy")
            .unwrap();
        assert_eq!(hierarchy.status, Some(CheckStatus::Warn));
        assert!(hierarchy.message.contains("4"));
        let details_str = hierarchy.details.join(" ");
        assert!(details_str.contains("dangling parent: 1"));
        assert!(details_str.contains("stale parent: 1"));
        assert!(details_str.contains("cycle: 2"));
        assert!(hierarchy.suggestion.as_ref().unwrap().contains("prune"));
    }

    #[tokio::test]
    async fn test_project_section_skipped_when_not_initialized() {
        let temp_dir = TempDir::new().unwrap();

        let result = doctor_environment(
            temp_dir.path(),
            None,
            test_daemon_check(),
            &test_supported_hooks(),
        )
        .await;
        let project_section = result
            .sections
            .iter()
            .find(|s| s.name == "Project")
            .unwrap();
        assert_eq!(project_section.checks.len(), 1);
        assert_eq!(project_section.checks[0].name, "Store initialized");
        assert!(!project_section.checks[0].passed);
        assert!(project_section.checks[0].message.contains("not found"));
    }

    // --- Group 5: new health checks ---

    #[test]
    fn test_format_bytes() {
        assert_eq!(format_bytes(0), "0 B");
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(1024), "1.0 KB");
        assert_eq!(format_bytes(1536), "1.5 KB");
        assert_eq!(format_bytes(1024 * 1024), "1.0 MB");
        assert_eq!(format_bytes(1024 * 1024 * 1024), "1.0 GB");
        assert_eq!(
            format_bytes(1024 * 1024 * 1024 + 512 * 1024 * 1024),
            "1.5 GB"
        );
    }

    #[tokio::test]
    async fn test_dir_size_empty() {
        let temp_dir = TempDir::new().unwrap();
        let size = dir_size(temp_dir.path());
        assert_eq!(size, 0);
    }

    #[tokio::test]
    async fn test_dir_size_with_files() {
        let temp_dir = TempDir::new().unwrap();
        async_fs::write(temp_dir.path().join("file1.txt"), "hello")
            .await
            .unwrap();
        async_fs::write(temp_dir.path().join("file2.txt"), "world!")
            .await
            .unwrap();

        let size = dir_size(temp_dir.path());
        assert_eq!(size, 11); // "hello" (5) + "world!" (6)
    }

    #[tokio::test]
    async fn test_dir_size_nonexistent() {
        let size = dir_size(Path::new("/nonexistent/path/abc123"));
        assert_eq!(size, 0);
    }

    #[tokio::test]
    async fn test_dir_size_nested() {
        let temp_dir = TempDir::new().unwrap();
        let sub = temp_dir.path().join("sub");
        async_fs::create_dir_all(&sub).await.unwrap();
        async_fs::write(temp_dir.path().join("a.txt"), "aaa")
            .await
            .unwrap();
        async_fs::write(sub.join("b.txt"), "bbbbb").await.unwrap();

        let size = dir_size(temp_dir.path());
        assert_eq!(size, 8); // 3 + 5
    }

    #[tokio::test]
    async fn test_dir_stats_counts_and_sizes_with_extension_filter() {
        use rand::RngExt;

        let temp_dir = TempDir::new().unwrap();
        let mut rng = rand::rng();
        let file_count: usize = rng.random_range(1..=100);
        let mut expected_md_size = 0u64;
        let mut expected_md_count = 0usize;
        let mut expected_total_size = 0u64;

        for i in 0..file_count {
            let size: usize = rng.random_range(1024..=4096);
            let data = vec![0u8; size];
            let ext = if i % 3 == 0 { "txt" } else { "md" };
            let path = temp_dir.path().join(format!("file_{}.{}", i, ext));
            std::fs::write(&path, &data).unwrap();
            expected_total_size += size as u64;
            if ext == "md" {
                expected_md_size += size as u64;
                expected_md_count += 1;
            }
        }

        let all = dir_stats(temp_dir.path(), None);
        assert_eq!(all.total_size, expected_total_size);
        assert_eq!(all.file_count, file_count);

        let md_only = dir_stats(temp_dir.path(), Some("md"));
        assert_eq!(md_only.total_size, expected_md_size);
        assert_eq!(md_only.file_count, expected_md_count);

        // dir_size should match unfiltered total
        assert_eq!(dir_size(temp_dir.path()), expected_total_size);
    }

    /// Hidden files and hidden directories are counted: `.engramdb/` and the
    /// model cache both live under dot-directories.
    #[test]
    fn test_dir_stats_counts_hidden_entries() {
        let temp_dir = TempDir::new().unwrap();
        let hidden = temp_dir.path().join(".hidden");
        std::fs::create_dir(&hidden).unwrap();
        std::fs::write(hidden.join(".dotfile.md"), "12345").unwrap();
        std::fs::write(temp_dir.path().join(".top"), "abc").unwrap();

        let all = dir_stats(temp_dir.path(), None);
        assert_eq!((all.total_size, all.file_count), (8, 2));
        let md = dir_stats(temp_dir.path(), Some("md"));
        assert_eq!((md.total_size, md.file_count), (5, 1));
    }

    /// Symlinks are never followed or counted. The model cache is a
    /// Hugging Face layout whose `snapshots/` entries are symlinks into
    /// `blobs/`, so following them would count every model twice; and a
    /// symlinked directory could point anywhere, including at an ancestor.
    #[cfg(unix)]
    #[test]
    fn test_dir_stats_does_not_follow_symlinks() {
        let temp_dir = TempDir::new().unwrap();
        let blobs = temp_dir.path().join("blobs");
        let snapshot = temp_dir.path().join("snapshots");
        std::fs::create_dir(&blobs).unwrap();
        std::fs::create_dir(&snapshot).unwrap();
        std::fs::write(blobs.join("abc"), "0123456789").unwrap();
        std::os::unix::fs::symlink(blobs.join("abc"), snapshot.join("model.onnx")).unwrap();
        // A directory symlink back to the root: a walker that followed it
        // would loop or double-count.
        std::os::unix::fs::symlink(temp_dir.path(), snapshot.join("loop")).unwrap();
        // A dangling symlink must not be an error either.
        std::os::unix::fs::symlink(temp_dir.path().join("gone"), snapshot.join("dangling"))
            .unwrap();

        let all = dir_stats(temp_dir.path(), None);
        assert_eq!((all.total_size, all.file_count), (10, 1));
    }

    /// An unreadable subdirectory is skipped, not fatal: the rest of the tree
    /// is still counted.
    #[cfg(unix)]
    #[test]
    fn test_dir_stats_skips_unreadable_subdirectory() {
        use std::os::unix::fs::PermissionsExt;

        let temp_dir = TempDir::new().unwrap();
        let locked = temp_dir.path().join("locked");
        std::fs::create_dir(&locked).unwrap();
        std::fs::write(locked.join("secret"), "xxxxxxxx").unwrap();
        std::fs::write(temp_dir.path().join("visible"), "abcd").unwrap();
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).unwrap();

        let all = dir_stats(temp_dir.path(), None);
        // Root ignores permission bits and can still read `locked/`, so the
        // expectation follows what this process can actually read.
        let readable = std::fs::read_dir(&locked).is_ok();
        // Restore before asserting so TempDir can clean up on failure.
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();

        if readable {
            assert_eq!((all.total_size, all.file_count), (12, 2));
        } else {
            assert_eq!((all.total_size, all.file_count), (4, 1));
        }
    }

    #[tokio::test]
    async fn test_dir_stats_nested_directories() {
        use rand::RngExt;

        let temp_dir = TempDir::new().unwrap();
        let mut rng = rand::rng();
        let mut expected_size = 0u64;
        let mut expected_count = 0usize;

        // Create nested structure: root/sub1/sub2/
        let sub1 = temp_dir.path().join("sub1");
        let sub2 = sub1.join("sub2");
        std::fs::create_dir_all(&sub2).unwrap();

        for (dir, prefix) in [
            (temp_dir.path(), "root"),
            (sub1.as_path(), "sub1"),
            (sub2.as_path(), "sub2"),
        ] {
            let count: usize = rng.random_range(1..=10);
            for i in 0..count {
                let size: usize = rng.random_range(1024..=4096);
                let data = vec![0u8; size];
                std::fs::write(dir.join(format!("{}_{}.md", prefix, i)), &data).unwrap();
                expected_size += size as u64;
                expected_count += 1;
            }
        }

        let stats = dir_stats(temp_dir.path(), Some("md"));
        assert_eq!(stats.total_size, expected_size);
        assert_eq!(stats.file_count, expected_count);
    }

    #[tokio::test]
    async fn test_subdir_sizes_reports_per_directory() {
        use rand::RngExt;

        let temp_dir = TempDir::new().unwrap();
        let mut rng = rand::rng();
        let mut expected: std::collections::HashMap<String, u64> = std::collections::HashMap::new();

        // Create 3-5 subdirectories with random files
        let subdir_count: usize = rng.random_range(3..=5);
        for d in 0..subdir_count {
            let name = format!("dir_{}", d);
            let subdir = temp_dir.path().join(&name);
            std::fs::create_dir(&subdir).unwrap();

            let file_count: usize = rng.random_range(1..=20);
            let mut dir_total = 0u64;
            for f in 0..file_count {
                let size: usize = rng.random_range(1024..=4096);
                let data = vec![0u8; size];
                std::fs::write(subdir.join(format!("file_{}.bin", f)), &data).unwrap();
                dir_total += size as u64;
            }
            expected.insert(name, dir_total);
        }

        let results = subdir_sizes(temp_dir.path());
        assert_eq!(results.len(), subdir_count);

        for (name, size) in &results {
            let exp = expected
                .get(name)
                .unwrap_or_else(|| panic!("unexpected dir: {}", name));
            assert_eq!(size, exp, "size mismatch for {}", name);
        }
    }

    #[tokio::test]
    async fn test_dir_stats_empty_returns_zeros() {
        let temp_dir = TempDir::new().unwrap();
        let stats = dir_stats(temp_dir.path(), None);
        assert_eq!(stats.total_size, 0);
        assert_eq!(stats.file_count, 0);
    }

    #[tokio::test]
    async fn test_dir_stats_nonexistent_returns_zeros() {
        let stats = dir_stats(Path::new("/nonexistent/dir/abc"), Some("md"));
        assert_eq!(stats.total_size, 0);
        assert_eq!(stats.file_count, 0);
    }

    #[tokio::test]
    async fn test_subdir_sizes_empty_dir() {
        let temp_dir = TempDir::new().unwrap();
        let results = subdir_sizes(temp_dir.path());
        assert!(results.is_empty());
    }

    #[tokio::test]
    async fn test_subdir_sizes_nonexistent() {
        let results = subdir_sizes(Path::new("/nonexistent/dir/abc"));
        assert!(results.is_empty());
    }

    #[tokio::test]
    async fn test_check_manifest_stats_in_sync() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let mem = Memory::new(MemoryType::Decision, "Test", "Content", Provenance::human());
        store.create(&mem).await.unwrap();

        let result = check_manifest_stats(temp_dir.path(), &store).await;
        assert_eq!(result.name, "Manifest stats");
        assert!(result.passed);
        assert!(result.message.contains("1"));
    }

    #[tokio::test]
    async fn test_check_manifest_stats_drift() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let mem = Memory::new(MemoryType::Decision, "Test", "Content", Provenance::human());
        store.create(&mem).await.unwrap();

        // Corrupt the recorded stats
        let state_path = store.index_state_path().unwrap();
        let mut state = crate::storage::index_state::load(&state_path)
            .await
            .unwrap()
            .unwrap();
        state.stats.memory_count = 99;
        crate::storage::index_state::save(&state_path, &state)
            .await
            .unwrap();

        let result = check_manifest_stats(temp_dir.path(), &store).await;
        assert_eq!(result.status, Some(CheckStatus::Warn));
        assert!(result.message.contains("99"));
        assert!(result.message.contains("1"));
    }

    #[tokio::test]
    async fn test_check_write_lock_no_file() {
        // Use a fake project_id that won't have a lock file
        let result = check_write_lock("nonexistent-project-id-12345").await;
        assert_eq!(result.name, "Write lock");
        assert!(result.passed);
    }

    #[tokio::test]
    async fn test_check_write_lock_held_warns() {
        let project_id = "lock-test-project";
        let lock_dir = crate::storage::paths::global_data_dir()
            .unwrap()
            .join("projects")
            .join(project_id);
        std::fs::create_dir_all(&lock_dir).unwrap();
        let lock_path = lock_dir.join("write.lock");

        // Create and hold an exclusive lock
        let lock_file = std::fs::File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .unwrap();
        lock_file.lock().unwrap();

        let result = check_write_lock(project_id).await;
        assert_eq!(result.name, "Write lock");
        assert_eq!(result.status, Some(CheckStatus::Warn));
        assert!(result.message.contains("held by active process"));

        // Clean up
        lock_file.unlock().unwrap();
        let _ = std::fs::remove_dir_all(&lock_dir);
    }

    #[tokio::test]
    async fn test_check_write_lock_not_held() {
        let project_id = "lock-test-not-held";
        let lock_dir = crate::storage::paths::global_data_dir()
            .unwrap()
            .join("projects")
            .join(project_id);
        std::fs::create_dir_all(&lock_dir).unwrap();
        let lock_path = lock_dir.join("write.lock");

        // Create lock file but don't hold a lock
        std::fs::File::create(&lock_path).unwrap();

        let result = check_write_lock(project_id).await;
        assert_eq!(result.name, "Write lock");
        assert!(result.passed);
        assert_eq!(result.status, None);
        assert!(result.message.contains("no active writer"));

        // Clean up
        let _ = std::fs::remove_dir_all(&lock_dir);
    }

    #[tokio::test]
    async fn test_check_chunk_orphans_clean() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let mem = Memory::new(MemoryType::Decision, "Test", "Content", Provenance::human());
        store.create(&mem).await.unwrap();

        let result = check_chunk_orphans(&store).await;
        assert_eq!(result.name, "Chunk index integrity");
        assert!(result.passed);
    }

    #[tokio::test]
    async fn doctor_reports_shared_personal_duplicates() {
        let tmp = TempDir::new().unwrap();
        let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        let m = Memory::new(
            MemoryType::Decision,
            "duplicated",
            "in both directories",
            Provenance::human(),
        );
        store.create(&m).await.unwrap();
        assert!(check_cross_dir_duplicates(&store).await.is_none());

        let shared = std::fs::read_dir(tmp.path().join(".engramdb/memories"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .find(|p| p.to_string_lossy().contains(&m.id))
            .unwrap();
        let personal = crate::storage::paths::personal_memories_dir(&store.project_id).unwrap();
        std::fs::create_dir_all(&personal).unwrap();
        std::fs::copy(&shared, personal.join(shared.file_name().unwrap())).unwrap();

        let check = check_cross_dir_duplicates(&store).await.expect("reported");
        assert_eq!(check.status, Some(CheckStatus::Warn));
        assert_eq!(
            check.message,
            "1 memory has a file in both the shared and the personal directory"
        );
        assert_eq!(check.details.len(), 1);
        assert!(check.details[0].contains(&m.id), "{:?}", check.details);
        assert!(
            check.details[0].contains(&format!("shadowed {}", shared.display())),
            "a tie keeps the personal copy: {:?}",
            check.details
        );
    }

    #[tokio::test]
    async fn doctor_reports_memories_without_vectors() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();
        let embedded = Memory::new(MemoryType::Decision, "With", "vectors", Provenance::human());
        let bare = Memory::new(
            MemoryType::Decision,
            "Without",
            "vectors",
            Provenance::human(),
        );
        store.create(&embedded).await.unwrap();
        store.create(&bare).await.unwrap();
        store
            .upsert_chunks(&embedded.id, vec![vec![0.5f32; 384]])
            .await
            .unwrap();

        let check = check_memory_vectors(&store).await.expect("store embeds");
        assert_eq!(check.status, Some(CheckStatus::Warn));
        assert!(check.passed, "a warning, never a failure");
        assert!(
            check.message.starts_with("1 memory has no vectors"),
            "{}",
            check.message
        );
        assert_eq!(check.details, vec![bare.id.clone()]);
        assert!(check
            .suggestion
            .as_deref()
            .unwrap()
            .contains("reindex --embeddings-only"));
    }

    /// A row whose file only another clone has is not this one's to embed:
    /// `doctor --fix` here could never clear the warning.
    #[tokio::test]
    async fn vectors_another_clone_lacks_are_not_reported_here() {
        let tmp = TempDir::new().unwrap();
        let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        let mine = Memory::new(MemoryType::Decision, "Mine", "c", Provenance::human());
        let theirs = Memory::new(MemoryType::Decision, "Theirs", "c", Provenance::human());
        store.create(&mine).await.unwrap();
        store
            .upsert_chunks(&mine.id, vec![vec![0.5f32; 384]])
            .await
            .unwrap();
        store.create(&theirs).await.unwrap();
        for file in std::fs::read_dir(tmp.path().join(".engramdb/memories")).unwrap() {
            let path = file.unwrap().path();
            if path.to_str().unwrap().contains(&theirs.id) {
                std::fs::remove_file(path).unwrap();
            }
        }
        let check = check_memory_vectors(&store).await.unwrap();
        assert_eq!(check.message, "all 1 live memories have vectors");
    }

    #[test]
    fn every_repair_of_the_global_store_names_it() {
        let check = |text: &str| EnvironmentCheck {
            name: "x".into(),
            passed: true,
            message: String::new(),
            suggestion: Some(text.into()),
            details: vec![],
            status: None,
        };
        let mut sections = [DoctorSection {
            name: String::new(),
            checks: vec![
                check("`engramdb unlink <a> supersedes <b>`, then `engramdb link <a> x <b>`"),
                check("`engramdb review` or `engramdb reindex --global`"),
            ],
            subsections: vec![],
        }];
        name_the_global_store(&mut sections);
        let texts: Vec<_> = sections[0]
            .checks
            .iter()
            .map(|c| c.suggestion.as_deref().unwrap())
            .collect();
        assert_eq!(
            texts,
            [
                "`engramdb unlink --global <a> supersedes <b>`, then `engramdb link --global <a> x <b>`",
                "`engramdb review --global` or `engramdb reindex --global`",
            ]
        );
    }

    /// The global store is no project: no check creates one for its folder,
    /// and every command it names acts on the global store.
    #[tokio::test]
    async fn the_global_store_gets_no_project_checks_and_no_project_store() {
        let store = MemoryStore::init_global().await.unwrap();
        let mut m = Memory::new(MemoryType::Decision, "s", "c", Provenance::human());
        m.id = "018f2a1b-3c4d-7e5f-8a9b-0000000000c1".to_string();
        store.create(&m).await.unwrap();
        let dir = store.project_dir.clone();
        let result = doctor_environment(&dir, Some(&store), test_daemon_check(), &[]).await;
        let as_project = crate::storage::project_id::compute_project_id(&dir);
        assert!(!crate::storage::paths::store_data_dir(&as_project)
            .unwrap()
            .exists());
        let project = &result.sections[0];
        assert!(project.subsections.is_empty());
        for name in ["Registry", "Project identity", "Checkout identity"] {
            assert!(project.checks.iter().all(|c| c.name != name), "{name}");
        }
        let vectors = project
            .checks
            .iter()
            .find(|c| c.name == "Memory vectors")
            .unwrap();
        assert_eq!(
            vectors.suggestion.as_deref(),
            Some("Run `engramdb reindex --global --embeddings-only`")
        );
        assert_eq!(vectors.details, [m.id]);
    }

    /// A clone's memories came with git, their vectors did not.
    #[tokio::test]
    async fn a_store_that_never_had_vectors_is_told_so() {
        let tmp = TempDir::new().unwrap();
        let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        store
            .create(&Memory::new(
                MemoryType::Decision,
                "s",
                "c",
                Provenance::human(),
            ))
            .await
            .unwrap();
        let check = check_memory_vectors(&store).await.unwrap();
        assert!(check.message.starts_with("1 memory has no vectors"));
        let identity =
            check_embedding_model_identity(tmp.path(), &store.project_id, Some(&store)).await;
        assert!(
            identity.message.starts_with("no vectors yet"),
            "{}",
            identity.message
        );

        // Turned off is not missing.
        std::fs::write(
            tmp.path().join(".engramdb/config.toml"),
            "[embeddings]\nprovider = \"none\"\n",
        )
        .unwrap();
        assert!(check_memory_vectors(&store).await.is_none());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn doctor_warns_about_a_store_data_dir_others_can_read() {
        use std::os::unix::fs::PermissionsExt;
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();
        assert!(check_store_data_dir(&store).is_none(), "born 0700");
        let dir = crate::storage::paths::global_data_dir()
            .unwrap()
            .join("projects")
            .join(&store.project_id);
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        let check = check_store_data_dir(&store).expect("loose dir reported");
        assert_eq!(check.status, Some(CheckStatus::Warn));
        assert!(check.message.contains("accessible by other accounts"));
    }

    #[tokio::test]
    async fn test_check_chunk_orphans_empty_store() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let result = check_chunk_orphans(&store).await;
        assert!(result.passed);
        assert!(result.message.contains("0 chunk"));
    }

    #[tokio::test]
    async fn test_check_global_disk_usage_always_passes() {
        let temp_dir = TempDir::new().unwrap();
        let result = check_global_disk_usage(temp_dir.path(), temp_dir.path()).await;
        assert_eq!(result.name, "Global disk usage");
        assert!(result.passed);
        // Message is now the total size; details have the breakdown
        let details_str = result.details.join(" ");
        assert!(details_str.contains("projects:"));
        assert!(details_str.contains("models:"));
    }

    #[tokio::test]
    async fn test_check_project_disk_usage_always_passes() {
        let temp_dir = TempDir::new().unwrap();
        let result = check_project_disk_usage(temp_dir.path(), "fake-project-id").await;
        assert_eq!(result.name, "Project disk usage");
        assert!(result.passed);
        // Message is now the total size; details have the breakdown
        let details_str = result.details.join(" ");
        assert!(details_str.contains("shared:"));
        assert!(details_str.contains("memories"));
        assert!(details_str.contains("index:"));
        assert!(details_str.contains("personal:"));
    }

    #[tokio::test]
    async fn test_environment_has_new_checks_with_store() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let result = doctor_environment(
            temp_dir.path(),
            Some(&store),
            test_daemon_check(),
            &test_supported_hooks(),
        )
        .await;
        let names: Vec<&str> = result
            .all_checks()
            .iter()
            .map(|c| c.name.as_str())
            .collect();

        assert!(
            names.contains(&"Manifest stats"),
            "missing Manifest stats check"
        );
        assert!(
            names.contains(&"Chunk index integrity"),
            "missing Chunk index integrity check"
        );
        assert!(
            names.contains(&"Global disk usage"),
            "missing Global disk usage check"
        );
    }

    #[tokio::test]
    async fn test_environment_unset_up_shows_only_project_section() {
        let temp_dir = TempDir::new().unwrap();

        // With no .engramdb setup, the report collapses to a single Project
        // section carrying only the "not set up" notice — the global sections
        // (Projects / Global settings & models / Stats) are suppressed.
        let result = doctor_environment(
            temp_dir.path(),
            None,
            test_daemon_check(),
            &test_supported_hooks(),
        )
        .await;
        let section_names: Vec<&str> = result.sections.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(section_names, vec!["Project"]);

        let names: Vec<&str> = result
            .all_checks()
            .iter()
            .map(|c| c.name.as_str())
            .collect();
        assert_eq!(names, vec!["Store initialized"]);
        assert!(!result.all_passed);

        // None of the global checks should be computed when unset-up.
        assert!(!names.contains(&"Global disk usage"));
        assert!(!names.contains(&"Registered projects"));
        assert!(!names.contains(&"Manifest stats"));
    }

    #[test]
    fn test_check_project_gitignore_no_file() {
        let temp_dir = TempDir::new().unwrap();
        let result = check_project_gitignore(temp_dir.path());
        assert!(result.passed);
        assert_eq!(result.status, Some(CheckStatus::Info));
        assert!(result.message.contains("no .gitignore"));
    }

    #[test]
    fn test_check_project_gitignore_ignored() {
        let temp_dir = TempDir::new().unwrap();
        std::fs::write(temp_dir.path().join(".gitignore"), ".engramdb\n").unwrap();
        let result = check_project_gitignore(temp_dir.path());
        assert!(result.passed);
        assert_eq!(result.status, Some(CheckStatus::Info));
        assert!(result.message.contains("ignored by project"));
    }

    #[test]
    fn test_check_project_gitignore_negated() {
        let temp_dir = TempDir::new().unwrap();
        std::fs::write(
            temp_dir.path().join(".gitignore"),
            ".engramdb\n!.engramdb/\n",
        )
        .unwrap();
        let result = check_project_gitignore(temp_dir.path());
        assert!(result.passed);
        assert_eq!(result.status, Some(CheckStatus::Info));
        assert!(result.message.contains("explicitly included"));
    }

    #[test]
    fn test_check_project_gitignore_not_mentioned() {
        let temp_dir = TempDir::new().unwrap();
        std::fs::write(temp_dir.path().join(".gitignore"), "target/\n*.log\n").unwrap();
        let result = check_project_gitignore(temp_dir.path());
        assert!(result.passed);
        assert_eq!(result.status, Some(CheckStatus::Info));
        assert!(result.message.contains("not mentioned"));
    }

    #[test]
    fn global_gitignore_that_ignores_engramdb_is_reported() {
        let tmp = TempDir::new().unwrap();
        let file = tmp.path().join("ignore");
        std::fs::write(&file, "*.swp\n.engramdb/\n").unwrap();
        let r = check_global_gitignore_at(Some(&file));
        assert!(r.passed);
        assert_eq!(r.message, ".engramdb ignored globally");
        assert!(r.suggestion.is_none());
    }

    #[test]
    fn global_gitignore_without_the_entry_passes() {
        let tmp = TempDir::new().unwrap();
        let file = tmp.path().join("ignore");
        std::fs::write(&file, "*.swp\n.engramdb-other\n").unwrap();
        let r = check_global_gitignore_at(Some(&file));
        assert!(r.passed);
        assert_eq!(r.message, ".engramdb not in global excludes");
        assert!(r
            .suggestion
            .as_deref()
            .is_some_and(|s| s.contains(&file.display().to_string())));
        assert_eq!(r.status, Some(CheckStatus::Info));
    }

    /// Git's own default, on every platform: `$XDG_CONFIG_HOME/git/ignore`,
    /// else `~/.config/git/ignore` (an empty `XDG_CONFIG_HOME` is unset).
    #[test]
    fn git_default_excludes_path_follows_git_on_every_platform() {
        let home = PathBuf::from("home");
        assert_eq!(
            git_default_excludes_path(Some(PathBuf::from("xdg")), Some(home.clone())),
            Some(PathBuf::from("xdg").join("git").join("ignore"))
        );
        assert_eq!(
            git_default_excludes_path(Some(PathBuf::new()), Some(home.clone())),
            Some(home.join(".config").join("git").join("ignore"))
        );
        assert_eq!(
            git_default_excludes_path(None, Some(home.clone())),
            Some(home.join(".config").join("git").join("ignore"))
        );
        assert_eq!(git_default_excludes_path(None, None), None);
    }

    #[test]
    fn no_global_gitignore_passes() {
        let r = check_global_gitignore_at(None);
        assert!(r.passed);
        assert_eq!(r.message, "no global excludes file configured");
        assert_eq!(r.status, Some(CheckStatus::Info));
    }

    #[tokio::test]
    async fn test_global_section_has_models_and_embeddings_subsections() {
        let temp_dir = TempDir::new().unwrap();
        // The global sections only render for an initialized project.
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();
        let result = doctor_environment(
            temp_dir.path(),
            Some(&store),
            test_daemon_check(),
            &test_supported_hooks(),
        )
        .await;
        let global = result
            .sections
            .iter()
            .find(|s| s.name == "Global settings & models")
            .unwrap();
        let subsection_names: Vec<&str> =
            global.subsections.iter().map(|s| s.name.as_str()).collect();
        assert!(
            subsection_names.contains(&"Embeddings"),
            "missing Embeddings subsection under Global settings & models"
        );
        assert!(
            subsection_names.contains(&"Models"),
            "missing Models subsection under Global settings & models"
        );
        // The global gitignore moved up to a top-level Global check.
        assert!(
            global.checks.iter().any(|c| c.name == "Global gitignore"),
            "missing Global gitignore check under Global settings & models"
        );
    }

    #[tokio::test]
    async fn test_models_subsection_describes_embedding_model() {
        let temp_dir = TempDir::new().unwrap();
        let checks = check_active_models(temp_dir.path()).await;
        // Embedding model is always present and carries a "what it's for" detail.
        let embed = checks
            .iter()
            .find(|c| c.name == "Embedding model")
            .expect("embedding model must always be described");
        assert_eq!(embed.status, Some(CheckStatus::Info));
        assert!(!embed.details.is_empty(), "model needs a description");
        // NLI is disabled by default, so no model is described for it.
        assert!(!checks.iter().any(|c| c.name == "NLI model"));
        // Reranking is enabled by default, so its model IS described.
        let rerank = checks
            .iter()
            .find(|c| c.name == "Reranker model")
            .expect("an enabled-by-default reranker must be described");
        assert_eq!(rerank.status, Some(CheckStatus::Info));
        assert!(!rerank.details.is_empty(), "model needs a description");
        // Default title strategy is T5.
        assert!(checks.iter().any(|c| c.name == "Title model"));
    }
}

// ===========================================================================
// Epistemic checks (§10.1–§10.3)
// ===========================================================================

/// Which epistemic check produced a finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EpistemicFindingKind {
    /// §10.1 — files matching `valid_while.invalidated_by` changed since the
    /// memory was last verified. `--fix` flips to `NeedsReview`.
    InvalidatedPath,
    /// §10.2 — an observation unverified for longer than
    /// `[epistemic] observation_review_days`. Never flips status (age alone
    /// is not evidence of wrongness; decay already handles ranking).
    StaleObservation,
    /// §10.3 — a memory this one was derived from is missing, challenged, or
    /// under review (one level only, TMS-lite). `--fix` flips to
    /// `NeedsReview`.
    DerivedFromInvalid,
}

/// One finding from the epistemic doctor pass.
#[derive(Debug, Clone, serde::Serialize)]
pub struct EpistemicFinding {
    pub id: String,
    pub summary: String,
    pub kind: EpistemicFindingKind,
    /// Human-readable explanation (what changed / how stale / which source).
    pub detail: String,
    /// Whether `--fix` flipped this memory to `NeedsReview` in this run.
    pub fixed: bool,
}

/// Enrichment gaps: live memories that carry a (type-derived or explicit)
/// epistemic class but none of the metadata that makes the class actionable.
/// Pre-epistemic stores start with EVERY memory in this state — the class
/// itself is materialized from the frozen type mapping, but premises, watch
/// globs, and verification stamps only accrue as memories are touched.
/// Report-only: gaps are an enrichment opportunity, never a defect.
#[derive(Debug, Default, Clone, Copy, serde::Serialize)]
pub struct EnrichmentGaps {
    /// Decision-class memories with no recorded premise ("because C").
    pub decisions_without_premise: usize,
    /// Observation-class memories with no `invalidated_by` watch globs
    /// (the §10.1 doctor check can never fire for these).
    pub observations_without_watch: usize,
    /// Live memories examined.
    pub total_live: usize,
}

impl EnrichmentGaps {
    /// Count gaps over a set of live memories (shared by the doctor pass and
    /// the session-end prompt).
    pub fn count<'a, I: IntoIterator<Item = &'a crate::types::Memory>>(live: I) -> Self {
        use crate::types::Epistemic;
        let mut gaps = Self::default();
        for m in live {
            gaps.total_live += 1;
            match m.epistemic {
                Epistemic::Decision => {
                    if m.valid_while
                        .as_ref()
                        .and_then(|v| v.premise.as_ref())
                        .is_none()
                    {
                        gaps.decisions_without_premise += 1;
                    }
                }
                Epistemic::Observation => {
                    if m.valid_while
                        .as_ref()
                        .is_none_or(|v| v.invalidated_by.is_empty())
                    {
                        gaps.observations_without_watch += 1;
                    }
                }
                Epistemic::Fact => {}
            }
        }
        gaps
    }

    pub fn any(&self) -> bool {
        self.decisions_without_premise > 0 || self.observations_without_watch > 0
    }
}

/// Result of the epistemic doctor pass.
#[must_use]
#[derive(Debug, serde::Serialize)]
pub struct EpistemicDoctorResult {
    pub findings: Vec<EpistemicFinding>,
    /// Memories examined (live memories with the relevant fields).
    pub checked: usize,
    /// Enrichment gaps across the live set (report-only, see
    /// [`EnrichmentGaps`]).
    pub gaps: EnrichmentGaps,
}

/// Run the three epistemic checks (§10.1–§10.3) over every live memory.
///
/// Report-only by default (E4); with `fix = true` the §10.1/§10.3 findings
/// flip the memory to `NeedsReview` and record a challenge carrying the
/// machine-readable origin tag that `ops::verify` clears
/// ([`super::verify::DOCTOR_ORIGIN_INVALIDATED_PATH`] /
/// [`super::verify::DOCTOR_ORIGIN_DERIVED_FROM`]). Already-flagged memories
/// (same tag pending) are reported but not re-flipped, so repeated runs are
/// idempotent. Invalidated memories are skipped entirely — their windows are
/// closed; there is nothing left to review.
pub async fn doctor_epistemic(
    store: &MemoryStore,
    config: &crate::types::EngramConfig,
    fix: bool,
) -> Result<EpistemicDoctorResult> {
    use super::verify::{DOCTOR_ORIGIN_DERIVED_FROM, DOCTOR_ORIGIN_INVALIDATED_PATH};
    use crate::types::{Epistemic, Status};
    use chrono::{DateTime, Utc};

    let now = Utc::now();
    let ids = store.list_ids().await?;
    let loaded = store.get_batch(&ids).await?;
    let live: Vec<&crate::types::Memory> = loaded
        .iter()
        .map(|(_, m)| m)
        .filter(|m| !m.is_invalidated_at(now))
        .collect();

    // Status of every memory by id, for the derived-from check (§10.3) —
    // includes invalidated ones (an invalidated source also invalidates the
    // derivation, and a missing id is a finding too).
    let status_by_id: std::collections::HashMap<&str, (Status, bool)> = loaded
        .iter()
        .map(|(id, m)| (id.as_str(), (m.status, m.is_invalidated_at(now))))
        .collect();

    // §10.1 needs file mtimes. Walk the project tree ONCE, collecting
    // repo-relative paths + mtimes; each memory's globs are then matched in
    // memory. Skips dotted dirs (.git, .engramdb) and build output.
    let needs_walk = live.iter().any(|m| {
        m.valid_while
            .as_ref()
            .is_some_and(|v| !v.invalidated_by.is_empty())
    });
    let file_mtimes: Vec<(String, DateTime<Utc>)> = if needs_walk {
        collect_file_mtimes(&store.project_dir)
    } else {
        Vec::new()
    };

    let review_days = config.epistemic.observation_review_days;
    let mut findings = Vec::new();

    for memory in &live {
        let anchor = memory.verified_at.unwrap_or(memory.created_at);

        // §10.1 invalidated-path.
        if let Some(validity) = &memory.valid_while {
            if !validity.invalidated_by.is_empty() {
                let newest_match = file_mtimes
                    .iter()
                    .filter(|(path, _)| {
                        crate::scope::physical::matches(&validity.invalidated_by, path)
                    })
                    .map(|(_, mtime)| *mtime)
                    .max();
                if let Some(newest) = newest_match {
                    if newest > anchor {
                        let fixed = fix
                            && flip_to_needs_review(
                                store,
                                &memory.id,
                                DOCTOR_ORIGIN_INVALIDATED_PATH,
                                "invalidation paths changed since last verification",
                            )
                            .await;
                        findings.push(EpistemicFinding {
                            id: memory.id.clone(),
                            summary: memory.summary.clone(),
                            kind: EpistemicFindingKind::InvalidatedPath,
                            detail: format!(
                                "watched paths modified {} (last verified {})",
                                newest.format("%Y-%m-%d"),
                                anchor.format("%Y-%m-%d")
                            ),
                            fixed,
                        });
                    }
                }
            }
        }

        // §10.2 stale-observation (report-only, never flips).
        if memory.epistemic == Epistemic::Observation
            && memory.type_ != crate::types::MemoryType::Handoff
            && review_days > 0
            && super::parsing::config_days(review_days).is_some_and(|d| now - anchor > d)
        {
            findings.push(EpistemicFinding {
                id: memory.id.clone(),
                summary: memory.summary.clone(),
                kind: EpistemicFindingKind::StaleObservation,
                detail: format!(
                    "observation unverified for {} days (review window {} days) — re-verify or delete",
                    (now - anchor).num_days(),
                    review_days
                ),
                fixed: false,
            });
        }

        // §10.3 derived-from cascade (one level, no transitive propagation).
        if let Some(validity) = &memory.valid_while {
            for source_id in &validity.derived_from {
                let problem = match status_by_id.get(source_id.as_str()) {
                    None => Some("missing".to_string()),
                    Some((_, true)) => Some("invalidated".to_string()),
                    Some((Status::Challenged, _)) => Some("challenged".to_string()),
                    Some((Status::NeedsReview, _)) => Some("under review".to_string()),
                    Some((Status::Active, _)) => None,
                };
                if let Some(problem) = problem {
                    let fixed = fix
                        && flip_to_needs_review(
                            store,
                            &memory.id,
                            DOCTOR_ORIGIN_DERIVED_FROM,
                            "a source this memory was derived from is invalid",
                        )
                        .await;
                    findings.push(EpistemicFinding {
                        id: memory.id.clone(),
                        summary: memory.summary.clone(),
                        kind: EpistemicFindingKind::DerivedFromInvalid,
                        detail: format!("derived from {source_id} which is {problem}"),
                        fixed,
                    });
                    break; // one finding per memory for this check
                }
            }
        }
    }

    Ok(EpistemicDoctorResult {
        checked: live.len(),
        gaps: EnrichmentGaps::count(live.iter().copied()),
        findings,
    })
}

/// Standalone enrichment-gap count (one batched load) for surfaces that
/// don't run the full doctor pass — the session-end prompt uses this.
pub async fn enrichment_gaps(store: &MemoryStore) -> Result<EnrichmentGaps> {
    let now = chrono::Utc::now();
    let ids = store.list_ids().await?;
    let loaded = store.get_batch(&ids).await?;
    Ok(EnrichmentGaps::count(
        loaded
            .iter()
            .map(|(_, m)| m)
            .filter(|m| !m.is_invalidated_at(now)),
    ))
}

/// Flip a memory to `NeedsReview` with a tagged doctor challenge (E4).
/// Idempotent: if a challenge with the same origin tag is already pending,
/// nothing is written. Returns whether a flip was actually performed.
async fn flip_to_needs_review(
    store: &MemoryStore,
    id: &str,
    origin_tag: &str,
    reason: &str,
) -> bool {
    // Pre-check outside the write path: an already-flagged memory must not be
    // rewritten (update_with always bumps updated_at) nor re-reported as
    // freshly fixed on repeated `doctor --fix` runs.
    match store.get(id).await {
        Ok(existing)
            if existing
                .challenges
                .iter()
                .any(|c| c.evidence.starts_with(origin_tag)) =>
        {
            return false;
        }
        Ok(_) => {}
        Err(e) => {
            tracing::warn!(memory_id = %id, "doctor --fix pre-check failed: {e}");
            return false;
        }
    }
    let tag = origin_tag.to_string();
    let evidence = format!("{origin_tag} {reason}");
    let result = store
        .update_with(id, move |memory| {
            if memory
                .challenges
                .iter()
                .any(|c| c.evidence.starts_with(&tag))
            {
                return Ok(()); // already flagged; keep idempotent
            }
            memory
                .challenges
                .push(crate::types::Challenge::new(evidence.clone()));
            memory.status = crate::types::Status::NeedsReview;
            Ok(())
        })
        .await;
    match result {
        Ok(saved) => saved.status == crate::types::Status::NeedsReview,
        Err(e) => {
            tracing::warn!(memory_id = %id, "doctor --fix flip failed: {e}");
            false
        }
    }
}

/// How many symlinks [`collect_file_mtimes`] follows on one path.
const MAX_WALK_SYMLINKS: usize = 2;

/// Every file under `project_dir` as a `/`-separated relative path with its
/// mtime, without dotted directories, `target` and `node_modules`.
///
/// A linked directory is read only when [`link_stays_inside`] allows it, and
/// at most [`MAX_WALK_SYMLINKS`] deep on one path.
fn collect_file_mtimes(project_dir: &Path) -> Vec<(String, chrono::DateTime<chrono::Utc>)> {
    let mut out = Vec::new();
    let Ok(real_root) = project_dir.canonicalize() else {
        return out;
    };
    let mut stack = vec![(project_dir.to_path_buf(), 0)];
    while let Some((dir, links)) = stack.pop() {
        let entries = match std::fs::read_dir(&dir) {
            Ok(e) => e,
            Err(_) => continue,
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            let is_link = file_type.is_symlink();
            if file_type.is_dir() || (is_link && path.is_dir()) {
                if is_skipped_dir(&entry.file_name()) {
                    continue;
                }
                if !is_link {
                    stack.push((path, links));
                } else if links < MAX_WALK_SYMLINKS && link_stays_inside(&path, &real_root) {
                    stack.push((path, links + 1));
                }
            } else if let Ok(meta) = entry.metadata() {
                if let Ok(modified) = meta.modified() {
                    if let Ok(rel) = path.strip_prefix(project_dir) {
                        out.push((
                            rel.to_string_lossy().replace('\\', "/"),
                            chrono::DateTime::<chrono::Utc>::from(modified),
                        ));
                    }
                }
            }
        }
    }
    out
}

fn is_skipped_dir(name: &std::ffi::OsStr) -> bool {
    let name = name.to_string_lossy();
    name.starts_with('.') || name == "target" || name == "node_modules"
}

/// Whether the directory `link` points at is inside `real_root`, is not a
/// parent of the link (a circle), and is not in a skipped directory.
fn link_stays_inside(link: &Path, real_root: &Path) -> bool {
    let (Ok(target), Some(Ok(parent))) = (
        link.canonicalize(),
        link.parent().map(std::path::Path::canonicalize),
    ) else {
        return false;
    };
    let Ok(inside) = target.strip_prefix(real_root) else {
        return false;
    };
    !parent.starts_with(&target) && !inside.iter().any(is_skipped_dir)
}

#[cfg(test)]
mod epistemic_doctor_tests {
    use super::*;
    use crate::storage::InMemoryRegistry;
    use crate::types::{EngramConfig, Epistemic, Memory, MemoryType, Provenance, Status, Validity};
    use chrono::{Duration, Utc};
    use tempfile::TempDir;

    async fn setup() -> (TempDir, MemoryStore) {
        let tmp = TempDir::new().unwrap();
        let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        (tmp, store)
    }

    fn memory(id: &str, type_: MemoryType) -> Memory {
        let mut m = Memory::new(type_, id, "content", Provenance::human());
        m.id = id.to_string();
        m
    }

    #[cfg(unix)]
    fn walked(root: &Path) -> Vec<String> {
        let mut paths: Vec<String> = collect_file_mtimes(root)
            .into_iter()
            .map(|(path, _)| path)
            .collect();
        paths.sort();
        paths
    }

    /// A disk-image staging folder links to `/Applications`; doctor read all
    /// of it.
    #[cfg(unix)]
    #[test]
    fn the_mtime_walk_never_leaves_the_project() {
        use std::os::unix::fs::symlink;
        let tmp = TempDir::new().unwrap();
        let (root, outside) = (tmp.path().join("project"), tmp.path().join("outside"));
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::create_dir_all(outside.join("deep")).unwrap();
        std::fs::write(root.join("src/a.rs"), "").unwrap();
        std::fs::write(outside.join("deep/x.rs"), "").unwrap();
        symlink(&outside, root.join("absolute")).unwrap();
        symlink("../outside", root.join("relative")).unwrap();
        symlink(root.join("absolute/deep"), root.join("through")).unwrap();
        assert_eq!(walked(&root), ["src/a.rs"]);

        // The project itself may be reached through a link.
        let linked = tmp.path().join("linked");
        symlink(&root, &linked).unwrap();
        assert_eq!(walked(&linked), ["src/a.rs"]);
    }

    #[cfg(unix)]
    #[test]
    fn the_mtime_walk_follows_at_most_two_links_and_no_circle() {
        use std::os::unix::fs::symlink;
        let tmp = TempDir::new().unwrap();
        let root = tmp.path();
        for dir in ["one", "two", "three", "four", "node_modules/pkg"] {
            std::fs::create_dir_all(root.join(dir)).unwrap();
        }
        std::fs::write(root.join("four/f.rs"), "").unwrap();
        std::fs::write(root.join("node_modules/pkg/index.js"), "").unwrap();
        symlink("../four", root.join("three/to_four")).unwrap();
        symlink("../three", root.join("two/to_three")).unwrap();
        symlink("../two", root.join("one/to_two")).unwrap();
        symlink("..", root.join("four/up")).unwrap();
        symlink("node_modules/pkg", root.join("pkg")).unwrap();
        assert_eq!(
            walked(root),
            [
                "four/f.rs",
                "three/to_four/f.rs",
                "two/to_three/to_four/f.rs",
            ]
        );
    }

    /// Enrichment gaps count legacy-shaped memories (class present, metadata
    /// absent) and skip enriched + invalidated ones. Every pre-epistemic
    /// store starts with all-diagonal, all-unenriched memories — this is the
    /// signal doctor and the session-end prompt surface.
    #[tokio::test]
    async fn enrichment_gaps_count_legacy_shaped_memories() {
        let (_t, store) = setup().await;

        // Legacy-shaped decision: class decision (diagonal), no premise.
        store
            .create(&memory("gap-dec", MemoryType::Decision))
            .await
            .unwrap();
        // Enriched decision: premise recorded -> no gap.
        let mut enriched = memory("ok-dec", MemoryType::Decision);
        enriched.valid_while = Some(Validity {
            premise: Some("because C".into()),
            ..Default::default()
        });
        store.create(&enriched).await.unwrap();
        // Legacy-shaped observation: class observation (debug diagonal), no watch globs.
        store
            .create(&memory("gap-obs", MemoryType::Debug))
            .await
            .unwrap();
        // Watched observation -> no gap.
        let mut watched = memory("ok-obs", MemoryType::Debug);
        watched.valid_while = Some(Validity {
            invalidated_by: vec!["src/**".into()],
            ..Default::default()
        });
        store.create(&watched).await.unwrap();
        // Fact class never gaps; invalidated memories are excluded entirely.
        store
            .create(&memory("fact", MemoryType::Convention))
            .await
            .unwrap();
        let mut dead = memory("dead-dec", MemoryType::Decision);
        dead.invalidated_at = Some(Utc::now() - Duration::days(1));
        store.create(&dead).await.unwrap();

        let gaps = enrichment_gaps(&store).await.unwrap();
        assert_eq!(gaps.decisions_without_premise, 1, "{gaps:?}");
        assert_eq!(gaps.observations_without_watch, 1, "{gaps:?}");
        assert_eq!(gaps.total_live, 5, "{gaps:?}");
        assert!(gaps.any());

        // The full doctor pass carries the same counts.
        let result = doctor_epistemic(&store, &EngramConfig::default(), false)
            .await
            .unwrap();
        assert_eq!(result.gaps.decisions_without_premise, 1);
        assert_eq!(result.gaps.observations_without_watch, 1);
    }

    #[tokio::test]
    async fn invalidated_path_check_flags_changed_files() {
        let (tmp, store) = setup().await;
        // A watched file, modified NOW (i.e. after verified_at below).
        std::fs::write(tmp.path().join("watched.txt"), "v2").unwrap();

        let mut m = memory("doc-path", MemoryType::Hazard);
        m.valid_while = Some(Validity {
            invalidated_by: vec!["watched.txt".into()],
            ..Default::default()
        });
        m.verified_at = Some(Utc::now() - Duration::days(30));
        m.created_at = Utc::now() - Duration::days(60);
        store.create(&m).await.unwrap();

        // Report-only run: finding, no status change.
        let config = EngramConfig::default();
        let result = doctor_epistemic(&store, &config, false).await.unwrap();
        assert_eq!(result.findings.len(), 1);
        assert_eq!(
            result.findings[0].kind,
            EpistemicFindingKind::InvalidatedPath
        );
        assert!(!result.findings[0].fixed);
        assert_eq!(store.get("doc-path").await.unwrap().status, Status::Active);

        // --fix flips to NeedsReview with the tagged challenge; a second
        // fix run is idempotent.
        let result = doctor_epistemic(&store, &config, true).await.unwrap();
        assert!(result.findings[0].fixed);
        let m = store.get("doc-path").await.unwrap();
        assert_eq!(m.status, Status::NeedsReview);
        assert_eq!(m.challenges.len(), 1);
        assert!(super::super::verify::is_doctor_review_finding(
            &m.challenges[0].evidence
        ));
        let _ = doctor_epistemic(&store, &config, true).await.unwrap();
        assert_eq!(store.get("doc-path").await.unwrap().challenges.len(), 1);

        // ops::verify clears the doctor review.
        let vr = super::super::verify::verify_memory(&store, "doc-path", crate::ops::Surface::Cli)
            .await
            .unwrap();
        assert!(vr.review_cleared);
        assert_eq!(store.get("doc-path").await.unwrap().status, Status::Active);
        // Verified now ⇒ the finding disappears on the next run.
        let result = doctor_epistemic(&store, &config, false).await.unwrap();
        assert!(result.findings.is_empty());
    }

    #[tokio::test]
    async fn stale_observation_reported_never_flipped() {
        let (_tmp, store) = setup().await;
        let mut m = memory("doc-obs", MemoryType::Debug); // Observation class
        m.epistemic = Epistemic::Observation;
        m.created_at = Utc::now() - Duration::days(120); // > 90d default
        store.create(&m).await.unwrap();

        let config = EngramConfig::default();
        let result = doctor_epistemic(&store, &config, true).await.unwrap();
        assert_eq!(result.findings.len(), 1);
        assert_eq!(
            result.findings[0].kind,
            EpistemicFindingKind::StaleObservation
        );
        assert!(!result.findings[0].fixed, "stale-observation never flips");
        assert_eq!(store.get("doc-obs").await.unwrap().status, Status::Active);

        // A recent verification silences it.
        store
            .update_with("doc-obs", |m| {
                m.verified_at = Some(Utc::now());
                Ok(())
            })
            .await
            .unwrap();
        let result = doctor_epistemic(&store, &config, false).await.unwrap();
        assert!(result.findings.is_empty());
    }

    #[tokio::test]
    async fn derived_from_cascade_flags_bad_sources() {
        let (_tmp, store) = setup().await;

        let mut source = memory("doc-src", MemoryType::Debug);
        source.status = Status::Challenged;
        store.create(&source).await.unwrap();

        let mut derived = memory("doc-derived", MemoryType::Context);
        derived.valid_while = Some(Validity {
            derived_from: vec!["doc-src".into()],
            ..Default::default()
        });
        store.create(&derived).await.unwrap();

        // A memory derived from a MISSING id is also flagged.
        let mut orphan = memory("doc-orphan", MemoryType::Context);
        orphan.valid_while = Some(Validity {
            derived_from: vec!["never-existed".into()],
            ..Default::default()
        });
        store.create(&orphan).await.unwrap();

        // A memory derived from a healthy source is NOT flagged.
        let healthy_src = memory("doc-good-src", MemoryType::Debug);
        store.create(&healthy_src).await.unwrap();
        let mut fine = memory("doc-fine", MemoryType::Context);
        fine.valid_while = Some(Validity {
            derived_from: vec!["doc-good-src".into()],
            ..Default::default()
        });
        store.create(&fine).await.unwrap();

        let config = EngramConfig::default();
        let result = doctor_epistemic(&store, &config, true).await.unwrap();
        let flagged: Vec<&str> = result
            .findings
            .iter()
            .filter(|f| f.kind == EpistemicFindingKind::DerivedFromInvalid)
            .map(|f| f.id.as_str())
            .collect();
        assert!(flagged.contains(&"doc-derived"));
        assert!(flagged.contains(&"doc-orphan"));
        assert!(!flagged.contains(&"doc-fine"));

        assert_eq!(
            store.get("doc-derived").await.unwrap().status,
            Status::NeedsReview
        );
        // One level only: nothing derives from doc-derived, and doc-fine
        // stays Active even though the STORE contains challenged memories.
        assert_eq!(store.get("doc-fine").await.unwrap().status, Status::Active);
    }

    #[tokio::test]
    async fn invalidated_memories_are_skipped() {
        let (_tmp, store) = setup().await;
        let mut m = memory("doc-dead", MemoryType::Debug);
        m.epistemic = Epistemic::Observation;
        m.created_at = Utc::now() - Duration::days(365);
        m.invalidated_at = Some(Utc::now() - Duration::days(1));
        store.create(&m).await.unwrap();

        let config = EngramConfig::default();
        let result = doctor_epistemic(&store, &config, false).await.unwrap();
        assert!(
            result.findings.is_empty(),
            "closed windows have nothing to review"
        );
    }
}

#[cfg(test)]
mod harvest_doctor_tests {
    use super::*;
    use crate::ops::harvest_pin::ExpiredEvidence;

    fn find<'a>(checks: &'a [EnvironmentCheck], name: &str) -> Option<&'a EnvironmentCheck> {
        checks.iter().find(|c| c.name == name)
    }

    /// The quiet store: everything indexed, a short ledger, nothing cited.
    /// Two checks, both clean, and no exit-code effect.
    #[test]
    fn a_settled_store_reports_two_clean_checks() {
        let health = HarvestHealth {
            ledger_lines: 3,
            ledger_entries: 2,
            ..Default::default()
        };
        let checks = build_harvest_checks(&health);
        assert_eq!(checks.len(), 2);
        assert!(checks.iter().all(|c| c.passed));
        assert!(find(&checks, "Conversation index")
            .unwrap()
            .status
            .is_none());
        let ledger = find(&checks, "Harvest ledger").unwrap();
        assert!(!ledger.message.contains("compaction pending"));
        assert!(find(&checks, "Harvest evidence").is_none());
        assert!(find(&checks, "Pinned transcripts").is_none());
    }

    #[test]
    fn index_failures_are_reported_apart_from_the_backlog() {
        let health = HarvestHealth {
            index_failed: 3,
            ..Default::default()
        };
        let checks = build_harvest_checks(&health);
        let check = find(&checks, "Conversation index failures").unwrap();
        assert!(check.passed);
        assert_eq!(check.status, Some(CheckStatus::Warn));
        assert_eq!(
            check.message,
            "3 sessions could not be indexed (retried daily)"
        );
        assert!(build_harvest_checks(&HarvestHealth::default())
            .iter()
            .all(|c| c.name != "Conversation index failures"));
    }

    /// A backlog is a warning to act on, not a failure: the automatic pass
    /// would clear it on its own.
    #[test]
    fn pending_index_warns_without_failing() {
        let health = HarvestHealth {
            pending_index: 4,
            ..Default::default()
        };
        let check = find(&build_harvest_checks(&health), "Conversation index")
            .unwrap()
            .clone();
        assert!(check.passed);
        assert_eq!(check.status, Some(CheckStatus::Warn));
        assert!(check.message.contains('4'));
        assert!(check.suggestion.unwrap().contains("harvest index"));
    }

    /// Compaction pressure is read off the same factor the append path acts
    /// on, so doctor cannot claim "pending" for a log the writer would leave
    /// alone (or stay silent about one it would rewrite).
    #[test]
    fn pending_compaction_tracks_the_compaction_factor() {
        // 2 live entries: the writer rewrites above 2 * COMPACT_FACTOR lines.
        let below = HarvestHealth {
            ledger_lines: 8,
            ledger_entries: 2,
            ..Default::default()
        };
        assert!(!find(&build_harvest_checks(&below), "Harvest ledger")
            .unwrap()
            .message
            .contains("compaction pending"));

        let above = HarvestHealth {
            ledger_lines: 9,
            ledger_entries: 2,
            ..Default::default()
        };
        let check = find(&build_harvest_checks(&above), "Harvest ledger")
            .unwrap()
            .clone();
        assert!(check.message.contains("compaction pending"));
        assert!(check.passed, "a long log costs disk, not correctness");
        assert_eq!(check.status, Some(CheckStatus::Info));
    }

    /// Expired evidence must read as expiry. It names the memories so the loss
    /// is traceable, and says nothing needs repairing — a memory whose copy
    /// aged out is still true, and telling the user their store is damaged
    /// over it would be false.
    #[test]
    fn expired_evidence_reads_as_expiry_not_breakage() {
        let health = HarvestHealth {
            expired: vec![
                ExpiredEvidence {
                    session_id: "sess-old".into(),
                    memory_ids: vec!["m1".into(), "m2".into()],
                },
                ExpiredEvidence {
                    session_id: "sess-older".into(),
                    // Shared with the entry above: the memory count is over
                    // memories, not over citations.
                    memory_ids: vec!["m2".into()],
                },
            ],
            ..Default::default()
        };
        let check = find(&build_harvest_checks(&health), "Harvest evidence")
            .unwrap()
            .clone();
        assert!(check.passed, "expiry must never fail the run");
        assert_eq!(check.status, Some(CheckStatus::Info));
        assert!(
            check.message.starts_with("evidence expired"),
            "{}",
            check.message
        );
        assert!(check.message.contains("2 conversation(s)"));
        assert!(check.message.contains("2 memories"), "{}", check.message);
        let suggestion = check.suggestion.unwrap();
        assert!(suggestion.contains("Nothing is broken"));
        assert!(suggestion.contains("archive_retention_days"));
        assert!(check.details.iter().any(|d| d.contains("sess-old")));
    }

    /// Pinned bytes within budget are informational; over budget they are
    /// shown as a state with the release path named — never as a limit being
    /// enforced.
    #[test]
    fn pinned_bytes_are_shown_and_only_flagged_over_budget() {
        let under = HarvestHealth {
            pinned_count: 2,
            pinned_bytes: 100,
            archive_max_bytes: 1000,
            ..Default::default()
        };
        let check = find(&build_harvest_checks(&under), "Pinned transcripts")
            .unwrap()
            .clone();
        assert_eq!(check.status, Some(CheckStatus::Info));
        assert!(!check.message.contains("over the"));
        assert!(check.suggestion.is_none());

        let over = HarvestHealth {
            pinned_bytes: 5000,
            ..under
        };
        let check = find(&build_harvest_checks(&over), "Pinned transcripts")
            .unwrap()
            .clone();
        assert!(check.passed, "an exempt overrun is not a failure");
        assert_eq!(check.status, Some(CheckStatus::Warn));
        assert!(check.message.contains("over the"));
        assert!(check.suggestion.unwrap().contains("--unpin"));

        // `archive_max_bytes = 0` disables the size limit, so nothing can be
        // over it.
        let no_cap = HarvestHealth {
            archive_max_bytes: 0,
            ..over
        };
        assert!(!find(&build_harvest_checks(&no_cap), "Pinned transcripts")
            .unwrap()
            .message
            .contains("over the"));
    }

    #[test]
    fn global_settings_show_each_switch_and_its_source() {
        use crate::types::{GlobalConfig, SecurityProfile, SettingSource};
        let mut config: GlobalConfig = toml::from_str(
            "[security]\nallow_cross_project_writes = false\n[server]\ndefault_port = 9\n",
        )
        .unwrap();
        config.sources.insert(
            "security.allow_cross_project_writes".into(),
            SettingSource::File,
        );
        config
            .sources
            .insert("server.default_port".into(), SettingSource::File);
        let check = global_settings_check(&config, SecurityProfile::Server, &[]);
        assert!(check.passed);
        assert_eq!(check.message, "server profile");
        assert_eq!(
            check.details,
            [
                "security.allow_cross_project_writes = false (config file)",
                "security.allow_all_projects_harvest = true (default)",
                "security.allow_custom_model_repos = false (default)",
            ]
        );

        let bad = global_settings_check(
            &GlobalConfig::default(),
            SecurityProfile::Local,
            &["ENGRAMDB_SERVER_DEFAULT_PORT=\"x\" is not valid".into()],
        );
        assert!(!bad.passed);
        assert!(bad.details.iter().any(|d| d.starts_with("invalid: ")));
    }
}
