//! `handoff list --all-projects`: the handoffs of every registered project
//! on this machine (the plugin's discover skill).
//!
//! Every registered project is read: a git worktree has no store of its
//! own (its handoffs are in its main checkout's), a linked sub-project
//! does. Each store is opened read-only
//! (nothing is created, migrated or recorded). Each handoff carries its
//! tidy signals (git read from the project's checkout) and `stale` when it
//! is older than the project's `[handoff] max_age_days`, past which session
//! start no longer loads it. A project whose store will not open is listed
//! with the error, never left out silently.

use std::path::{Path, PathBuf};

use anyhow::Result;
use chrono::{DateTime, Duration, Utc};
use serde::Serialize;

use super::read::{HandoffSummary, Handoffs, ListFilter};
use super::tidy::candidates;
use super::HandoffStatus;
use crate::storage::{MemoryStore, RegistryBackend, StorageError};

/// One handoff in the all-projects list.
#[derive(Debug, Clone, Serialize)]
pub struct DiscoveredHandoff {
    #[serde(flatten)]
    pub summary: HandoffSummary,
    /// `stale`, then the tidy signals (`finished`, `merged`, …).
    pub flags: Vec<&'static str>,
    pub age_days: i64,
}

/// One project's handoffs.
#[derive(Debug, Clone, Serialize)]
pub struct ProjectHandoffs {
    pub project_id: String,
    pub path: PathBuf,
    pub handoffs: Vec<DiscoveredHandoff>,
    /// Why the store could not be read.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Every registered project's handoffs that `filter` admits. Projects with none
/// are left out; a project whose path is gone is left out too (its entry
/// is `projects prune`'s business).
pub async fn list_all_projects(
    registry: &dyn RegistryBackend,
    filter: &ListFilter,
    now: DateTime<Utc>,
) -> Result<Vec<ProjectHandoffs>> {
    let reg = registry.load().await?;
    let mut out = Vec::new();
    // Every entry: a worktree has no store of its own (`NotInitialized`,
    // skipped), but a linked sub-project keeps its own handoffs.
    let mut entries: Vec<_> = reg.projects.iter().collect();
    entries.sort_by(|a, b| a.project_path.cmp(&b.project_path));
    let mut seen = std::collections::HashSet::new();
    for e in entries {
        if !seen.insert(e.project_id.clone()) {
            continue;
        }
        // A git worktree's handoffs are its main checkout's, even when the
        // repository commits `.engramdb/` and the worktree has a copy.
        if crate::storage::detect_worktree_main(Path::new(&e.project_path)).is_some() {
            continue;
        }
        let path = PathBuf::from(&e.project_path);
        if !matches!(path.try_exists(), Ok(true)) {
            continue;
        }
        match project_handoffs(&path, filter, now).await {
            Ok(list) if list.is_empty() => {}
            Ok(handoffs) => out.push(ProjectHandoffs {
                project_id: e.project_id.clone(),
                path,
                handoffs,
                error: None,
            }),
            Err(err) => {
                if matches!(
                    err.downcast_ref::<StorageError>(),
                    Some(StorageError::NotInitialized)
                ) {
                    continue;
                }
                out.push(ProjectHandoffs {
                    project_id: e.project_id.clone(),
                    path,
                    handoffs: Vec::new(),
                    error: Some(format!("{err:#}")),
                });
            }
        }
    }
    Ok(out)
}

async fn project_handoffs(
    path: &Path,
    filter: &ListFilter,
    now: DateTime<Utc>,
) -> Result<Vec<DiscoveredHandoff>> {
    let store = MemoryStore::open_read_only(path).await?;
    let config =
        crate::storage::config::load_config_or_default(&path.join(".engramdb").join("config.toml"))
            .await;
    let hs = Handoffs::read(&store).await?;
    if hs.all.is_empty() {
        return Ok(Vec::new());
    }
    let report = candidates(&hs, Some(path), now).await?;
    let stale_after = Duration::days(config.handoff.max_age_days.into());
    Ok(hs
        .all
        .iter()
        .filter(|m| {
            filter
                .branch
                .as_deref()
                .is_none_or(|b| m.handoff.as_ref().and_then(|h| h.branch.as_deref()) == Some(b))
        })
        .filter(|m| !filter.open_only || hs.status(m) == HandoffStatus::Open)
        .map(|m| {
            let saved_at = m.handoff.as_ref().map_or(m.created_at, |h| h.saved_at);
            let mut flags = Vec::new();
            // `max_age_days = 0` means no limit: nothing is stale.
            if config.handoff.max_age_days > 0
                && hs.status(m) == HandoffStatus::Open
                && now - saved_at > stale_after
            {
                flags.push("stale");
            }
            if let Some(c) = report.candidates.iter().find(|c| c.handoff.id == m.id) {
                flags.extend(c.signals.iter().map(|s| s.name));
            }
            DiscoveredHandoff {
                summary: hs.summary(m),
                flags,
                age_days: (now - saved_at).num_days().max(0),
            }
        })
        .collect())
}
