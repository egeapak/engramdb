//! `handoff close` and `handoff reopen` (plan D5).

use anyhow::Result;
use chrono::Utc;
use serde::Serialize;

use super::read::{HandoffSummary, Handoffs};
use crate::storage::MemoryStore;
use crate::types::handoff::close_reason;
use crate::types::EngramConfig;

/// What close or reopen did.
#[derive(Debug, Clone, Serialize)]
pub struct CloseResult {
    pub handoff: HandoffSummary,
    /// False when it was already closed (close) or already open (reopen).
    pub changed: bool,
    /// The task `--complete-task` completed, with how many memories it
    /// demoted.
    pub task_completed: Option<(String, usize)>,
    /// What went wrong after the close was written (a task that would not
    /// complete): the close stands.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// Close a handoff: work that is finished with nothing next. `reason` is
/// one of [`close_reason::ALL`]. With `complete_task`, the handoff's task
/// (if it names one) is completed as `task complete` does.
pub async fn close(
    store: &MemoryStore,
    config: &EngramConfig,
    target: &str,
    reason: &str,
    complete_task: bool,
) -> Result<CloseResult> {
    let reason = reason.trim().to_lowercase();
    if !close_reason::ALL.contains(&reason.as_str()) {
        anyhow::bail!(
            "unknown close reason {reason:?}; use one of: {}",
            close_reason::ALL.join(", ")
        );
    }
    let hs = Handoffs::read(store).await?;
    let m = hs.resolve(target)?;
    let id = m.id.clone();
    let changed = m.closed_at.is_none() || m.closed_reason.as_deref() != Some(reason.as_str());
    if changed {
        store
            .update_with(&id, |m| {
                if m.closed_at.is_none() {
                    m.closed_at = Some(Utc::now());
                }
                m.closed_reason = Some(reason.clone());
                Ok(())
            })
            .await?;
    }
    let task = m.handoff.as_ref().and_then(|h| h.task.clone());
    let mut warnings = Vec::new();
    let task_completed = match task.filter(|_| complete_task) {
        Some(task) => match crate::ops::task_complete(store, &task, &config.epistemic).await {
            Ok(done) => Some((task, done.demoted.len())),
            Err(e) => {
                warnings.push(format!(
                    "the handoff is closed, but task {task:?} was not completed: {e:#}"
                ));
                None
            }
        },
        None => None,
    };
    let hs = Handoffs::read(store).await?;
    let handoff = hs.summary(hs.get(&id).unwrap_or(m));
    Ok(CloseResult {
        handoff,
        changed,
        task_completed,
        warnings,
    })
}

/// Undo a close. The file was kept, so nothing else needs restoring.
pub async fn reopen(store: &MemoryStore, target: &str) -> Result<CloseResult> {
    let hs = Handoffs::read(store).await?;
    let m = hs.resolve(target)?;
    let id = m.id.clone();
    let changed = m.closed_at.is_some() || m.closed_reason.is_some();
    if changed {
        store
            .update_with(&id, |m| {
                m.closed_at = None;
                m.closed_reason = None;
                Ok(())
            })
            .await?;
    }
    let hs2 = Handoffs::read(store).await?;
    let handoff = hs2.summary(hs2.get(&id).unwrap_or(m));
    Ok(CloseResult {
        handoff,
        changed,
        task_completed: None,
        warnings: Vec::new(),
    })
}
