//! Memories that are live in sync and have no file in this checkout.
//!
//! Git takes memory files away for good reasons (a checkout of a branch that
//! never had them), so the scan sends no delete and records them absent. They
//! have no index row either, so nothing here finds them; this module names
//! them, and lets a delete reach them.

use super::sync::AbsentMemory;
use super::*;

/// What an id given to a delete names ([`MemoryStore::resolve_for_delete`]).
#[derive(Debug)]
pub enum DeleteTarget {
    /// A memory of this checkout, by its full id.
    Here(String),
    /// A memory that is live in sync and has no file here.
    Absent {
        id: String,
        /// `None` when this binary cannot read it (a newer binary's).
        memory: Option<Box<Memory>>,
    },
}

impl DeleteTarget {
    pub fn id(&self) -> &str {
        match self {
            DeleteTarget::Here(id) | DeleteTarget::Absent { id, .. } => id,
        }
    }
}

impl MemoryStore {
    /// The one memory a full id or a unique prefix names, for a delete:
    /// [`Self::resolve_id`] that also sees the memories that are live in
    /// sync and have no file here. The errors are the same. A prefix that
    /// names one memory here and one that is absent is ambiguous, since a
    /// delete is final on every device.
    pub async fn resolve_for_delete(&self, id: &str) -> Result<DeleteTarget> {
        // It is a prefix of every id, so it would name the only memory.
        if id.trim().is_empty() {
            return Err(StorageError::Validation("the memory id is empty".into()));
        }
        let mut ids: std::collections::BTreeSet<String> = self
            .index
            .find_ids_by_prefix(id)
            .await
            .map_err(StorageError::index("prefix search"))?
            .into_iter()
            .collect();
        ids.extend(self.live_in_sync(id).await?.into_iter().map(|(id, _)| id));
        let full = match ids.len() {
            0 => return Err(StorageError::NotFound(id.to_string())),
            _ if ids.contains(id) => id.to_string(),
            1 => ids.into_iter().next().unwrap(),
            matches => {
                return Err(StorageError::AmbiguousId {
                    prefix: id.to_string(),
                    matches,
                })
            }
        };
        let live = self.live_in_sync(&full).await?;
        let Some((_, memory)) = live.into_iter().find(|(id, _)| *id == full) else {
            return Ok(DeleteTarget::Here(full));
        };
        if self.has_file(&full).await? {
            return Ok(DeleteTarget::Here(full));
        }
        Ok(DeleteTarget::Absent { id: full, memory })
    }

    /// Whether `id` is live in the attached op log.
    pub(super) async fn is_live_in_sync(&self, id: &str) -> Result<bool> {
        Ok(self
            .live_in_sync(id)
            .await?
            .iter()
            .any(|(live, _)| live == id))
    }

    /// The memories git took out of this checkout that are still live in
    /// sync, by id. Empty when sync is off. Writes nothing.
    pub async fn absent_memories(&self) -> Result<Vec<AbsentMemory>> {
        let Some(sync) = self.sync.clone() else {
            return Ok(Vec::new());
        };
        let dir = self.project_dir.clone();
        let project = self.project_id.clone();
        tokio::task::spawn_blocking(move || sync.absent_memories(&dir, &project))
            .await
            .map_err(|e| StorageError::Validation(format!("op log: {e}")))?
    }

    /// The memories of the op log that are live and whose id starts with
    /// `prefix`. An id no file can carry is left out, as in the scan.
    async fn live_in_sync(&self, prefix: &str) -> Result<Vec<(String, Option<Box<Memory>>)>> {
        let Some(sync) = self.sync.clone() else {
            return Ok(Vec::new());
        };
        let prefix = prefix.to_string();
        tokio::task::spawn_blocking(move || {
            sync.with_fold(|cache| {
                let state = cache.state();
                Ok(state
                    .live()
                    .map(|(id, _)| id)
                    .filter(|id| id.starts_with(&prefix))
                    .filter(|id| engram_types::sync::is_path_safe_id(id))
                    .map(|id| {
                        let m = crate::oplog::convert::materialize(state, id).ok();
                        (id.clone(), m.map(Box::new))
                    })
                    .collect())
            })
        })
        .await
        .map_err(|e| StorageError::Validation(format!("op log fold: {e}")))?
    }

    /// Whether this checkout has a file of memory `id`.
    async fn has_file(&self, id: &str) -> Result<bool> {
        let dir = self.project_dir.clone();
        let project = self.project_id.clone();
        let here = tokio::task::spawn_blocking(move || ids_with_a_file(&dir, &project))
            .await
            .map_err(|e| StorageError::Validation(format!("memory files: {e}")))??;
        Ok(here.contains(id))
    }
}

/// The ids that have a memory file in this checkout, shared or personal, by
/// their names. Blocking.
pub(super) fn ids_with_a_file(project_dir: &Path, project_id: &str) -> Result<HashSet<String>> {
    let mut ids = HashSet::new();
    for dir in [
        paths::memories_dir(project_dir),
        paths::personal_memories_dir(project_id)?,
    ] {
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e.into()),
        };
        for entry in entries {
            let path = entry?.path();
            if path.extension().is_some_and(|e| e == "md") {
                ids.extend(stem_id(&path).map(str::to_string));
            }
        }
    }
    Ok(ids)
}
