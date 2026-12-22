//! Delete memory operation.

use crate::storage::store::DeleteTarget;
use crate::storage::MemoryStore;
use anyhow::Result;

/// Delete a memory by ID (or unique prefix).
///
/// Records a `deleted` usage event from `surface`. The full id is resolved
/// before the delete, since afterwards nothing resolves it.
pub async fn delete_memory(
    store: &MemoryStore,
    id: &str,
    surface: super::usage::Surface,
) -> Result<bool> {
    let recording = super::usage::usage_enabled(store).await;
    // What the memory supersedes, read before it is gone: deleting the
    // superseding memory must reopen those targets the way `update` and
    // `unlink` do, or they stay invalidated (hidden from every default
    // query) naming a memory that no longer exists, and gc purges them once
    // `invalidated_retention_days` pass.
    let target = store.resolve_for_delete(id).await?;
    let full = target.id().to_string();
    let memory = match target {
        DeleteTarget::Here(full) => store.get(&full).await.ok(),
        // Live in sync, with no file here (a checkout took it away).
        DeleteTarget::Absent { memory, .. } => memory.map(|m| *m),
    };
    let mut targets = memory.map(|m| m.supersedes).unwrap_or_default();
    let synced = store.synced_memory(&full).await?;
    for target in synced.into_iter().flat_map(|s| s.memory.supersedes) {
        if !targets.contains(&target) {
            targets.push(target);
        }
    }
    // Asked of sync first: the file here can be a branch's version that
    // nothing supersedes, or missing.
    let mut named = Vec::with_capacity(targets.len());
    for target in &targets {
        let by = match store.synced_memory(target).await? {
            Some(s) => s.memory.superseded_by,
            None => store.get(target).await.ok().and_then(|t| t.superseded_by),
        };
        named.push(by.as_deref() == Some(full.as_str()));
    }
    store.delete(&full).await?;
    for (target, named) in targets.iter().zip(named) {
        match super::links::release_from_deleted(store, &full, target, named).await {
            Ok(_) => {}
            // A target that is already gone has nothing to reopen.
            Err(e) if store.get(target).await.is_err() => {
                tracing::debug!("supersession target {target} of deleted {full}: {e}");
            }
            Err(e) => tracing::warn!(
                "deleted {full}, but could not reopen {target}, which it superseded: {e} \
                 (run `engramdb update {target} --clear-invalidated`)"
            ),
        }
    }
    if recording {
        super::usage::record_resolved(
            store,
            &full,
            super::usage::UsageKind::Deleted,
            surface,
            None,
        );
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::InMemoryRegistry;
    use crate::types::{Memory, MemoryType, Provenance};
    use tempfile::TempDir;

    #[tokio::test]
    async fn delete_memory_propagates_not_found() {
        let tmp = TempDir::new().unwrap();
        let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
            .await
            .unwrap();

        let result = delete_memory(&store, "does-not-exist", crate::ops::Surface::Cli).await;
        assert!(result.is_err(), "deleting unknown id must error");
    }

    #[tokio::test]
    async fn delete_memory_removes_existing() {
        let tmp = TempDir::new().unwrap();
        let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
            .await
            .unwrap();

        let mem = Memory::new(MemoryType::Decision, "S", "C", Provenance::human());
        let id = mem.id.clone();
        store.create(&mem).await.unwrap();

        assert!(delete_memory(&store, &id, crate::ops::Surface::Cli)
            .await
            .unwrap());
        assert!(store.get(&id).await.is_err());
    }

    /// OR-5: deleting a superseding memory reopens what it superseded,
    /// unless another live memory still supersedes it.
    #[tokio::test]
    async fn deleting_a_superseding_memory_reopens_its_targets() {
        let tmp = TempDir::new().unwrap();
        let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        let old = Memory::new(MemoryType::Decision, "old", "C", Provenance::human());
        let kept = Memory::new(MemoryType::Decision, "kept", "C", Provenance::human());
        let (old_id, kept_id) = (old.id.clone(), kept.id.clone());
        store.create(&old).await.unwrap();
        store.create(&kept).await.unwrap();

        let summary = |s: &str, targets: Vec<String>| crate::ops::CreateParams {
            type_: MemoryType::Decision,
            content: s.to_string(),
            summary: s.to_string(),
            title: None,
            physical: vec![],
            logical: vec![],
            tags: vec![],
            criticality: 0.5,
            confidence: 0.8,
            details: None,
            visibility: crate::types::Visibility::Shared,
            provenance: Provenance::human(),
            supersedes: targets,
            audience: None,
            epistemic: None,
            premise: None,
            invalidated_by: vec![],
            origin_task: None,
            generality: None,
            valid_from: None,
            decay_strategy: None,
            decay_half_life: None,
            decay_ttl: None,
            decay_floor: None,
            title_strategy: crate::title::TitleStrategy::None,
            embed_async: false,
        };
        let new = crate::ops::create_memory(
            &store,
            summary("new", vec![old_id.clone(), kept_id.clone()]),
            None,
            crate::ops::Surface::Cli,
        )
        .await
        .unwrap();
        let other = crate::ops::create_memory(
            &store,
            summary("other", vec![kept_id.clone()]),
            None,
            crate::ops::Surface::Cli,
        )
        .await
        .unwrap();
        assert!(store.get(&old_id).await.unwrap().is_invalidated());
        assert!(store.get(&kept_id).await.unwrap().is_invalidated());

        delete_memory(&store, &new.id, crate::ops::Surface::Cli)
            .await
            .unwrap();
        let old = store.get(&old_id).await.unwrap();
        assert!(!old.is_invalidated(), "the target was left invalidated");
        assert_eq!(old.superseded_by, None);
        let kept = store.get(&kept_id).await.unwrap();
        assert!(kept.is_invalidated(), "another memory still supersedes it");
        assert_eq!(kept.superseded_by.as_deref(), Some(other.id.as_str()));
    }
}
