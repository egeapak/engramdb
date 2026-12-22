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
    let full = delete_memory_unrecorded(store, id).await?;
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

/// The delete every front end goes through (`resolve`'s delete too): removes
/// the memory, then settles what it superseded. Returns the full id.
pub(super) async fn delete_memory_unrecorded(store: &MemoryStore, id: &str) -> Result<String> {
    // What the memory supersedes, read before it is gone: a deleted
    // superseder must not leave its targets naming a memory that no longer
    // exists (hidden from every default query, and purged by gc once
    // `invalidated_retention_days` pass). A file that does not parse is
    // deleted all the same; its edge rows still say what it superseded.
    //
    // Declared: the delete and the writes to its targets are separate writes.
    // A crash between them, or two memories of one chain deleted at the same
    // moment, can leave a target closed; nothing is lost, and
    // `update <id> --clear-invalidated` reopens it.
    let target = store.resolve_for_delete(id).await?;
    let full = target.id().to_string();
    let memory = match target {
        DeleteTarget::Here(full) => store.get(&full).await.ok(),
        // Live in sync, with no file here (a checkout took it away).
        DeleteTarget::Absent { memory, .. } => memory.map(|m| *m),
    };
    let synced = store.synced_memory(&full).await?;
    let (mut targets, heir) = match memory {
        Some(memory) => {
            // A branch's version does not say what the other devices have.
            let current = synced.as_ref().filter(|s| s.baselined);
            let current = current.map_or(&memory, |s| &s.memory);
            let heir = super::links::heir_of(store, current).await;
            (memory.supersedes, heir)
        }
        None => {
            let (targets, heir) = super::links::superseded_by_rows(store, &full)
                .await
                .unwrap_or_else(|e| {
                    tracing::warn!(
                        "the file of {full} does not parse and its edges cannot be read ({e:#}): \
                         a memory it superseded stays closed (reopen one with `engramdb update \
                         <id> --clear-invalidated`)"
                    );
                    (Vec::new(), super::links::Heir::StayClosed)
                });
            (targets, heir)
        }
    };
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
        match super::links::release_from_deleted(store, &full, target, &heir, named).await {
            Ok(_) => {}
            // A target that is already gone has nothing to reopen.
            Err(e) if store.get(target).await.is_err() => {
                tracing::debug!("supersession target {target} of deleted {full}: {e}");
            }
            Err(e) => tracing::warn!(
                "deleted {full}, but could not update {target}, which it superseded: {e} \
                     (if {target} is current again, run `engramdb update {target} \
                     --clear-invalidated`)"
            ),
        }
    }
    Ok(full)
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

    /// A store with `chain` memories, each superseding the one before.
    async fn chain(names: &[&str]) -> (TempDir, MemoryStore) {
        let tmp = TempDir::new().unwrap();
        let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        for (i, name) in names.iter().enumerate() {
            let mut m = Memory::new(MemoryType::Decision, *name, "C", Provenance::human());
            m.id = (*name).into();
            store.create(&m).await.unwrap();
            if i > 0 {
                supersede(&store, name, names[i - 1]).await;
            }
        }
        (tmp, store)
    }

    async fn supersede(store: &MemoryStore, by: &str, target: &str) {
        crate::ops::update_memory(
            store,
            by,
            crate::ops::UpdateParams {
                supersedes: Some(vec![target.into()]),
                ..Default::default()
            },
            None,
            crate::ops::Surface::Cli,
        )
        .await
        .unwrap();
    }

    async fn delete(store: &MemoryStore, id: &str) {
        delete_memory(store, id, crate::ops::Surface::Cli)
            .await
            .unwrap();
    }

    /// (closed, superseded by)
    async fn state(store: &MemoryStore, id: &str) -> (bool, Option<String>) {
        let m = store.get(id).await.unwrap();
        (m.is_invalidated(), m.superseded_by)
    }

    /// Deleting the current end of a chain reopens only what it replaced.
    #[tokio::test]
    async fn deleting_the_head_of_a_chain_reopens_one_step() {
        let (_t, store) = chain(&["a-1", "b-1", "c-1"]).await;
        delete(&store, "c-1").await;
        assert_eq!(state(&store, "b-1").await, (false, None));
        assert_eq!(state(&store, "a-1").await, (true, Some("b-1".into())));
    }

    /// Deleting the middle of a chain never brings the oldest one back beside
    /// the current one: the current one takes it over, and gives it back when
    /// it is deleted in turn.
    #[tokio::test]
    async fn deleting_the_middle_of_a_chain_hands_its_target_to_the_successor() {
        let (_t, store) = chain(&["a-1", "b-1", "c-1"]).await;
        delete(&store, "b-1").await;
        assert_eq!(state(&store, "a-1").await, (true, Some("c-1".into())));
        assert!(store
            .get("c-1")
            .await
            .unwrap()
            .supersedes
            .contains(&"a-1".to_string()));

        delete(&store, "c-1").await;
        assert_eq!(state(&store, "a-1").await, (false, None));
    }

    /// A superseder that was itself invalidated, with nothing in its place,
    /// says nothing about whether the older memory is true.
    #[tokio::test]
    async fn deleting_an_invalidated_superseder_reopens_nothing() {
        let (_t, store) = chain(&["a-1", "b-1"]).await;
        store
            .invalidate_with("b-1", None, chrono::Utc::now())
            .await
            .unwrap();
        delete(&store, "b-1").await;
        assert_eq!(state(&store, "a-1").await, (true, None));
    }

    /// The personal-id rule holds for the handed-over edge too: a personal
    /// successor is not written into a shared file.
    #[tokio::test]
    async fn a_personal_successor_never_takes_over_a_shared_target() {
        let (_t, store) = chain(&["a-1", "b-1"]).await;
        let mut c = Memory::new(MemoryType::Decision, "c-1", "C", Provenance::human());
        c.id = "c-1".into();
        c.visibility = crate::types::Visibility::Personal;
        store.create(&c).await.unwrap();
        // Written past the front ends' check, as a hand edit could.
        store
            .invalidate_with("b-1", Some("c-1".into()), chrono::Utc::now())
            .await
            .unwrap();
        delete(&store, "b-1").await;
        assert_eq!(state(&store, "a-1").await, (true, None));
        assert!(store.get("c-1").await.unwrap().supersedes.is_empty());
    }

    /// A superseder whose file no longer parses still gives its target back.
    #[tokio::test]
    async fn deleting_an_unparseable_superseder_reopens_its_target() {
        let (tmp, store) = chain(&["a-1", "b-1"]).await;
        break_file(&tmp, &store, "b-1").await;
        delete(&store, "b-1").await;
        assert_eq!(state(&store, "a-1").await, (false, None));
    }

    /// The memory was replaced after its file broke, so its own edge rows
    /// still call it current: its replacement takes the target over.
    #[tokio::test]
    async fn deleting_an_unparseable_memory_replaced_since_hands_its_target_over() {
        let (tmp, store) = chain(&["a-1", "b-1"]).await;
        break_file(&tmp, &store, "b-1").await;
        let mut c = Memory::new(MemoryType::Decision, "c-1", "C", Provenance::human());
        c.id = "c-1".into();
        c.supersedes = vec!["b-1".into()];
        store.create(&c).await.unwrap();
        delete(&store, "b-1").await;
        assert_eq!(state(&store, "a-1").await, (true, Some("c-1".into())));
    }

    async fn break_file(tmp: &TempDir, store: &MemoryStore, id: &str) {
        let dir = tmp.path().join(".engramdb/memories");
        let file = crate::storage::paths::find_memory_in_dir(&dir, id)
            .await
            .unwrap();
        let text = std::fs::read_to_string(&file).unwrap();
        let broken = text.replace("<!-- engramdb", "<!-- engramdb\n<<<<<<< HEAD");
        assert_ne!(text, broken);
        std::fs::write(&file, broken).unwrap();
        assert!(store.get(id).await.is_err(), "the file does not parse");
    }

    /// `resolve`'s delete is the same delete.
    #[tokio::test]
    async fn resolving_with_delete_reopens_what_the_memory_superseded() {
        let (_t, store) = chain(&["a-1", "b-1"]).await;
        crate::ops::resolve_memory(
            &store,
            crate::ops::ResolveParams {
                id: "b-1".into(),
                action: crate::ops::ResolveAction::Delete,
                updated_content: None,
                updated_summary: None,
                superseded_by: None,
                embed_async: false,
            },
            None,
            crate::ops::Surface::Cli,
        )
        .await
        .unwrap();
        assert_eq!(state(&store, "a-1").await, (false, None));
    }
}
