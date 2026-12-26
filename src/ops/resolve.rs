//! Resolve challenged or needs-review memories.

use super::UpdateParams;
use crate::retrieval::engine::RetrievalEngine;
use crate::storage::MemoryStore;
use crate::types::{MemoryUpdate, Status};
use anyhow::Result;
use chrono::Utc;

/// Action to take when resolving a memory.
pub enum ResolveAction {
    Keep,
    Update,
    Delete,
    /// Close the memory's validity window (§2.4): it *was* true but no
    /// longer is. Preferred over `Delete` — history is kept on disk and
    /// queryable via `include_invalidated`.
    Invalidate,
}

/// Parameters for resolving a memory.
pub struct ResolveParams {
    pub id: String,
    pub action: ResolveAction,
    pub updated_content: Option<String>,
    pub updated_summary: Option<String>,
    /// For `Invalidate`: optional id of the memory that superseded this one
    /// (the ADR-style reverse link). `None` = closed without a successor.
    pub superseded_by: Option<String>,
    /// For `Update`: re-embed in the background (see
    /// [`UpdateParams::embed_async`]).
    pub embed_async: bool,
}

/// Result of a resolve operation.
pub struct ResolveResult {
    pub resolved: bool,
    pub action: String,
}

/// Resolve a challenged or needs-review memory.
///
/// - Keep: Set status to Active, clear challenges, set verified_at to now
/// - Update: Same as keep, plus update content/summary through the ordinary
///   update, which re-embeds the memory with `engine`
/// - Delete: Remove the memory entirely, through the ordinary delete, which
///   settles what it superseded
///
/// Records a `resolved` usage event from `surface` (`related_id` = the
/// successor of an invalidation), plus `deleted` for the delete action.
pub async fn resolve_memory(
    store: &MemoryStore,
    params: ResolveParams,
    engine: Option<&RetrievalEngine>,
    surface: super::usage::Surface,
) -> Result<ResolveResult> {
    use super::usage::UsageKind;
    let recording = super::usage::usage_enabled(store).await;
    let full = if recording {
        store.resolve_id(&params.id).await.ok()
    } else {
        None
    };
    let related = params.superseded_by.clone();
    let deleting = matches!(params.action, ResolveAction::Delete);
    let result = resolve_memory_unrecorded(store, params, engine).await?;
    if let Some(full) = full {
        super::usage::record_resolved(
            store,
            &full,
            UsageKind::Resolved,
            surface,
            related.as_deref(),
        );
        if deleting {
            super::usage::record_resolved(store, &full, UsageKind::Deleted, surface, None);
        }
    }
    Ok(result)
}

async fn resolve_memory_unrecorded(
    store: &MemoryStore,
    params: ResolveParams,
    engine: Option<&RetrievalEngine>,
) -> Result<ResolveResult> {
    match params.action {
        ResolveAction::Keep => {
            // Atomic update: set status, clear challenges, set verified_at
            let mut update = MemoryUpdate::new();
            update.status = Some(Status::Active);
            update.challenges = Some(vec![]);
            update.verified_at = Some(Utc::now());
            store.update(&params.id, update).await?;

            Ok(ResolveResult {
                resolved: true,
                action: "keep".to_string(),
            })
        }
        ResolveAction::Update => {
            // With neither text, this would be a `keep`: the challenges
            // cleared and nothing corrected.
            if params.updated_content.is_none() && params.updated_summary.is_none() {
                anyhow::bail!(
                    "resolve with action `update` needs the new content or the new summary; to \
                     clear the challenges and change nothing, use `keep`"
                );
            }
            // The ordinary update, so its rules (summary, handoff text) and
            // its re-embed apply here too. One write: the text, the status
            // and the cleared challenges land together.
            super::update::update_and_settle(
                store,
                &params.id,
                UpdateParams {
                    content: params.updated_content,
                    summary: params.updated_summary,
                    status: Some(Status::Active),
                    embed_async: params.embed_async,
                    ..Default::default()
                },
                engine,
            )
            .await?;

            Ok(ResolveResult {
                resolved: true,
                action: "update".to_string(),
            })
        }
        ResolveAction::Delete => {
            super::delete::delete_memory_unrecorded(store, &params.id).await?;
            Ok(ResolveResult {
                resolved: true,
                action: "delete".to_string(),
            })
        }
        ResolveAction::Invalidate => {
            // `superseded_by` is an edge (mirrored as a `supersedes` row), so
            // it obeys the personal-id rule like every other one: a shared,
            // committed file must not name a personal successor. A successor
            // that resolves is recorded by its full id; one that does not is
            // kept as given (dangling is legal).
            let superseded_by = match params.superseded_by {
                Some(succ) => {
                    let succ = match store.resolve_id(&succ).await {
                        Ok(full) => full,
                        Err(crate::storage::StorageError::NotFound(_)) => succ,
                        Err(e) => return Err(e.into()),
                    };
                    let holder = store.get(&params.id).await?;
                    // Both sides are full ids here (the holder from its file,
                    // the successor resolved above).
                    if succ == holder.id {
                        anyhow::bail!("a memory cannot supersede itself");
                    }
                    super::links::check_privacy(
                        store,
                        Some(&holder.id),
                        holder.visibility,
                        std::slice::from_ref(&succ),
                        &[],
                        false,
                    )
                    .await?;
                    super::links::check_supersedes_cycle(
                        store,
                        &succ,
                        std::slice::from_ref(&holder.id),
                    )
                    .await?;
                    Some(succ)
                }
                None => None,
            };
            store
                .invalidate_with(&params.id, superseded_by, Utc::now())
                .await?;
            Ok(ResolveResult {
                resolved: true,
                action: "invalidate".to_string(),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::InMemoryRegistry;
    use crate::types::{Challenge, Memory, MemoryType, Provenance, Status};
    use tempfile::TempDir;

    #[tokio::test]
    async fn resolve_invalidate_refuses_its_own_id() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();
        let memory = Memory::new(MemoryType::Decision, "Self", "content", Provenance::human());
        let id = memory.id.clone();
        store.create(&memory).await.unwrap();

        for succ in [id.clone(), id[..8].to_string()] {
            let err = resolve_memory(
                &store,
                ResolveParams {
                    id: id[..8].to_string(),
                    action: ResolveAction::Invalidate,
                    updated_content: None,
                    updated_summary: None,
                    superseded_by: Some(succ),
                    embed_async: false,
                },
                None,
                crate::ops::Surface::Cli,
            )
            .await
            .err()
            .expect("self-supersession must be refused")
            .to_string();
            assert!(err.contains("cannot supersede itself"), "{err}");
        }
        let m = store.get(&id).await.unwrap();
        assert!(m.invalidated_at.is_none());
        assert!(m.superseded_by.is_none());
    }

    #[tokio::test]
    async fn test_resolve_keep() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        // Create a challenged memory
        let mut memory = Memory::new(
            MemoryType::Decision,
            "Test memory",
            "Test content",
            Provenance::human(),
        );
        memory.status = Status::Challenged;
        memory.add_challenge(Challenge::new("Test challenge"));

        let id = memory.id.clone();
        store.create(&memory).await.unwrap();

        // Resolve with Keep
        let result = resolve_memory(
            &store,
            ResolveParams {
                id: id.clone(),
                action: ResolveAction::Keep,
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

        assert_eq!(result.action, "keep");
        assert!(result.resolved);

        // Verify memory was updated
        let updated = store.get(&id).await.unwrap();
        assert_eq!(updated.status, Status::Active);
        assert!(updated.challenges.is_empty());
        assert!(updated.verified_at.is_some());
    }

    #[tokio::test]
    async fn test_resolve_update() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        // Create a challenged memory
        let mut memory = Memory::new(
            MemoryType::Decision,
            "Test memory",
            "Test content",
            Provenance::human(),
        );
        memory.status = Status::Challenged;
        memory.add_challenge(Challenge::new("Test challenge"));

        let id = memory.id.clone();
        store.create(&memory).await.unwrap();

        // Resolve with Update
        let result = resolve_memory(
            &store,
            ResolveParams {
                id: id.clone(),
                action: ResolveAction::Update,
                updated_content: Some("Updated content".to_string()),
                updated_summary: Some("Updated summary".to_string()),
                superseded_by: None,
                embed_async: false,
            },
            None,
            crate::ops::Surface::Cli,
        )
        .await
        .unwrap();

        assert_eq!(result.action, "update");
        assert!(result.resolved);

        // Verify memory was updated
        let updated = store.get(&id).await.unwrap();
        assert_eq!(updated.status, Status::Active);
        assert!(updated.challenges.is_empty());
        assert!(updated.verified_at.is_some());
        assert_eq!(updated.content, "Updated content");
        assert_eq!(updated.summary, "Updated summary");
    }

    #[tokio::test]
    async fn test_resolve_delete() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        // Create a memory
        let memory = Memory::new(
            MemoryType::Decision,
            "Test memory",
            "Test content",
            Provenance::human(),
        );

        let id = memory.id.clone();
        store.create(&memory).await.unwrap();

        // Resolve with Delete
        let result = resolve_memory(
            &store,
            ResolveParams {
                id: id.clone(),
                action: ResolveAction::Delete,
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

        assert_eq!(result.action, "delete");
        assert!(result.resolved);

        // Verify memory was deleted
        assert!(store.get(&id).await.is_err());
    }

    #[tokio::test]
    async fn test_resolve_keep_from_needs_review_status() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let mut memory = Memory::new(
            MemoryType::Decision,
            "Needs review memory",
            "Content under review",
            Provenance::human(),
        );
        memory.status = Status::NeedsReview;
        memory.add_challenge(Challenge::new("Flagged for review"));

        let id = memory.id.clone();
        store.create(&memory).await.unwrap();

        let result = resolve_memory(
            &store,
            ResolveParams {
                id: id.clone(),
                action: ResolveAction::Keep,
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

        assert!(result.resolved);
        let updated = store.get(&id).await.unwrap();
        assert_eq!(updated.status, Status::Active);
        assert!(updated.verified_at.is_some());
        assert!(updated.challenges.is_empty());
    }

    #[tokio::test]
    async fn test_resolve_update_only_content_preserves_summary() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let mut memory = Memory::new(
            MemoryType::Decision,
            "Original summary",
            "Original content",
            Provenance::human(),
        );
        memory.status = Status::Challenged;
        memory.add_challenge(Challenge::new("Challenge"));

        let id = memory.id.clone();
        store.create(&memory).await.unwrap();

        resolve_memory(
            &store,
            ResolveParams {
                id: id.clone(),
                action: ResolveAction::Update,
                updated_content: Some("New content only".to_string()),
                updated_summary: None,
                superseded_by: None,
                embed_async: false,
            },
            None,
            crate::ops::Surface::Cli,
        )
        .await
        .unwrap();

        let updated = store.get(&id).await.unwrap();
        assert_eq!(updated.summary, "Original summary");
        assert_eq!(updated.content, "New content only");
    }

    #[tokio::test]
    async fn test_resolve_update_only_summary_preserves_content() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let mut memory = Memory::new(
            MemoryType::Decision,
            "Original summary",
            "Original content",
            Provenance::human(),
        );
        memory.status = Status::Challenged;
        memory.add_challenge(Challenge::new("Challenge"));

        let id = memory.id.clone();
        store.create(&memory).await.unwrap();

        resolve_memory(
            &store,
            ResolveParams {
                id: id.clone(),
                action: ResolveAction::Update,
                updated_content: None,
                updated_summary: Some("New summary only".to_string()),
                superseded_by: None,
                embed_async: false,
            },
            None,
            crate::ops::Surface::Cli,
        )
        .await
        .unwrap();

        let updated = store.get(&id).await.unwrap();
        assert_eq!(updated.summary, "New summary only");
        assert_eq!(updated.content, "Original content");
    }

    #[tokio::test]
    async fn test_resolve_keep_clears_multiple_challenges() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let mut memory = Memory::new(
            MemoryType::Decision,
            "Multi-challenged",
            "Content",
            Provenance::human(),
        );
        memory.add_challenge(Challenge::new("Challenge 1"));
        memory.add_challenge(Challenge::new("Challenge 2"));
        memory.add_challenge(Challenge::new("Challenge 3"));
        assert_eq!(memory.challenges.len(), 3);

        let id = memory.id.clone();
        store.create(&memory).await.unwrap();

        resolve_memory(
            &store,
            ResolveParams {
                id: id.clone(),
                action: ResolveAction::Keep,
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

        let updated = store.get(&id).await.unwrap();
        assert!(updated.challenges.is_empty());
        assert_eq!(updated.status, Status::Active);
    }

    #[tokio::test]
    async fn test_resolve_keep_preserves_other_fields() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let mut memory = Memory::new(
            MemoryType::Hazard,
            "Important hazard",
            "Hazard content",
            Provenance::human(),
        );
        memory.status = Status::Challenged;
        memory.tags = vec!["safety".to_string(), "critical".to_string()];
        memory.logical = vec!["app.core".to_string()];
        memory.criticality = 0.9;
        memory.physical = vec!["/src/main.rs".to_string()];
        memory.add_challenge(Challenge::new("Test challenge"));

        let id = memory.id.clone();
        store.create(&memory).await.unwrap();

        resolve_memory(
            &store,
            ResolveParams {
                id: id.clone(),
                action: ResolveAction::Keep,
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

        let updated = store.get(&id).await.unwrap();
        assert_eq!(updated.type_, MemoryType::Hazard);
        assert_eq!(
            updated.tags,
            vec!["safety".to_string(), "critical".to_string()]
        );
        assert_eq!(updated.logical, vec!["app.core".to_string()]);
        assert_eq!(updated.criticality, 0.9);
        assert_eq!(updated.physical, vec!["/src/main.rs".to_string()]);
    }

    #[tokio::test]
    async fn test_resolve_keep_nonexistent_id_returns_error() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let result = resolve_memory(
            &store,
            ResolveParams {
                id: "nonexistent-id".to_string(),
                action: ResolveAction::Keep,
                updated_content: None,
                updated_summary: None,
                superseded_by: None,
                embed_async: false,
            },
            None,
            crate::ops::Surface::Cli,
        )
        .await;

        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_resolve_update_nonexistent_id_returns_error() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let result = resolve_memory(
            &store,
            ResolveParams {
                id: "nonexistent-id".to_string(),
                action: ResolveAction::Update,
                updated_content: Some("New content".to_string()),
                updated_summary: Some("New summary".to_string()),
                superseded_by: None,
                embed_async: false,
            },
            None,
            crate::ops::Surface::Cli,
        )
        .await;

        assert!(result.is_err());
    }

    /// `--superseded-by` names an edge: a shared (committed) memory cannot
    /// record a personal successor, and a successor prefix is stored as the
    /// full id.
    #[tokio::test]
    async fn invalidate_superseded_by_obeys_the_personal_id_rule() {
        let temp_dir = TempDir::new().unwrap();
        let store = MemoryStore::init(temp_dir.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        let mk = |summary: &str, vis: crate::types::Visibility| {
            let mut m = Memory::new(MemoryType::Decision, summary, "c", Provenance::human());
            m.visibility = vis;
            m
        };
        let shared = store
            .create(&mk("shared", crate::types::Visibility::Shared))
            .await
            .unwrap();
        let personal = store
            .create(&mk("personal", crate::types::Visibility::Personal))
            .await
            .unwrap();
        let successor = store
            .create(&mk("successor", crate::types::Visibility::Shared))
            .await
            .unwrap();
        let invalidate = |id: &str, by: &str| ResolveParams {
            id: id.to_string(),
            action: ResolveAction::Invalidate,
            updated_content: None,
            updated_summary: None,
            superseded_by: Some(by.to_string()),
            embed_async: false,
        };
        let err = resolve_memory(
            &store,
            invalidate(&shared, &personal),
            None,
            crate::ops::Surface::Cli,
        )
        .await
        .err()
        .unwrap();
        assert!(
            err.downcast_ref::<crate::ops::links::LinkRefused>()
                .is_some(),
            "{err:#}"
        );
        let m = store.get(&shared).await.unwrap();
        assert!(!m.is_invalidated() && m.superseded_by.is_none());

        resolve_memory(
            &store,
            invalidate(&shared, &successor[..24]),
            None,
            crate::ops::Surface::Cli,
        )
        .await
        .unwrap();
        let m = store.get(&shared).await.unwrap();
        assert!(m.is_invalidated());
        assert_eq!(m.superseded_by.as_deref(), Some(successor.as_str()));
    }

    fn update_params(id: &str, content: Option<&str>, summary: Option<&str>) -> ResolveParams {
        ResolveParams {
            id: id.into(),
            action: ResolveAction::Update,
            updated_content: content.map(Into::into),
            updated_summary: summary.map(Into::into),
            superseded_by: None,
            embed_async: false,
        }
    }

    /// A corrected memory is embedded from its new text: with the old
    /// vectors, a semantic search keeps finding it by what was wrong.
    #[tokio::test]
    async fn resolving_with_update_re_embeds_the_memory() {
        let tmp = TempDir::new().unwrap();
        let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        let engine = RetrievalEngine::new(store.clone(), Default::default())
            .with_embedding_provider(std::sync::Arc::new(
                crate::ops::provider_cache::test_support::Embedding384,
            ));
        let mut m = Memory::new(MemoryType::Decision, "old", "old text", Provenance::human());
        m.id = "m-1".into();
        store.create(&m).await.unwrap();
        engine.embed_memory(&m).await.unwrap();
        let before = store.embed_digests().await.unwrap()["m-1"].clone();
        assert!(before.is_some());

        resolve_memory(
            &store,
            update_params("m-1", Some("new text"), None),
            Some(&engine),
            crate::ops::Surface::Cli,
        )
        .await
        .unwrap();
        let after = store.embed_digests().await.unwrap()["m-1"].clone();
        assert!(after.is_some());
        assert_ne!(after, before, "the vectors are the old text's");
    }

    /// The rules of the ordinary update hold: a summary with a line break is
    /// refused, and nothing is written.
    #[tokio::test]
    async fn resolving_with_update_validates_like_an_update() {
        let tmp = TempDir::new().unwrap();
        let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        let mut m = Memory::new(MemoryType::Decision, "old", "text", Provenance::human());
        m.id = "m-1".into();
        m.status = Status::Challenged;
        m.add_challenge(Challenge::new("wrong"));
        store.create(&m).await.unwrap();
        assert!(resolve_memory(
            &store,
            update_params("m-1", None, Some("two\nlines")),
            None,
            crate::ops::Surface::Cli,
        )
        .await
        .is_err());
        let m = store.get("m-1").await.unwrap();
        assert_eq!(m.summary, "old");
        assert_eq!(m.challenges.len(), 1);
    }
}
