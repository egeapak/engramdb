//! Update memory operation.

use crate::ops::parse_decay_strategy;
use crate::retrieval::engine::RetrievalEngine;
use crate::storage::MemoryStore;
use crate::types::{
    Decay, DecayStrategy, Epistemic, Generality, MemoryType, MemoryUpdate, Status, Validity,
    Visibility,
};
use anyhow::Result;
use chrono::{DateTime, Utc};

/// Parameters for updating a memory.
///
/// All fields are optional; only provided fields will be updated.
#[derive(Default)]
pub struct UpdateParams {
    pub type_: Option<MemoryType>,
    pub content: Option<String>,
    pub summary: Option<String>,
    pub title: Option<String>,
    pub physical: Option<Vec<String>>,
    pub logical: Option<Vec<String>>,
    pub tags: Option<Vec<String>>,
    pub tags_add: Option<Vec<String>>,
    pub tags_remove: Option<Vec<String>>,
    pub criticality: Option<f64>,
    pub confidence: Option<f64>,
    pub details: Option<String>,
    pub visibility: Option<Visibility>,
    pub status: Option<Status>,
    pub supersedes: Option<Vec<String>>,
    /// Per-memory audience for a group/global share. `None` ⇒ leave unchanged;
    /// `Some(list)` replaces it; `Some(empty)` clears it to whole-group
    /// visibility (see [`crate::types::MemoryUpdate::audience`]).
    pub audience: Option<Vec<String>>,
    /// Reclassify the memory's epistemic class.
    pub epistemic: Option<Epistemic>,
    /// Validity-condition edits, merged into the existing `valid_while`
    /// (fields not provided keep their current values).
    pub premise: Option<String>,
    pub invalidated_by: Option<Vec<String>>,
    pub origin_task: Option<String>,
    pub generality: Option<Generality>,
    /// Valid-time start (backdating).
    pub valid_from: Option<DateTime<Utc>>,
    /// Clear the whole `valid_while` condition.
    pub clear_validity: bool,
    /// Reopen a closed validity window (§2.4): clears `invalidated_at` and
    /// `superseded_by`.
    pub clear_invalidated: bool,
    pub decay_strategy: Option<String>,
    pub decay_half_life: Option<u64>,
    pub decay_ttl: Option<u64>,
    pub decay_floor: Option<f64>,
    /// When `true`, run re-embedding + contradiction detection in a background
    /// `tokio::spawn`ed task and return immediately. Errors in the background
    /// task are logged via `tracing` and never surface to the caller. Used by
    /// the MCP `update` tool so the agent isn't blocked on embedding inference.
    ///
    /// When `false` (default), re-embedding runs inline before the function
    /// returns; contradiction detection is not performed (matches the
    /// pre-async-flag CLI behavior).
    pub embed_async: bool,
}

/// Update an existing memory.
///
/// If `engine` is provided and has embeddings available, the memory is
/// re-embedded into the vector store after the update succeeds.
///
/// Records an `updated` usage event from `surface` (see [`super::usage`]).
pub async fn update_memory(
    store: &MemoryStore,
    id: &str,
    params: UpdateParams,
    engine: Option<&RetrievalEngine>,
    surface: super::usage::Surface,
) -> Result<bool> {
    let updated = update_memory_unrecorded(store, id, params, engine, false).await?;
    super::usage::record_write(store, id, super::usage::UsageKind::Updated, surface, None).await;
    Ok(updated)
}

/// [`update_memory`] for `resolve`: in the same write it clears the challenges
/// and marks the memory verified now. Records no usage event; `resolve`
/// records its own.
pub(super) async fn update_and_settle(
    store: &MemoryStore,
    id: &str,
    params: UpdateParams,
    engine: Option<&RetrievalEngine>,
) -> Result<bool> {
    update_memory_unrecorded(store, id, params, engine, true).await
}

async fn update_memory_unrecorded(
    store: &MemoryStore,
    id: &str,
    mut params: UpdateParams,
    engine: Option<&RetrievalEngine>,
    settle: bool,
) -> Result<bool> {
    // Validate score fields in the shared core so every front-end path is
    // covered (mirrors create_memory — see finding #3 there): a new caller
    // must not be able to persist NaN/out-of-range scores that skew ranking.
    if let Some(criticality) = params.criticality {
        super::validate_score(criticality, "criticality")?;
    }
    if let Some(confidence) = params.confidence {
        super::validate_score(confidence, "confidence")?;
    }
    if let Some(floor) = params.decay_floor {
        super::validate_score(floor, "decay_floor")?;
    }
    // Validate the summary exactly as create does — without this, update was
    // a back door for empty/oversized/multi-line summaries that create
    // rejects (and that downstream single-line rendering relies on). Use the
    // same configurable `[content].summary_max_chars` bound as create.
    if let Some(summary) = params.summary.as_deref() {
        let summary_max_chars = match engine {
            Some(engine) => engine.summary_max_chars(),
            None => {
                let config_path =
                    crate::storage::paths::project_dir(&store.project_dir).join("config.toml");
                crate::storage::config::load_config_or_default(&config_path)
                    .await
                    .content
                    .summary_max_chars
            }
        };
        super::validate_summary(summary, summary_max_chars)?;
    }

    // A handoff's type is fixed: no update makes a memory a handoff (only
    // `handoff save` creates one) or turns a handoff into another type (its
    // links and markers would then name a memory that is not a handoff).
    if let Some(t) = params.type_ {
        super::create::refuse_handoff_type(t)?;
        if store.get(id).await?.type_ == crate::types::MemoryType::Handoff {
            anyhow::bail!("a handoff's type cannot be changed");
        }
    }

    // A handoff's text follows the save rules on every write path, not only
    // `handoff save`: the required sections, the line limit and the Current
    // State section that load renders from the recorded values. A handoff
    // never supersedes anything either; it continues other handoffs.
    if params.content.is_some() || params.supersedes.is_some() {
        let current = store.get(id).await?;
        if current.type_ == crate::types::MemoryType::Handoff {
            if params.supersedes.is_some() {
                anyhow::bail!(
                    "a handoff cannot supersede memories; save a new handoff that continues it instead"
                );
            }
            if let Some(content) = params.content.take() {
                let config = crate::storage::config::load_config_or_default(
                    &store.project_dir.join(".engramdb").join("config.toml"),
                )
                .await;
                let content = super::handoff::sections::strip_current_state(&content);
                for warning in super::handoff::sections::check(&content, &config.handoff)? {
                    tracing::warn!("{warning}");
                }
                params.content = Some(content);
            }
        }
    }

    // Parse the decay strategy up front (it doesn't depend on the stored
    // memory) so invalid input fails before taking the write lock.
    let parsed_decay_strategy = match params.decay_strategy.as_deref() {
        Some(strategy_str) => Some(parse_decay_strategy(strategy_str)?),
        None => None,
    };
    // Out-of-range durations fail here too, before the lock, instead of
    // panicking inside `Duration::seconds`.
    let parsed_half_life = params
        .decay_half_life
        .map(|s| super::parsing::decay_seconds("decay_half_life", s))
        .transpose()?;
    let parsed_ttl = params
        .decay_ttl
        .map(|s| super::parsing::decay_seconds("decay_ttl", s))
        .transpose()?;
    let wants_decay_update = parsed_decay_strategy.is_some()
        || params.decay_half_life.is_some()
        || params.decay_ttl.is_some()
        || params.decay_floor.is_some();
    let embed_async = params.embed_async;

    // Scope hygiene (cross-repo correctness): a group/everyone(global) store is
    // shared across repos, so a repo-relative physical scope is meaningless (and
    // leaks a local path) there. `create_memory` strips it on write; `update`
    // MUST do the same or an update could reintroduce a physical scope the
    // create path forbade. When targeting a shared store, force any supplied
    // physical scope to empty (a `None` — "don't change" — is left untouched so
    // an unrelated field update doesn't rewrite scope).
    let strip_physical = store.is_group() || store.is_global();

    // A visibility or supersedes change can put a personal id into a
    // committed file (this one, a superseded target's, or — going shared →
    // personal — a file that already names this memory). Refused before any
    // write (`links::check_privacy`). Read outside the lock: the checks span
    // several files, which `update_with`'s one-file closure cannot.
    if params.visibility.is_some() || params.supersedes.is_some() {
        let current = store.get(id).await?;
        // New `supersedes` entries may be prefixes: resolve them (or fail the
        // call) before anything is written. Entries the memory already lists
        // are kept verbatim, so re-sending a list that names a since-deleted
        // target does not start failing.
        if let Some(requested) = params.supersedes.take() {
            params.supersedes = Some(
                super::resolve_supersedes(
                    store,
                    &requested,
                    Some(&current.id),
                    &current.supersedes,
                )
                .await?,
            );
        }
        if let Some(supersedes) = &params.supersedes {
            let added: Vec<String> = supersedes
                .iter()
                .filter(|s| !current.supersedes.contains(s))
                .cloned()
                .collect();
            super::links::check_supersedes_cycle(store, &current.id, &added).await?;
        }
        let visibility = params.visibility.unwrap_or(current.visibility);
        // A handoff shares its visibility with the handoffs it continues and
        // that continue it (both files name the other), so a chained one
        // keeps the visibility it was saved with.
        let chained = if current.type_ == crate::types::MemoryType::Handoff
            && visibility != current.visibility
        {
            let others: Vec<&String> = current
                .predecessors
                .iter()
                .chain(&current.successors)
                .collect();
            // Only live ones: gc removes old predecessors, and a chain whose
            // other ends are all gone names nothing any more.
            !store.batch_exists(&others).await?.is_empty()
                // A successor whose marker never reached this file (a crash
                // between the two writes) still names this handoff.
                || {
                    let rows = store
                        .list_filterable_of_type(crate::types::MemoryType::Handoff)
                        .await?;
                    let ids: Vec<&str> = rows
                        .iter()
                        .map(|r| r.id.as_str())
                        .filter(|r| *r != current.id)
                        .collect();
                    super::links::load_named(store, &ids)
                        .await?
                        .values()
                        .any(|h| h.predecessors.contains(&current.id))
                }
        } else {
            false
        };
        if chained {
            return Err(super::links::LinkRefused(format!(
                "refusing to make handoff {} {}: it is chained to other handoffs, \
                 which keep the visibility they were saved with",
                current.id,
                visibility.as_str()
            ))
            .into());
        }
        let supersedes = params
            .supersedes
            .clone()
            .unwrap_or_else(|| current.supersedes.clone());
        let named: Vec<String> = current
            .links
            .iter()
            .filter(|l| l.store.is_none())
            .map(|l| l.to.clone())
            .chain(supersedes.iter().cloned())
            .chain(current.superseded_by.iter().cloned())
            .chain(
                current
                    .valid_while
                    .iter()
                    .flat_map(|v| v.derived_from.iter().cloned()),
            )
            .collect();
        super::links::check_privacy(
            store,
            Some(&current.id),
            visibility,
            &named,
            &supersedes,
            current.visibility == Visibility::Shared && visibility == Visibility::Personal,
        )
        .await?;
    }

    // Keep a copy for the post-update supersession pass (§2.4 writer 1) —
    // the list itself is moved into the update closure below. Taken after
    // the ids were resolved above.
    let supersedes_for_close = params.supersedes.clone();

    // Merge the params into the memory atomically: `update_with` re-reads the
    // memory inside the per-project write lock, so two concurrent updates
    // cannot snapshot the same old state and silently erase each other's
    // changes (the old get-merge-update flow did exactly that).
    // The list the memory held under the lock, so targets the update drops
    // can be released after the write (finding 14).
    let mut previous_supersedes: Vec<String> = Vec::new();
    let previous_slot = &mut previous_supersedes;
    // The claim the memory made before: only a new one can contradict
    // something new.
    let mut previous_claim = (String::new(), String::new());
    let claim_slot = &mut previous_claim;
    let to = params.visibility;
    let mut refused: Option<anyhow::Error> = None;
    let refusal = &mut refused;
    let check = |current: crate::types::Memory| async move {
        let Some(to) = to else { return Ok(()) };
        if let Err(e) = super::links::check_visibility_change(store, &current, to).await {
            let text = format!("{e:#}");
            // Kept typed: a refusal is the caller's error, not the store's.
            *refusal = Some(e);
            anyhow::bail!(text);
        }
        Ok(())
    };
    let written = store
        .update_checked(id, check, move |memory| {
            *previous_slot = memory.supersedes.clone();
            *claim_slot = (memory.summary.clone(), memory.content.clone());
            // Apply direct field updates
            let mut update = MemoryUpdate::new();
            update.type_ = params.type_;
            update.content = params.content;
            update.summary = params.summary;
            update.title = params.title;
            update.details = params.details;
            update.physical = if strip_physical {
                params.physical.as_ref().map(|_| Vec::new())
            } else {
                params.physical
            };
            update.logical = params.logical;
            update.criticality = params.criticality;
            update.confidence = params.confidence;
            update.visibility = params.visibility;
            update.status = params.status;
            update.supersedes = params.supersedes;
            update.audience = params.audience;
            // Reclassifying `epistemic` deliberately does NOT touch decay:
            // update never changes decay unless the caller passes decay
            // fields explicitly (unlike create, which derives a class-default
            // curve). Pass --decay-* alongside --epistemic to re-curve.
            update.epistemic = params.epistemic;
            update.valid_from = params.valid_from;
            update.clear_invalidated = params.clear_invalidated;
            if settle {
                update.challenges = Some(vec![]);
                update.verified_at = Some(Utc::now());
            }

            // Validity edits: merge the provided fields into the existing
            // condition (or a fresh default), then let `apply_to`'s
            // empty-Validity normalization decide whether anything persists.
            // `clear_validity` wins over piecemeal edits in the same call.
            if params.clear_validity {
                update.valid_while = Some(Validity::default()); // all-empty ⇒ cleared
            } else if params.premise.is_some()
                || params.invalidated_by.is_some()
                || params.origin_task.is_some()
                || params.generality.is_some()
            {
                let mut validity = memory.valid_while.clone().unwrap_or_default();
                if let Some(premise) = params.premise {
                    validity.premise = Some(premise);
                }
                if let Some(invalidated_by) = params.invalidated_by {
                    validity.invalidated_by = invalidated_by;
                }
                if let Some(origin_task) = params.origin_task {
                    validity.origin_task = Some(origin_task);
                }
                if let Some(generality) = params.generality {
                    validity.generality = generality;
                }
                update.valid_while = Some(validity);
            }

            // Handle tags: full replacement first if provided
            if let Some(tags) = params.tags {
                update.tags = Some(tags);
            }

            // Handle decay config updates (merged against the locked state)
            if wants_decay_update {
                let existing_decay = memory.decay.clone();

                let strategy = parsed_decay_strategy.unwrap_or_else(|| {
                    // Keep existing strategy or default to None
                    existing_decay
                        .as_ref()
                        .map(|d| d.strategy.clone())
                        .unwrap_or(DecayStrategy::None)
                });

                let mut decay = Decay::new(strategy);

                // Merge numeric fields: prefer params, fall back to existing
                if let Some(half_life) = parsed_half_life {
                    decay.half_life = Some(half_life);
                } else if let Some(existing) = &existing_decay {
                    decay.half_life = existing.half_life;
                }

                if let Some(ttl) = parsed_ttl {
                    decay.ttl = Some(ttl);
                } else if let Some(existing) = &existing_decay {
                    decay.ttl = existing.ttl;
                }

                if let Some(floor) = params.decay_floor {
                    decay.floor = floor;
                } else if let Some(existing) = &existing_decay {
                    decay.floor = existing.floor;
                }

                update.decay = Some(decay);
            }

            // Apply the update to get the current state
            update.apply_to(memory);

            // Keep `expires_at` consistent with the merged TTL, mirroring
            // create (`expires_at = created_at + ttl`). Without this,
            // extending a TTL left the old (shorter) `expires_at` in place —
            // the memory kept vanishing from queries on the original
            // schedule — and adding a TTL to a memory created without one
            // never set `expires_at` at all. A merged decay without a TTL
            // clears `expires_at`: the decay config is authoritative for
            // expiry whenever a decay field is updated.
            if wants_decay_update {
                memory.expires_at = match memory.decay.as_ref().and_then(|d| d.ttl) {
                    Some(ttl) => Some(super::parsing::expiry_from(memory.created_at, ttl)?),
                    None => None,
                };
            }

            // Then handle tag additions (after replacement)
            if let Some(tags_to_add) = params.tags_add {
                memory.tags.extend(tags_to_add);
                // Deduplicate tags
                memory.tags.sort();
                memory.tags.dedup();
            }

            // Then handle tag removals
            if let Some(tags_to_remove) = params.tags_remove {
                memory.tags.retain(|tag| !tags_to_remove.contains(tag));
            }

            Ok(())
        })
        .await;
    let saved = match (refused, written) {
        (Some(e), _) => return Err(e),
        (None, written) => written?,
    };

    // Supersession via update closes windows exactly like create (§2.4
    // writer 1). Ids already invalidated (e.g. listed on a previous update)
    // are skipped inside the helper, so re-sending the same list is a no-op.
    if let Some(ref supersedes) = supersedes_for_close {
        super::close_superseded_windows(store, supersedes, &saved.id).await;
        // A target the update dropped is released the way `unlink` releases
        // it: reopened unless another memory still supersedes it. Best-effort
        // like the window close — the update itself is already written.
        for dropped in previous_supersedes
            .iter()
            .filter(|old| !saved.supersedes.contains(old))
        {
            if let Err(e) = super::links::release_superseded(store, &saved.id, dropped).await {
                tracing::warn!(
                    superseded = %dropped,
                    by = %saved.id,
                    "failed to release a target dropped from supersedes: {e:#}"
                );
            }
        }
    }

    // Re-embed the updated memory if an engine with embeddings is available.
    //
    // - `embed_async = true`  (MCP path): spawn embed + NLI contradiction
    //                                     detection in the background. A new
    //                                     summary or content can introduce a
    //                                     new contradiction against existing
    //                                     memories, so the async path
    //                                     opportunistically writes challenges
    //                                     then. An edit of anything else (a
    //                                     tag) only re-embeds. Vector search
    //                                     may briefly not reflect the edit
    //                                     until the task finishes.
    // - `embed_async = false` (CLI / tests): re-embed inline; no NLI pass
    //                                        (preserves the pre-flag behavior).
    //                                        A provider that does not answer is
    //                                        a warning, as in `create`: the
    //                                        update itself is already saved.
    if let Some(engine) = engine {
        if engine.embeddings_available() {
            if embed_async {
                if (&saved.summary, &saved.content) == (&previous_claim.0, &previous_claim.1) {
                    let _ = engine.spawn_embed(saved);
                } else {
                    let follow_up = super::link_proposals::follow_up(engine.config().links.clone());
                    let _ = engine.spawn_ingest(saved, Some(follow_up));
                }
            } else if let Err(e) = engine.embed_memory(&saved).await {
                tracing::warn!(
                    memory_id = %saved.id,
                    "memory updated but embedding failed (semantic search still \
                     matches its old text until `engramdb reindex \
                     --embeddings-only`): {e}"
                );
            }
        }
    }

    Ok(true)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::storage::{InMemoryRegistry, MemoryStore};
    use crate::types::{Memory, MemoryType, Provenance};
    use chrono::Duration;
    use tempfile::TempDir;

    async fn setup_test_store() -> (TempDir, MemoryStore) {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();
        (temp_dir, store)
    }

    async fn create_memory_with_id(store: &MemoryStore, id: &str) {
        let mut m = Memory::new(MemoryType::Decision, id, "content", Provenance::human());
        m.id = id.to_string();
        store.create(&m).await.unwrap();
    }

    /// An unreachable embedding server: every call fails.
    struct Unreachable;

    #[async_trait::async_trait]
    impl crate::embeddings::EmbeddingProvider for Unreachable {
        async fn embed(&self, _text: &str) -> anyhow::Result<Vec<f32>> {
            anyhow::bail!("connection refused")
        }
        async fn embed_batch(&self, _texts: &[&str]) -> anyhow::Result<Vec<Vec<f32>>> {
            anyhow::bail!("connection refused")
        }
        fn dimensions(&self) -> usize {
            384
        }
        fn max_tokens(&self) -> usize {
            256
        }
        fn model_id(&self) -> String {
            "test/unreachable".into()
        }
    }

    /// The memory is written before it is embedded, so a provider that does
    /// not answer cannot make the update a failure (nor lose its event).
    #[tokio::test]
    async fn an_update_succeeds_when_the_embedding_provider_does_not_answer() {
        let (_temp, store) = setup_test_store().await;
        let id = create_test_memory(&store).await;
        let engine = RetrievalEngine::new(store.clone(), Default::default())
            .with_embedding_provider(std::sync::Arc::new(Unreachable));
        let mut p = empty_update_params();
        p.content = Some("changed".into());
        update_memory(&store, &id, p, Some(&engine), crate::ops::Surface::Cli)
            .await
            .unwrap();
        assert_eq!(store.get(&id).await.unwrap().content, "changed");
    }

    /// Every pair contradicts, and all texts embed alike.
    struct AlwaysContradicts(std::sync::atomic::AtomicUsize);

    #[async_trait::async_trait]
    impl crate::nli::NliProvider for AlwaysContradicts {
        async fn classify(&self, _p: &str, _h: &str) -> anyhow::Result<crate::nli::NliResult> {
            Ok(crate::nli::NliResult::from_probs(0.0, 0.0, 1.0))
        }
        async fn classify_batch(
            &self,
            pairs: &[(&str, &str)],
        ) -> anyhow::Result<Vec<crate::nli::NliResult>> {
            self.0
                .fetch_add(pairs.len(), std::sync::atomic::Ordering::SeqCst);
            Ok(pairs
                .iter()
                .map(|_| crate::nli::NliResult::from_probs(0.0, 0.0, 1.0))
                .collect())
        }
    }

    /// Only a new claim can contradict something new: an edit of the tags
    /// looks for no contradiction, an edit of the content does.
    #[tokio::test]
    async fn an_update_that_keeps_the_text_looks_for_no_contradiction() {
        let (_temp, store) = setup_test_store().await;
        create_memory_with_id(&store, "other").await;
        create_memory_with_id(&store, "edited").await;
        let mut config = crate::types::EngramConfig::default();
        config.nli.enabled = true;
        let nli = std::sync::Arc::new(AlwaysContradicts(Default::default()));
        let engine = RetrievalEngine::new(store.clone(), config)
            .with_embedding_provider(std::sync::Arc::new(
                crate::ops::provider_cache::test_support::Embedding384,
            ))
            .with_nli_provider(nli.clone());
        for id in ["other", "edited"] {
            engine
                .embed_memory(&store.get(id).await.unwrap())
                .await
                .unwrap();
        }
        let compared = || nli.0.load(std::sync::atomic::Ordering::SeqCst);

        let mut p = empty_update_params();
        p.tags_add = Some(vec!["t".into()]);
        p.embed_async = true;
        update_memory(&store, "edited", p, Some(&engine), crate::ops::Surface::Mcp)
            .await
            .unwrap();
        crate::retrieval::drain_ingests(std::time::Duration::from_secs(20)).await;
        assert_eq!(compared(), 0, "a tag claims nothing");

        let mut p = empty_update_params();
        p.content = Some("a new claim".into());
        p.embed_async = true;
        update_memory(&store, "edited", p, Some(&engine), crate::ops::Surface::Mcp)
            .await
            .unwrap();
        crate::retrieval::drain_ingests(std::time::Duration::from_secs(20)).await;
        assert!(compared() > 0, "the control: a new claim is compared");
    }

    /// A challenge that quotes a personal memory never reaches a committed
    /// file through a visibility change, from either side.
    #[tokio::test]
    async fn a_visibility_change_never_commits_a_quoted_personal_memory() {
        let (_temp, store) = setup_test_store().await;
        for id in ["quoted-1", "holder-1"] {
            let mut m = Memory::new(MemoryType::Decision, id, "content", Provenance::human());
            m.id = id.into();
            m.visibility = Visibility::Personal;
            store.create(&m).await.unwrap();
        }
        let evidence = "NLI contradiction (0.90) with memory quoted-1: \"secret\"";
        crate::ops::challenge_memory(&store, "holder-1", evidence, None, crate::ops::Surface::Cli)
            .await
            .unwrap();
        let set = |v: Visibility| {
            let mut p = empty_update_params();
            p.visibility = Some(v);
            p
        };
        let cli = crate::ops::Surface::Cli;
        let err = update_memory(&store, "holder-1", set(Visibility::Shared), None, cli)
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("quoted-1"), "{err:#}");
        assert_eq!(
            store.get("holder-1").await.unwrap().visibility,
            Visibility::Personal
        );

        // Both shared: nothing to hide. Then the quoted one cannot go back.
        update_memory(&store, "quoted-1", set(Visibility::Shared), None, cli)
            .await
            .unwrap();
        update_memory(&store, "holder-1", set(Visibility::Shared), None, cli)
            .await
            .unwrap();
        let err = update_memory(&store, "quoted-1", set(Visibility::Personal), None, cli)
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("holder-1"), "{err:#}");
        // The check under the lock sees a challenge written after the first
        // checks passed.
        let quoted = store.get("quoted-1").await.unwrap();
        let err = crate::ops::links::check_visibility_change(&store, &quoted, Visibility::Personal)
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("holder-1"), "{err:#}");
    }

    #[tokio::test]
    async fn update_dropping_a_supersedes_target_reopens_it() {
        let (_temp, store) = setup_test_store().await;
        let id = create_test_memory(&store).await;
        create_memory_with_id(&store, "drop-target").await;

        let mut p = empty_update_params();
        p.supersedes = Some(vec!["drop-target".into()]);
        update_memory(&store, &id, p, None, crate::ops::Surface::Cli)
            .await
            .unwrap();
        assert!(store
            .get("drop-target")
            .await
            .unwrap()
            .invalidated_at
            .is_some());

        let mut p = empty_update_params();
        p.supersedes = Some(vec![]);
        update_memory(&store, &id, p, None, crate::ops::Surface::Cli)
            .await
            .unwrap();
        let target = store.get("drop-target").await.unwrap();
        assert!(target.invalidated_at.is_none(), "window reopened");
        assert!(target.superseded_by.is_none());
    }

    #[tokio::test]
    async fn update_dropping_a_supersedes_target_keeps_it_closed_when_another_memory_supersedes_it()
    {
        let (_temp, store) = setup_test_store().await;
        let first = create_test_memory(&store).await;
        let second = create_test_memory(&store).await;
        create_memory_with_id(&store, "shared-target").await;

        for holder in [&first, &second] {
            let mut p = empty_update_params();
            p.supersedes = Some(vec!["shared-target".into()]);
            update_memory(&store, holder, p, None, crate::ops::Surface::Cli)
                .await
                .unwrap();
        }
        // `first` closed the window and holds the mirror.
        assert_eq!(
            store
                .get("shared-target")
                .await
                .unwrap()
                .superseded_by
                .as_deref(),
            Some(first.as_str())
        );

        let mut p = empty_update_params();
        p.supersedes = Some(vec![]);
        update_memory(&store, &first, p, None, crate::ops::Surface::Cli)
            .await
            .unwrap();
        let target = store.get("shared-target").await.unwrap();
        assert!(target.invalidated_at.is_some(), "still superseded");
        assert_eq!(target.superseded_by.as_deref(), Some(second.as_str()));
    }

    #[tokio::test]
    async fn update_resolves_new_supersedes_entries_and_keeps_existing_dangling_ones() {
        let (_temp, store) = setup_test_store().await;
        let id = create_test_memory(&store).await;
        create_memory_with_id(&store, "gone-target").await;
        create_memory_with_id(&store, "fresh-target-123").await;

        let mut p = empty_update_params();
        p.supersedes = Some(vec!["gone-target".into()]);
        update_memory(&store, &id, p, None, crate::ops::Surface::Cli)
            .await
            .unwrap();
        store.delete("gone-target").await.unwrap();

        // Re-send the list (now naming a deleted target) plus a new prefix.
        let mut p = empty_update_params();
        p.supersedes = Some(vec!["gone-target".into(), "fresh-tar".into()]);
        update_memory(&store, &id, p, None, crate::ops::Surface::Cli)
            .await
            .unwrap();
        let m = store.get(&id).await.unwrap();
        assert_eq!(
            m.supersedes,
            vec!["gone-target".to_string(), "fresh-target-123".to_string()]
        );
        let fresh = store.get("fresh-target-123").await.unwrap();
        assert_eq!(fresh.superseded_by.as_deref(), Some(id.as_str()));

        // A new unknown id still fails, and nothing changes.
        let mut p = empty_update_params();
        p.supersedes = Some(vec!["gone-target".into(), "never-was".into()]);
        let err = update_memory(&store, &id, p, None, crate::ops::Surface::Cli)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("no memory matches 'never-was'"), "{err}");
        assert_eq!(store.get(&id).await.unwrap().supersedes, m.supersedes);

        // Its own id is refused.
        let mut p = empty_update_params();
        p.supersedes = Some(vec![id.clone()]);
        assert!(
            update_memory(&store, &id, p, None, crate::ops::Surface::Cli)
                .await
                .is_err()
        );
    }

    async fn create_test_memory(store: &MemoryStore) -> String {
        let mut memory = Memory::new(
            MemoryType::Decision,
            "Test memory",
            "Test content",
            Provenance::human(),
        );
        memory.tags = vec!["tag1".to_string(), "tag2".to_string()];
        store.create(&memory).await.unwrap()
    }

    // The audience UPDATE surface: set, leave-unchanged, and clear.
    #[tokio::test]
    async fn update_sets_and_clears_audience() {
        let group_id = crate::storage::paths::compute_group_id("update-audience-test");
        let store = MemoryStore::init_group(&group_id).await.unwrap();
        let id = create_test_memory(&store).await;

        // Set.
        let mut p = empty_update_params();
        p.audience = Some(vec!["projA".to_string(), "__g_x".to_string()]);
        update_memory(&store, &id, p, None, crate::ops::Surface::Cli)
            .await
            .unwrap();
        assert_eq!(
            store.get(&id).await.unwrap().audience,
            Some(vec!["projA".to_string(), "__g_x".to_string()])
        );

        // An unrelated update (audience None ⇒ unchanged) must not wipe it.
        let mut p = empty_update_params();
        p.summary = Some("New summary".to_string());
        update_memory(&store, &id, p, None, crate::ops::Surface::Cli)
            .await
            .unwrap();
        assert_eq!(
            store.get(&id).await.unwrap().audience,
            Some(vec!["projA".to_string(), "__g_x".to_string()])
        );

        // Clear (empty list ⇒ whole-group visibility).
        let mut p = empty_update_params();
        p.audience = Some(vec![]);
        update_memory(&store, &id, p, None, crate::ops::Surface::Cli)
            .await
            .unwrap();
        assert_eq!(store.get(&id).await.unwrap().audience, None);
    }

    // Scope hygiene: an update targeting a shared store must strip repo-relative
    // physical scope (as create does), so an edit can't reintroduce a local path
    // into a cross-repo store.
    #[tokio::test]
    async fn update_strips_physical_on_group_store() {
        let group_id = crate::storage::paths::compute_group_id("update-physical-strip-test");
        let store = MemoryStore::init_group(&group_id).await.unwrap();
        let id = create_test_memory(&store).await;

        let mut p = empty_update_params();
        p.physical = Some(vec!["src/secret/local.rs".to_string()]);
        update_memory(&store, &id, p, None, crate::ops::Surface::Cli)
            .await
            .unwrap();

        assert!(
            store.get(&id).await.unwrap().physical.is_empty(),
            "a group-store update must strip physical scope"
        );
    }

    pub(crate) fn empty_update_params() -> UpdateParams {
        UpdateParams {
            type_: None,
            content: None,
            summary: None,
            title: None,
            physical: None,
            logical: None,
            tags: None,
            tags_add: None,
            tags_remove: None,
            criticality: None,
            confidence: None,
            details: None,
            visibility: None,
            status: None,
            supersedes: None,
            audience: None,
            epistemic: None,
            premise: None,
            invalidated_by: None,
            origin_task: None,
            generality: None,
            valid_from: None,
            clear_validity: false,
            clear_invalidated: false,
            decay_strategy: None,
            decay_half_life: None,
            decay_ttl: None,
            decay_floor: None,
            embed_async: false,
        }
    }

    #[tokio::test]
    async fn update_rejects_an_out_of_range_decay_ttl() {
        let (_temp, store) = setup_test_store().await;
        let id = create_test_memory(&store).await;
        let before = store.get(&id).await.unwrap();
        for ttl in [99_999_999_999_999, u64::MAX] {
            let mut p = empty_update_params();
            p.decay_ttl = Some(ttl);
            let err = update_memory(&store, &id, p, None, crate::ops::Surface::Cli)
                .await
                .unwrap_err()
                .to_string();
            assert!(err.contains("decay_ttl must be at most"), "{err}");
        }
        let after = store.get(&id).await.unwrap();
        assert_eq!(format!("{:?}", before.decay), format!("{:?}", after.decay));
        assert_eq!(before.updated_at, after.updated_at);
    }

    #[tokio::test]
    async fn test_update_tags_add_appends_and_deduplicates() {
        let (_temp, store) = setup_test_store().await;
        let id = create_test_memory(&store).await;

        // Add new tags, including one duplicate
        let mut params = empty_update_params();
        params.tags_add = Some(vec!["tag2".to_string(), "tag3".to_string()]);

        update_memory(&store, &id, params, None, crate::ops::Surface::Cli)
            .await
            .unwrap();

        let memory = store.get(&id).await.unwrap();
        assert_eq!(memory.tags.len(), 3);
        assert!(memory.tags.contains(&"tag1".to_string()));
        assert!(memory.tags.contains(&"tag2".to_string()));
        assert!(memory.tags.contains(&"tag3".to_string()));
    }

    #[tokio::test]
    async fn test_update_tags_remove_filters_correctly() {
        let (_temp, store) = setup_test_store().await;
        let id = create_test_memory(&store).await;

        // Remove one tag
        let mut params = empty_update_params();
        params.tags_remove = Some(vec!["tag1".to_string()]);

        update_memory(&store, &id, params, None, crate::ops::Surface::Cli)
            .await
            .unwrap();

        let memory = store.get(&id).await.unwrap();
        assert_eq!(memory.tags.len(), 1);
        assert!(!memory.tags.contains(&"tag1".to_string()));
        assert!(memory.tags.contains(&"tag2".to_string()));
    }

    #[tokio::test]
    async fn test_update_tags_remove_multiple() {
        let (_temp, store) = setup_test_store().await;
        let id = create_test_memory(&store).await;

        // Remove both tags
        let mut params = empty_update_params();
        params.tags_remove = Some(vec!["tag1".to_string(), "tag2".to_string()]);

        update_memory(&store, &id, params, None, crate::ops::Surface::Cli)
            .await
            .unwrap();

        let memory = store.get(&id).await.unwrap();
        assert_eq!(memory.tags.len(), 0);
    }

    #[tokio::test]
    async fn test_update_tags_combined_replace_then_add() {
        let (_temp, store) = setup_test_store().await;
        let id = create_test_memory(&store).await;

        // Replace tags with new set, then add more
        let mut params = empty_update_params();
        params.tags = Some(vec!["new1".to_string(), "new2".to_string()]);
        params.tags_add = Some(vec!["new2".to_string(), "new3".to_string()]);

        update_memory(&store, &id, params, None, crate::ops::Surface::Cli)
            .await
            .unwrap();

        let memory = store.get(&id).await.unwrap();
        assert_eq!(memory.tags.len(), 3);
        assert!(memory.tags.contains(&"new1".to_string()));
        assert!(memory.tags.contains(&"new2".to_string()));
        assert!(memory.tags.contains(&"new3".to_string()));
        assert!(!memory.tags.contains(&"tag1".to_string()));
        assert!(!memory.tags.contains(&"tag2".to_string()));
    }

    #[tokio::test]
    async fn test_update_supersedes_persists() {
        let (_temp, store) = setup_test_store().await;
        let id = create_test_memory(&store).await;
        for old in ["old-id-1", "old-id-2"] {
            create_memory_with_id(&store, old).await;
        }

        // Set supersedes
        let mut params = empty_update_params();
        params.supersedes = Some(vec!["old-id-1".to_string(), "old-id-2".to_string()]);

        update_memory(&store, &id, params, None, crate::ops::Surface::Cli)
            .await
            .unwrap();

        let memory = store.get(&id).await.unwrap();
        assert_eq!(memory.supersedes.len(), 2);
        assert!(memory.supersedes.contains(&"old-id-1".to_string()));
        assert!(memory.supersedes.contains(&"old-id-2".to_string()));
    }

    #[tokio::test]
    async fn test_update_supersedes_roundtrip() {
        let (_temp, store) = setup_test_store().await;
        let id = create_test_memory(&store).await;
        create_memory_with_id(&store, "prev-memory").await;

        // Set supersedes
        let mut params = empty_update_params();
        params.supersedes = Some(vec!["prev-memory".to_string()]);

        update_memory(&store, &id, params, None, crate::ops::Surface::Cli)
            .await
            .unwrap();

        // Reload from disk
        let memory = store.get(&id).await.unwrap();
        assert_eq!(memory.supersedes, vec!["prev-memory".to_string()]);
    }

    #[tokio::test]
    async fn test_supersedes_defaults_to_empty_vec() {
        let (_temp, store) = setup_test_store().await;
        let id = create_test_memory(&store).await;

        // Get memory without setting supersedes
        let memory = store.get(&id).await.unwrap();
        assert_eq!(memory.supersedes.len(), 0);
    }

    #[tokio::test]
    async fn test_update_tags_add_to_empty() {
        let (_temp, store) = setup_test_store().await;
        let mut memory = Memory::new(MemoryType::Decision, "Test", "Content", Provenance::human());
        memory.tags = vec![];
        let id = store.create(&memory).await.unwrap();

        let mut params = empty_update_params();
        params.tags_add = Some(vec!["first".to_string()]);

        update_memory(&store, &id, params, None, crate::ops::Surface::Cli)
            .await
            .unwrap();

        let memory = store.get(&id).await.unwrap();
        assert_eq!(memory.tags.len(), 1);
        assert_eq!(memory.tags[0], "first");
    }

    #[tokio::test]
    async fn test_update_tags_remove_nonexistent() {
        let (_temp, store) = setup_test_store().await;
        let id = create_test_memory(&store).await;

        // Try to remove a tag that doesn't exist
        let mut params = empty_update_params();
        params.tags_remove = Some(vec!["nonexistent".to_string()]);

        update_memory(&store, &id, params, None, crate::ops::Surface::Cli)
            .await
            .unwrap();

        let memory = store.get(&id).await.unwrap();
        // Should still have original tags
        assert_eq!(memory.tags.len(), 2);
        assert!(memory.tags.contains(&"tag1".to_string()));
        assert!(memory.tags.contains(&"tag2".to_string()));
    }

    #[tokio::test]
    async fn test_update_all_tag_operations_combined() {
        let (_temp, store) = setup_test_store().await;
        let id = create_test_memory(&store).await;

        // Replace with ["a", "b"], add ["b", "c"], remove ["a"]
        // Final result should be ["b", "c"]
        let mut params = empty_update_params();
        params.tags = Some(vec!["a".to_string(), "b".to_string()]);
        params.tags_add = Some(vec!["b".to_string(), "c".to_string()]);
        params.tags_remove = Some(vec!["a".to_string()]);

        update_memory(&store, &id, params, None, crate::ops::Surface::Cli)
            .await
            .unwrap();

        let memory = store.get(&id).await.unwrap();
        assert_eq!(memory.tags.len(), 2);
        assert!(memory.tags.contains(&"b".to_string()));
        assert!(memory.tags.contains(&"c".to_string()));
        assert!(!memory.tags.contains(&"a".to_string()));
    }

    /// Two concurrent `update_memory` calls must both persist their changes.
    /// The merge logic runs inside `MemoryStore::update_with` (re-read under
    /// the per-project write lock), so neither call can snapshot stale state
    /// and silently erase the other's tag.
    #[tokio::test]
    async fn test_concurrent_updates_both_persist() {
        let (_temp, store) = setup_test_store().await;
        let id = create_test_memory(&store).await;

        let store_a = store.clone();
        let id_a = id.clone();
        let task_a = tokio::spawn(async move {
            let mut params = empty_update_params();
            params.tags_add = Some(vec!["concurrent-a".to_string()]);
            update_memory(&store_a, &id_a, params, None, crate::ops::Surface::Cli)
                .await
                .unwrap();
        });

        let store_b = store.clone();
        let id_b = id.clone();
        let task_b = tokio::spawn(async move {
            let mut params = empty_update_params();
            params.tags_add = Some(vec!["concurrent-b".to_string()]);
            update_memory(&store_b, &id_b, params, None, crate::ops::Surface::Cli)
                .await
                .unwrap();
        });

        task_a.await.unwrap();
        task_b.await.unwrap();

        let memory = store.get(&id).await.unwrap();
        assert!(
            memory.tags.contains(&"concurrent-a".to_string()),
            "tag from update A was lost: {:?}",
            memory.tags
        );
        assert!(
            memory.tags.contains(&"concurrent-b".to_string()),
            "tag from update B was lost: {:?}",
            memory.tags
        );
        // Original tags survive too
        assert!(memory.tags.contains(&"tag1".to_string()));
        assert!(memory.tags.contains(&"tag2".to_string()));
    }

    #[tokio::test]
    async fn test_update_decay_config_on_existing_memory() {
        let (_temp, store) = setup_test_store().await;
        let id = create_test_memory(&store).await;

        // Update decay config
        let mut params = empty_update_params();
        params.decay_strategy = Some("exponential".to_string());
        params.decay_half_life = Some(604800); // 7 days
        params.decay_floor = Some(0.4);

        update_memory(&store, &id, params, None, crate::ops::Surface::Cli)
            .await
            .unwrap();

        let memory = store.get(&id).await.unwrap();
        assert!(memory.decay.is_some());
        let decay = memory.decay.unwrap();
        assert_eq!(decay.strategy, DecayStrategy::Exponential);
        assert_eq!(decay.half_life, Some(Duration::seconds(604800)));
        assert_eq!(decay.floor, 0.4);
    }

    #[tokio::test]
    async fn test_update_decay_partial_fields() {
        let (_temp, store) = setup_test_store().await;
        let memory = Memory::new(MemoryType::Intent, "Test", "Content", Provenance::human());
        // Intent has default exponential decay with 14 days half-life
        let id = store.create(&memory).await.unwrap();

        // Update only the floor, should keep existing strategy
        let mut params = empty_update_params();
        params.decay_floor = Some(0.25);

        update_memory(&store, &id, params, None, crate::ops::Surface::Cli)
            .await
            .unwrap();

        let memory = store.get(&id).await.unwrap();
        assert!(memory.decay.is_some());
        let decay = memory.decay.unwrap();
        assert_eq!(decay.strategy, DecayStrategy::Exponential); // Kept from original
        assert_eq!(decay.half_life, Some(Duration::days(14))); // Kept from original
        assert_eq!(decay.floor, 0.25); // Updated
    }

    /// Score validation must live in the ops core, not only in the
    /// front-ends: out-of-range or non-finite values are rejected before the
    /// write lock, and the stored memory is untouched.
    #[tokio::test]
    async fn test_update_rejects_invalid_scores_in_core() {
        let (_temp, store) = setup_test_store().await;
        let id = create_test_memory(&store).await;

        for (field, params) in [
            ("criticality", {
                let mut p = empty_update_params();
                p.criticality = Some(5.0);
                p
            }),
            ("confidence", {
                let mut p = empty_update_params();
                p.confidence = Some(-0.1);
                p
            }),
            ("decay_floor", {
                let mut p = empty_update_params();
                p.decay_floor = Some(f64::NAN);
                p
            }),
        ] {
            let err = update_memory(&store, &id, params, None, crate::ops::Surface::Cli)
                .await
                .expect_err(&format!("invalid {field} must be rejected"));
            assert!(
                err.to_string().contains(field),
                "error should name the offending field {field}: {err}"
            );
        }

        // The memory is unchanged.
        let memory = store.get(&id).await.unwrap();
        assert_eq!(memory.criticality, 0.5);
    }

    #[tokio::test]
    async fn test_update_decay_invalid_strategy_returns_error() {
        let (_temp, store) = setup_test_store().await;
        let id = create_test_memory(&store).await;

        let mut params = empty_update_params();
        params.decay_strategy = Some("invalid".to_string());

        let result = update_memory(&store, &id, params, None, crate::ops::Surface::Cli).await;
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("Invalid decay strategy"));
    }

    #[tokio::test]
    async fn test_update_decay_change_strategy_preserve_other_fields() {
        let (_temp, store) = setup_test_store().await;
        let memory = Memory::new(MemoryType::Debug, "Test", "Content", Provenance::human());
        // Debug has default exponential with 30 days half-life
        let id = store.create(&memory).await.unwrap();

        // Change only strategy to linear
        let mut params = empty_update_params();
        params.decay_strategy = Some("linear".to_string());

        update_memory(&store, &id, params, None, crate::ops::Surface::Cli)
            .await
            .unwrap();

        let memory = store.get(&id).await.unwrap();
        assert!(memory.decay.is_some());
        let decay = memory.decay.unwrap();
        assert_eq!(decay.strategy, DecayStrategy::Linear);
        // Half-life should be preserved from original
        assert_eq!(decay.half_life, Some(Duration::days(30)));
    }

    #[tokio::test]
    async fn test_update_decay_none_strategy() {
        let (_temp, store) = setup_test_store().await;
        let id = create_test_memory(&store).await;

        // Set decay to none
        let mut params = empty_update_params();
        params.decay_strategy = Some("none".to_string());

        update_memory(&store, &id, params, None, crate::ops::Surface::Cli)
            .await
            .unwrap();

        let memory = store.get(&id).await.unwrap();
        assert!(memory.decay.is_some());
        let decay = memory.decay.unwrap();
        assert_eq!(decay.strategy, DecayStrategy::None);
    }
}

#[cfg(test)]
mod epistemic_update_tests {
    use super::*;
    use crate::storage::{InMemoryRegistry, MemoryStore};
    use crate::types::{Epistemic, Generality, Memory, MemoryType, Provenance};
    use tempfile::TempDir;

    async fn setup() -> (TempDir, MemoryStore, String) {
        let tmp = TempDir::new().unwrap();
        let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        let m = Memory::new(MemoryType::Decision, "S", "C", Provenance::human());
        let id = store.create(&m).await.unwrap();
        (tmp, store, id)
    }

    fn base() -> UpdateParams {
        UpdateParams {
            type_: None,
            content: None,
            summary: None,
            title: None,
            physical: None,
            logical: None,
            tags: None,
            tags_add: None,
            tags_remove: None,
            criticality: None,
            confidence: None,
            details: None,
            visibility: None,
            status: None,
            supersedes: None,
            audience: None,
            epistemic: None,
            premise: None,
            invalidated_by: None,
            origin_task: None,
            generality: None,
            valid_from: None,
            clear_validity: false,
            clear_invalidated: false,
            decay_strategy: None,
            decay_half_life: None,
            decay_ttl: None,
            decay_floor: None,
            embed_async: false,
        }
    }

    #[tokio::test]
    async fn update_merges_validity_fields() {
        let (_t, store, id) = setup().await;

        let mut p = base();
        p.premise = Some("premise A".into());
        update_memory(&store, &id, p, None, crate::ops::Surface::Cli)
            .await
            .unwrap();

        // Second edit adds a field without erasing the first.
        let mut p = base();
        p.origin_task = Some("task-x".into());
        p.generality = Some(Generality::Task);
        update_memory(&store, &id, p, None, crate::ops::Surface::Cli)
            .await
            .unwrap();

        let m = store.get(&id).await.unwrap();
        let v = m.valid_while.unwrap();
        assert_eq!(v.premise.as_deref(), Some("premise A"));
        assert_eq!(v.origin_task.as_deref(), Some("task-x"));
        assert_eq!(v.generality, Generality::Task);

        // clear_validity wipes the whole condition.
        let mut p = base();
        p.clear_validity = true;
        update_memory(&store, &id, p, None, crate::ops::Surface::Cli)
            .await
            .unwrap();
        assert_eq!(store.get(&id).await.unwrap().valid_while, None);
    }

    #[tokio::test]
    async fn update_reclassifies_epistemic() {
        let (_t, store, id) = setup().await;
        let mut p = base();
        p.epistemic = Some(Epistemic::Observation);
        update_memory(&store, &id, p, None, crate::ops::Surface::Cli)
            .await
            .unwrap();
        assert_eq!(
            store.get(&id).await.unwrap().epistemic,
            Epistemic::Observation
        );
    }

    #[tokio::test]
    async fn update_supersedes_closes_windows_and_reopen_clears() {
        let (_t, store, id) = setup().await;
        let old = Memory::new(MemoryType::Decision, "Old", "C", Provenance::human());
        let old_id = store.create(&old).await.unwrap();

        let mut p = base();
        p.supersedes = Some(vec![old_id.clone()]);
        update_memory(&store, &id, p, None, crate::ops::Surface::Cli)
            .await
            .unwrap();

        let old_mem = store.get(&old_id).await.unwrap();
        assert!(old_mem.invalidated_at.is_some());
        assert_eq!(old_mem.superseded_by.as_deref(), Some(id.as_str()));

        // Reopening (§2.4): clear_invalidated restores the closed window.
        let mut p = base();
        p.clear_invalidated = true;
        update_memory(&store, &old_id, p, None, crate::ops::Surface::Cli)
            .await
            .unwrap();
        let old_mem = store.get(&old_id).await.unwrap();
        assert_eq!(old_mem.invalidated_at, None);
        assert_eq!(old_mem.superseded_by, None);
    }
}
