//! Unified memory query command.

use super::staleness_config;
use crate::engine::read_engine_for;
use crate::output::OutputFormatter;
use anyhow::Result;
use engramdb::daemon::{DaemonCell, DaemonPolicy};
use engramdb::ops::validate_score;
use engramdb::retrieval::engine::{RetrievalMode, RetrievalQuery, RetrievalResult};
use engramdb::storage::{MemoryStore, RegistryBackend};
use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

/// Parameters for the query command.
pub struct QueryParams {
    pub mode: RetrievalMode,
    pub query: Option<String>,
    pub path: Option<String>,
    pub logical: Vec<String>,
    pub type_filter: Vec<String>,
    pub tags: Vec<String>,
    pub min_criticality: Option<f64>,
    pub max_results: usize,
    pub detail_level: Option<String>,
    pub include_expired: bool,
    pub epistemic: Vec<String>,
    pub situation: Option<String>,
    pub include_invalidated: bool,
    pub show_scores: bool,
    /// `--expand-links [N]`: `None` defers to `[retrieval].expand_links`.
    pub expand_links: Option<usize>,
    /// Also merge global-store memories into the project results.
    pub include_global: bool,
}

/// Run a unified retrieval query.
///
/// `mode: Rank` behaves like the old `retrieve` flow — returns every
/// memory passing the type/tag/criticality/physical filters, scored and
/// sorted. `mode: Filter` requires at least one positive relevance signal
/// (keyword, semantic, scope proximity, or tag match).
#[allow(clippy::too_many_arguments)]
pub async fn run_query(
    dir: &Path,
    global: bool,
    group: Option<String>,
    params: QueryParams,
    embedding_backend: Option<engramdb::types::EmbeddingBackend>,
    formatter: &OutputFormatter,
    cell: &Arc<DaemonCell>,
    policy: DaemonPolicy,
) -> Result<()> {
    let store = if let Some(ref name) = group {
        MemoryStore::open_group(&engramdb::storage::paths::compute_group_id(name)).await?
    } else {
        super::open_store(dir, global).await?
    };
    if let Ok(Some(warning)) = store.check_staleness(&staleness_config(&store).await).await {
        formatter.print_warning(&warning);
    }

    // Querying a shared store directly (`--global`/`--group`) — we ARE the
    // shared store, so there is no cross-store fan-in to do.
    let direct_shared = global || group.is_some();

    let show_scores = params.show_scores;
    // Capture the bits needed for an empty-result hint before `params` is moved.
    let mode = params.mode;
    let had_query = params.query.as_ref().is_some_and(|q| !q.is_empty());
    let result = compute_query_result(
        store,
        direct_shared,
        params,
        embedding_backend,
        cell,
        policy,
    )
    .await?;

    formatter.print_retrieval_result(&result, show_scores);

    // Explain an empty result rather than leaving the user at `total: 0`.
    // A free-text query in `rank` mode is scored (semantic + keyword) but
    // gated by `retrieval.relevance_threshold` (default 0.45); memories that
    // match only weakly fall below it and silently vanish. `filter` mode uses
    // a looser threshold and surfaces keyword/tag/scope matches. The hint is a
    // no-op in JSON mode (structured output speaks for itself).
    let weak = !result.memories.is_empty()
        && result
            .memories
            .iter()
            .all(|sm| sm.score_breakdown.below_threshold);
    if weak {
        formatter.print_hint(&format!(
            "No memory cleared the rank relevance threshold; these are the {} closest weak \
             matches ({} more were dropped). Treat them as leads, and confirm with `--mode filter` \
             and literal terms.",
            result.memories.len(),
            result.dropped_below_threshold
        ));
    }
    if result.memories.is_empty() && had_query {
        match mode {
            RetrievalMode::Rank => formatter.print_hint(
                "No memories cleared the rank relevance threshold. Try `--mode filter` for \
                 free-text search, broaden the query, or lower `retrieval.relevance_threshold` \
                 in .engramdb/config.toml.",
            ),
            RetrievalMode::Filter => formatter.print_hint(
                "No memories matched. Try broader terms, add `--path`/`--logical` context, or \
                 `--mode rank` to browse everything by score.",
            ),
        }
    }

    Ok(())
}

/// Build the retrieval engine for `store`, run `params` against it, and
/// (when `params.include_global` is set and we are not already querying the
/// global store) merge in global-store hits — mirroring the MCP
/// `include_global` option. Returned separately from rendering so the merge
/// behavior is unit-testable offline.
async fn compute_query_result(
    store: MemoryStore,
    direct_shared: bool,
    params: QueryParams,
    embedding_backend: Option<engramdb::types::EmbeddingBackend>,
    cell: &Arc<DaemonCell>,
    policy: DaemonPolicy,
) -> Result<RetrievalResult> {
    // Capture the querying store's own project id before `store` is consumed by
    // `engine_for` — it seeds `viewer_ids` (audience precision) and looks up
    // this project's group subscriptions in the registry.
    let project_id = store.project_id.clone();
    let engine = read_engine_for(store, embedding_backend, cell, policy).await;

    let types = engramdb::ops::parse_type_filter(Some(&params.type_filter))?;

    let tags = if !params.tags.is_empty() {
        Some(params.tags)
    } else {
        None
    };

    let detail_level =
        engramdb::ops::parse_detail_level_or_default(params.detail_level.as_deref())?;

    if let Some(mc) = params.min_criticality {
        validate_score(mc, "min_criticality")?;
    }
    if let Some(n) = params.expand_links {
        if n > engramdb::types::MAX_EXPAND_LINKS {
            anyhow::bail!(
                "--expand-links must be at most {}, got {n}",
                engramdb::types::MAX_EXPAND_LINKS
            );
        }
    }

    let query = RetrievalQuery {
        mode: params.mode,
        path: params.path,
        logical: params.logical,
        query: params.query,
        types,
        tags,
        min_criticality: params.min_criticality,
        max_results: Some(params.max_results),
        include_expired: Some(params.include_expired),
        detail_level,
        epistemic: engramdb::ops::parse_epistemic_filter(Some(&params.epistemic))?,
        situation: params
            .situation
            .as_deref()
            .map(engramdb::ops::parse_situation)
            .transpose()?,
        include_invalidated: Some(params.include_invalidated),
        rank_fallback: None,
        expand_links: params.expand_links,
        skip_load: None,
    };

    // When querying a shared store directly (`--global`/`--group`), there is no
    // cross-store fan-in to do — we ARE the shared store. Short-circuit.
    if direct_shared {
        let result = engramdb::ops::query_memories(&engine, &query).await?;
        record_returned(&engine, &result, &Default::default(), query.mode);
        return Ok(result);
    }

    // N-way fan-in (ops::query_memories_with_extra_stores): fold in every group
    // this project subscribes to (by default — that's the point of subscribing)
    // plus the everyone/global store (only behind `--include-global`, matching
    // the old `query_memories_with_global` band). `viewer_ids` — the project's
    // own id plus each subscribed group — drives the per-memory `audience`
    // filter so a restricted shared memory only surfaces for a listed viewer.
    //
    // With no subscriptions and `--include-global` off, `extra_engines` yields
    // an empty vec and the result is byte-for-byte the project-only query.
    let registry = engramdb::storage::FileRegistry::global()?.load().await?;
    let subscriptions: Vec<String> =
        engramdb::storage::registry::subscriptions_of(&registry, &project_id).to_vec();
    let include_global = params.include_global;

    let mut viewer_ids: HashSet<String> = HashSet::new();
    viewer_ids.insert(project_id);
    viewer_ids.extend(subscriptions.iter().cloned());

    // P2: decide whether the fan-in needs cross-store rerank equalization. Only
    // true when a subscribed group (or the everyone/global store, if folded in)
    // was embedded with a model whose fingerprint differs from this project's —
    // otherwise the scores are already comparable and we take the fast path.
    let mut shared_store_ids = subscriptions.clone();
    if include_global {
        shared_store_ids.push(engramdb::storage::paths::GLOBAL_PROJECT_ID.to_string());
    }
    let equalize =
        engramdb::ops::cross_store_equalization_needed(engine.config(), &shared_store_ids).await;

    let outcome = engramdb::ops::query_memories_with_extra_stores(
        &engine,
        &query,
        &viewer_ids,
        equalize,
        || async {
            let mut engines = Vec::new();
            // Subscribed group stores fan in by default. A group that fails to
            // open (missing/corrupt store dir) is skipped here; `doctor`'s
            // group-readability check is the authoritative surface for it.
            for gid in &subscriptions {
                if let Ok(group_store) = MemoryStore::open_group(gid).await {
                    engines.push((
                        gid.clone(),
                        read_engine_for(group_store, embedding_backend, cell, policy).await,
                    ));
                }
            }
            // The everyone/global store folds in only when requested.
            if include_global {
                if let Ok(global_store) = MemoryStore::open_global().await {
                    engines.push((
                        "global".to_string(),
                        read_engine_for(global_store, embedding_backend, cell, policy).await,
                    ));
                }
            }
            engines
        },
    )
    .await?;

    // A shared store that opened but failed to query is best-effort skipped;
    // warn so a silently-missing group's memories are explainable (doctor has
    // the full diagnosis).
    if !outcome.unreadable.is_empty() {
        tracing::warn!(
            stores = ?outcome.unreadable,
            "some subscribed/global stores were unreadable and were skipped; run `engramdb doctor`"
        );
    }

    record_returned(&engine, &outcome.result, &outcome.owners, query.mode);
    Ok(outcome.result)
}

/// Record `returned` for what this query answered (each memory in its
/// owning store's log), under the session id the CLI runs in when it knows
/// one ([`engramdb::ops::usage::session_id_from_env`]); sessionless events never
/// count toward promotion.
fn record_returned(
    engine: &engramdb::retrieval::engine::RetrievalEngine,
    result: &RetrievalResult,
    owners: &std::collections::HashMap<String, engramdb::ops::StoreRef>,
    mode: RetrievalMode,
) {
    engramdb::ops::record_returned(
        engine,
        result,
        owners,
        mode,
        engramdb::ops::Surface::Cli,
        engramdb::ops::usage::session_id_from_env().as_deref(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::OutputFormatter;
    use engramdb::storage::{InMemoryRegistry, MemoryStore};
    use engramdb::types::{Memory, MemoryType, Provenance, Status, Visibility};
    use tempfile::TempDir;

    fn create_test_memory(id: &str, type_: MemoryType, criticality: f64) -> Memory {
        Memory {
            id: id.to_string(),
            type_,
            epistemic: type_.default_epistemic(),
            valid_while: None,
            valid_from: None,
            invalidated_at: None,
            superseded_by: None,
            summary: format!("Test summary for {}", id),
            title: None,
            content: format!("Test content for {}", id),
            details: None,
            physical: vec!["src/main.rs".to_string()],
            logical: vec!["app.core".to_string()],
            tags: vec![],
            criticality,
            decay: None,
            provenance: Provenance::human(),
            confidence: 0.9,
            supersedes: vec![],
            status: Status::Active,
            visibility: Visibility::Shared,
            audience: None,
            source_sessions: vec![],
            challenges: vec![],
            links: vec![],
            verified_at: None,
            created_at: chrono::Utc::now(),
            updated_at: chrono::Utc::now(),
            accessed_at: chrono::Utc::now(),
            expires_at: None,
            handoff: None,
            predecessors: vec![],
            successors: vec![],
            loaded_by_sessions: vec![],
            closed_at: None,
            closed_reason: None,
        }
    }

    async fn setup_test_store() -> (TempDir, MemoryStore) {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let mem1 = create_test_memory("mem-test-001-aaa", MemoryType::Decision, 0.9);
        let mem2 = create_test_memory("mem-test-002-bbb", MemoryType::Hazard, 0.7);
        let mem3 = create_test_memory("mem-test-003-ccc", MemoryType::Convention, 0.3);

        store.create(&mem1).await.unwrap();
        store.create(&mem2).await.unwrap();
        store.create(&mem3).await.unwrap();

        (temp_dir, store)
    }

    fn base_params() -> QueryParams {
        QueryParams {
            epistemic: vec![],
            situation: None,
            include_invalidated: false,
            mode: RetrievalMode::Rank,
            query: None,
            path: None,
            logical: vec![],
            type_filter: vec![],
            tags: vec![],
            min_criticality: None,
            max_results: 10,
            detail_level: None,
            include_expired: false,
            show_scores: false,
            expand_links: None,
            include_global: false,
        }
    }

    /// The fixture memories a rendering shows, by the id in their summary.
    fn shown(stdout: &str) -> Vec<&'static str> {
        [
            "mem-test-001-aaa",
            "mem-test-002-bbb",
            "mem-test-003-ccc",
            "other-note-ddd",
        ]
        .into_iter()
        .filter(|id| match *id {
            "other-note-ddd" => stdout.contains("about caching"),
            id => stdout.contains(&format!("for {id}")),
        })
        .collect()
    }

    #[tokio::test]
    async fn test_query_rank_returns_ok() {
        let (temp_dir, _store) = setup_test_store().await;
        let (formatter, cap) = crate::testutil::capturing_plain();

        let params = QueryParams {
            path: Some("src/main.rs".to_string()),
            ..base_params()
        };

        let result = run_query(
            temp_dir.path(),
            false,
            None,
            params,
            None,
            &formatter,
            &Arc::new(DaemonCell::new()),
            DaemonPolicy::InProcess,
        )
        .await;
        result.unwrap();
        // mem-test-003-ccc (criticality 0.3) ranks under the rank threshold.
        assert_eq!(
            shown(&cap.stdout()),
            ["mem-test-001-aaa", "mem-test-002-bbb"],
            "{}",
            cap.stdout()
        );
    }

    #[tokio::test]
    async fn test_query_rank_invalid_detail_level() {
        let (temp_dir, _store) = setup_test_store().await;
        let formatter = OutputFormatter::new(None, false, true);

        let params = QueryParams {
            path: Some("src/main.rs".to_string()),
            detail_level: Some("invalid".to_string()),
            ..base_params()
        };

        let result = run_query(
            temp_dir.path(),
            false,
            None,
            params,
            None,
            &formatter,
            &Arc::new(DaemonCell::new()),
            DaemonPolicy::InProcess,
        )
        .await;
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("Invalid detail level"));
    }

    #[tokio::test]
    async fn test_query_rank_with_type_filter() {
        let (temp_dir, _store) = setup_test_store().await;
        let (formatter, cap) = crate::testutil::capturing_plain();

        let params = QueryParams {
            path: Some("src/main.rs".to_string()),
            type_filter: vec!["decision".to_string()],
            ..base_params()
        };

        let result = run_query(
            temp_dir.path(),
            false,
            None,
            params,
            None,
            &formatter,
            &Arc::new(DaemonCell::new()),
            DaemonPolicy::InProcess,
        )
        .await;
        result.unwrap();
        assert_eq!(
            shown(&cap.stdout()),
            ["mem-test-001-aaa"],
            "{}",
            cap.stdout()
        );
    }

    #[tokio::test]
    async fn test_query_filter_with_text() {
        let (temp_dir, store) = setup_test_store().await;
        // One memory the text does not match, so a filter that matched
        // everything would show it.
        let mut other = create_test_memory("other-note-ddd", MemoryType::Decision, 0.9);
        other.summary = "Unrelated note about caching".to_string();
        other.content = "Nothing here mentions the search word.".to_string();
        store.create(&other).await.unwrap();
        let (formatter, cap) = crate::testutil::capturing_plain();

        let params = QueryParams {
            mode: RetrievalMode::Filter,
            query: Some("Test".to_string()),
            ..base_params()
        };

        let result = run_query(
            temp_dir.path(),
            false,
            None,
            params,
            None,
            &formatter,
            &Arc::new(DaemonCell::new()),
            DaemonPolicy::InProcess,
        )
        .await;
        result.unwrap();
        assert_eq!(
            shown(&cap.stdout()),
            ["mem-test-001-aaa", "mem-test-002-bbb", "mem-test-003-ccc"],
            "{}",
            cap.stdout()
        );
    }

    #[tokio::test]
    async fn test_include_global_merges_global_hits_with_negative_control() {
        // Serialize global-store access and start from a clean global store.
        let _lock = engramdb::storage::test_support::acquire_global_test_lock().await;
        let global = MemoryStore::open_global().await.unwrap();
        global
            .create(&create_test_memory(
                "global-q-001-zzz",
                MemoryType::Decision,
                0.95,
            ))
            .await
            .unwrap();

        let (temp_dir, _store) = setup_test_store().await;

        // Rank mode with no query text needs no embeddings → fully offline.
        let mk = |include_global: bool| QueryParams {
            mode: RetrievalMode::Rank,
            path: Some("src/main.rs".to_string()),
            include_global,
            ..base_params()
        };

        // include_global = true → the global memory is folded in.
        let store = MemoryStore::open(temp_dir.path()).await.unwrap();
        let merged = compute_query_result(
            store,
            false,
            mk(true),
            None,
            &Arc::new(DaemonCell::new()),
            DaemonPolicy::InProcess,
        )
        .await
        .unwrap();
        assert!(
            merged
                .memories
                .iter()
                .any(|m| m.memory.id == "global-q-001-zzz"),
            "global memory should be merged when include_global=true"
        );

        // include_global = false → negative control: it must NOT appear.
        let store = MemoryStore::open(temp_dir.path()).await.unwrap();
        let project_only = compute_query_result(
            store,
            false,
            mk(false),
            None,
            &Arc::new(DaemonCell::new()),
            DaemonPolicy::InProcess,
        )
        .await
        .unwrap();
        assert!(
            !project_only
                .memories
                .iter()
                .any(|m| m.memory.id == "global-q-001-zzz"),
            "global memory must NOT appear when include_global=false"
        );
    }

    #[tokio::test]
    async fn test_query_filter_requires_signal() {
        let (temp_dir, _store) = setup_test_store().await;
        let formatter = OutputFormatter::new(None, false, true);

        // No query, logical, path, or tags — must error.
        let params = QueryParams {
            mode: RetrievalMode::Filter,
            min_criticality: Some(0.5),
            ..base_params()
        };

        let result = run_query(
            temp_dir.path(),
            false,
            None,
            params,
            None,
            &formatter,
            &Arc::new(DaemonCell::new()),
            DaemonPolicy::InProcess,
        )
        .await;
        assert!(result.is_err());
        let msg = result.unwrap_err().to_string();
        assert!(
            msg.contains("filter requires at least one"),
            "expected validation message, got: {}",
            msg
        );
    }

    /// The CLI front end records `returned` for every memory it answered,
    /// ranked, under the session id it runs in (here `CLAUDE_SESSION_ID`).
    #[tokio::test]
    async fn query_records_returned_with_rank_and_the_cli_session() {
        use engramdb::ops::{Surface, UsageKind};
        let (temp_dir, store) = setup_test_store().await;
        std::env::set_var("CLAUDE_SESSION_ID", "cli-sess");
        let formatter = OutputFormatter::new(None, false, true);
        let params = QueryParams {
            path: Some("src/main.rs".to_string()),
            ..base_params()
        };
        run_query(
            temp_dir.path(),
            false,
            None,
            params,
            None,
            &formatter,
            &Arc::new(DaemonCell::new()),
            DaemonPolicy::InProcess,
        )
        .await
        .unwrap();
        let events = engramdb::telemetry::usage::load_memory_events(temp_dir.path())
            .unwrap()
            .events;
        assert!(!events.is_empty(), "the answer was recorded");
        for (i, e) in events.iter().enumerate() {
            assert_eq!((e.kind, e.surface), (UsageKind::Returned, Surface::Cli));
            assert_eq!(e.session_id.as_deref(), Some("cli-sess"));
            assert_eq!(e.store_id, store.project_id);
            assert_eq!(e.rank, Some(i as u32 + 1));
            assert_eq!(e.query_mode.as_deref(), Some("rank"));
        }
    }
}
