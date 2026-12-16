//! Unified memory query operation.
//!
//! Thin wrapper delegating to [`RetrievalEngine::query`]. See there for the
//! semantics of [`RetrievalMode::Rank`] vs [`RetrievalMode::Filter`].

use crate::retrieval::engine::{
    RetrievalEngine, RetrievalMode, RetrievalQuery, RetrievalResult, ScoredMemory,
};
use anyhow::Result;
use std::collections::HashSet;

/// Query memories via the retrieval engine.
pub async fn query_memories(
    engine: &RetrievalEngine,
    query: &RetrievalQuery,
) -> Result<RetrievalResult> {
    let result = engine.query(query).await?;
    Ok(result)
}

/// Run `query` on `engine` and, when `include_global` is set, fold in the
/// global store's results for the same query.
///
/// This is the shared `include_global` band that both front-ends used to
/// hand-roll separately (the CLI copy even carried a comment "mirroring the
/// MCP include_global option" — the drift pattern this module exists to
/// prevent). `global_engine` is invoked lazily, only when the merge will
/// actually run; callers already querying the global store should pass
/// `include_global = false`. A `None` global engine or a failed global query
/// degrades to project-only results — the global merge is best-effort by
/// contract.
pub async fn query_memories_with_global<F, Fut>(
    engine: &RetrievalEngine,
    query: &RetrievalQuery,
    include_global: bool,
    global_engine: F,
) -> Result<RetrievalResult>
where
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = Option<RetrievalEngine>>,
{
    // Link expansion is per query, not per store: one N, the project's
    // knobs on the global engine too, and at most N in the merged answer.
    let n = resolved_expand_links(engine, query);
    let mut query = query.clone();
    query.expand_links = Some(n);
    // Applied to the merged answer (see `query_memories_with_extra_stores`).
    let skip = query.skip_load.take();
    let mut result = query_memories(engine, &query).await?;
    if include_global {
        if let Some(mut global_engine) = global_engine().await {
            global_engine.adopt_graph_knobs(engine.config());
            let max = query.max_results.unwrap_or(10);
            if let Ok(global_result) = global_engine.query_expanding_from(&query, Some(max)).await {
                let global_total = global_result.total;
                let duplicates =
                    merge_scored_memories(&mut result.memories, global_result.memories, max);
                // A memory present in both stores must not count twice —
                // subtract the duplicates the merge skipped (best-effort: we
                // can only see dupes among the returned pages).
                result.total += global_total.saturating_sub(duplicates);
                let before = expansion_count(&result.memories);
                cap_expansions(&mut result.memories, n);
                result.total = result
                    .total
                    .saturating_sub(before - expansion_count(&result.memories));
            }
        }
    }
    if let Some(skip) = skip {
        result.memories.retain(|sm| !skip.contains(&sm.memory.id));
    }
    Ok(result)
}

/// The query's link-expansion budget: its own `expand_links`, else the
/// querying project's `[retrieval].expand_links`, capped. Resolved **once**
/// per fan-in from the primary engine, so a shared store's own config never
/// decides how many neighbours a project's query gets.
fn resolved_expand_links(engine: &RetrievalEngine, query: &RetrievalQuery) -> usize {
    query
        .expand_links
        .unwrap_or(engine.config().retrieval.expand_links)
        .min(crate::types::MAX_EXPAND_LINKS)
}

/// How many link-expanded results `memories` holds.
fn expansion_count(memories: &[ScoredMemory]) -> usize {
    memories
        .iter()
        .filter(|sm| sm.score_breakdown.via.is_some())
        .count()
}

/// Drop from every result's `contradicted_by` / `supported_by` the ids of
/// memories hidden from the viewer by their `audience`. Those lists are built
/// from every live memory of the shared store, so without this a result would
/// name a memory the viewer cannot see — the leak `drop_orphaned_expansions`
/// closes for `via.from`. An id among `memories` is visible (they already
/// passed the audience filter); the rest are looked up in one read, and an
/// id whose row cannot be read is dropped (fail closed). Only the names are
/// removed: the penalty / boost they caused stays in the score (`audience` is
/// advisory fan-in scoping, not a confidentiality boundary).
async fn strip_hidden_evidence(
    store: &crate::storage::MemoryStore,
    memories: &mut [ScoredMemory],
    viewer_ids: &HashSet<String>,
) {
    let shown: HashSet<&str> = memories.iter().map(|sm| sm.memory.id.as_str()).collect();
    let mut unknown: Vec<String> = memories
        .iter()
        .flat_map(|sm| {
            sm.score_breakdown
                .contradicted_by
                .iter()
                .chain(&sm.score_breakdown.supported_by)
        })
        .filter(|id| !shown.contains(id.as_str()))
        .cloned()
        .collect();
    if unknown.is_empty() {
        return;
    }
    unknown.sort();
    unknown.dedup();
    let visible: HashSet<String> = match store.list_for_filtering_by_ids(&unknown).await {
        Ok(rows) => rows
            .into_iter()
            .filter(|e| audience_list_allows(e.audience.as_deref(), viewer_ids))
            .map(|e| e.id)
            .collect(),
        Err(e) => {
            tracing::debug!("fan-in: evidence audience unreadable, dropping the names: {e}");
            HashSet::new()
        }
    };
    let shown: HashSet<String> = shown.into_iter().map(str::to_string).collect();
    for sm in memories.iter_mut() {
        let b = &mut sm.score_breakdown;
        b.contradicted_by
            .retain(|id| shown.contains(id) || visible.contains(id));
        b.supported_by
            .retain(|id| shown.contains(id) || visible.contains(id));
    }
}

/// Merge `global` scored memories into `project`, deduplicating by ID,
/// re-sorting by score descending, and truncating to `max`.
///
/// Used to fold cross-project ("global") memories into a project query
/// result. Shared by the MCP `include_global` option and the CLI
/// `query --include-global` flag so both stay behaviorally identical.
///
/// Returns the number of `global` entries skipped as duplicates, so callers
/// tracking a combined `total` can avoid double-counting shared memories.
pub fn merge_scored_memories(
    project: &mut Vec<ScoredMemory>,
    global: Vec<ScoredMemory>,
    max: usize,
) -> usize {
    let existing_ids: HashSet<String> = project.iter().map(|sm| sm.memory.id.clone()).collect();
    let mut duplicates = 0;
    for sm in global {
        if existing_ids.contains(&sm.memory.id) {
            duplicates += 1;
        } else {
            project.push(sm);
        }
    }
    project.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    truncate_keeping_expansions(project, max);
    duplicates
}

/// Keep the first `max` **direct** results, plus every link-expanded result
/// (`score_breakdown.via`) whose hit survived; order is kept.
///
/// An engine adds expanded neighbours *on top of* its `max_results` (at most
/// `expand_links` of them), so cutting a merged list to `max` with a plain
/// `truncate` would drop exactly the neighbours the caller asked for. And a
/// neighbour whose hit was cut must go too: its `via.from` would name a
/// memory the caller cannot see. With no expanded result in the list this is
/// exactly `truncate(max)`.
pub fn truncate_keeping_expansions(memories: &mut Vec<ScoredMemory>, max: usize) {
    if memories.iter().all(|sm| sm.score_breakdown.via.is_none()) {
        memories.truncate(max);
        return;
    }
    let mut direct = 0usize;
    let mut kept_direct: HashSet<String> = HashSet::new();
    let mut keep = vec![false; memories.len()];
    for (i, sm) in memories.iter().enumerate() {
        if sm.score_breakdown.via.is_none() && direct < max {
            direct += 1;
            kept_direct.insert(sm.memory.id.clone());
            keep[i] = true;
        }
    }
    for (i, sm) in memories.iter().enumerate() {
        if let Some(via) = &sm.score_breakdown.via {
            keep[i] = kept_direct.contains(&via.from);
        }
    }
    let mut flags = keep.into_iter();
    memories.retain(|_| flags.next().unwrap_or(false));
}

/// Keep at most `n` link-expanded results (the first, i.e. best-ranked, `n`
/// in list order); direct results are untouched. The fan-in merges several
/// stores, each of which expanded up to `n` on its own.
pub fn cap_expansions(memories: &mut Vec<ScoredMemory>, n: usize) {
    let mut seen = 0usize;
    memories.retain(|sm| {
        if sm.score_breakdown.via.is_none() {
            return true;
        }
        seen += 1;
        seen <= n
    });
}

/// Put link-expanded results back after a cross-store rerank of the direct
/// hits. A neighbour whose hit was cut goes; one whose hit survived keeps its
/// own score, capped at the hit's new (blended) score so it still ranks at or
/// below the result it came from. Re-sorted stably by score, so a neighbour
/// tied with its hit stays after it.
fn reattach_expansions(memories: &mut Vec<ScoredMemory>, expansions: Vec<ScoredMemory>) {
    let hits: std::collections::HashMap<String, f64> = memories
        .iter()
        .map(|sm| (sm.memory.id.clone(), sm.score))
        .collect();
    for mut sm in expansions {
        let Some(parent) = sm
            .score_breakdown
            .via
            .as_ref()
            .and_then(|v| hits.get(&v.from))
        else {
            continue;
        };
        if sm.score > *parent {
            sm.score = *parent;
            sm.score_breakdown.final_score = *parent;
        }
        memories.push(sm);
    }
    memories.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
}

/// Drop link-expanded results whose hit is not in `memories` — after an
/// audience filter removed the hit, the neighbour's `via.from` would reveal
/// a memory hidden from the viewer.
pub fn drop_orphaned_expansions(memories: &mut Vec<ScoredMemory>) {
    if memories.iter().all(|sm| sm.score_breakdown.via.is_none()) {
        return;
    }
    let direct: HashSet<String> = memories
        .iter()
        .filter(|sm| sm.score_breakdown.via.is_none())
        .map(|sm| sm.memory.id.clone())
        .collect();
    memories.retain(|sm| {
        sm.score_breakdown
            .via
            .as_ref()
            .is_none_or(|via| direct.contains(&via.from))
    });
}

/// What to tell the caller when a query found nothing it is confident in.
///
/// `None` when at least one result cleared the threshold. Otherwise one
/// sentence naming what happened and what to try next: an empty answer with no
/// explanation sent agents to read the store files directly.
pub fn result_hint(
    mode: RetrievalMode,
    result: &RetrievalResult,
    threshold: f64,
) -> Option<String> {
    let weak = !result.memories.is_empty()
        && result
            .memories
            .iter()
            .all(|sm| sm.score_breakdown.below_threshold);
    match mode {
        RetrievalMode::Rank if weak => Some(format!(
            "No memory scored above the relevance threshold ({threshold}). These {} are the closest \
             weak matches (below_threshold: true); {} more were dropped. Treat them as leads, not \
             answers; retry with mode \"filter\" and literal terms to confirm.",
            result.memories.len(),
            result.dropped_below_threshold
        )),
        RetrievalMode::Rank if result.memories.is_empty() && result.dropped_below_threshold > 0 => {
            Some(format!(
                "0 of {} memories scored above the relevance threshold ({threshold}). Retry with \
                 mode \"filter\" and literal terms, or with fewer words.",
                result.dropped_below_threshold
            ))
        }
        RetrievalMode::Rank if result.memories.is_empty() => {
            Some("No memory in this store matches the filters.".to_string())
        }
        RetrievalMode::Filter if result.memories.is_empty() => Some(
            "No memory matched these words. Filter mode needs a keyword, tag or scope match: \
             retry with synonyms or the exact term, or with mode \"rank\" to browse by meaning."
                .to_string(),
        ),
        _ => None,
    }
}

/// Rank mode across stores. Each store may have returned its own fallback:
/// weak matches marked `below_threshold` because nothing in that store cleared
/// the threshold. Once merged, a confident result from any store makes every
/// weak one noise, so they are dropped; when none is confident, only the best
/// `fallback` weak ones are kept. `memories` must be sorted by score. Returns
/// how many were removed, for `dropped_below_threshold`.
pub fn reconcile_rank_fallback(memories: &mut Vec<ScoredMemory>, fallback: usize) -> usize {
    let before = memories.len();
    if memories
        .iter()
        .any(|sm| !sm.score_breakdown.below_threshold)
    {
        memories.retain(|sm| !sm.score_breakdown.below_threshold);
    } else {
        memories.truncate(fallback);
    }
    before - memories.len()
}

/// Whether a memory from a shared (group or everyone/global) store is visible
/// to a viewer identified by `viewer_ids` — the querying project's own id plus
/// every group it subscribes to.
///
/// `audience == None` ⇒ visible to the whole store's group (the default). A
/// `Some(list)` audience restricts visibility to viewers whose id (project or
/// subscribed group) appears in the list — the per-memory sharing precision
/// half of the `audience` field. The write side lives with `create`/`update`.
///
/// A viewer set holding [`ALL_VIEWERS`] sees every memory: the network
/// server's all-projects query is the owner's own view, with no project of
/// its own to filter by (`audience` is advisory, not a boundary).
pub fn audience_allows(memory: &crate::types::Memory, viewer_ids: &HashSet<String>) -> bool {
    audience_list_allows(memory.audience.as_deref(), viewer_ids)
}

/// The viewer id that stands for "every viewer" in a fan-in's viewer set
/// (see [`audience_allows`]). Not a project or group id, so no stored
/// audience can name it by accident.
pub const ALL_VIEWERS: &str = "*";

fn audience_list_allows(audience: Option<&[String]>, viewer_ids: &HashSet<String>) -> bool {
    match audience {
        None => true,
        Some(_) if viewer_ids.contains(ALL_VIEWERS) => true,
        Some(list) => list.iter().any(|id| viewer_ids.contains(id)),
    }
}

/// Outcome of a cross-store fan-in query.
///
/// Carries the merged [`RetrievalResult`] plus the labels of any extra stores
/// that could **not** be read. That second field is the empty-vs-corrupt
/// distinction the fan-in used to swallow: an *empty* store returns `Ok` with no
/// memories and contributes nothing (never reported); a *corrupt/unreadable*
/// store's query errors and its label lands in `unreadable` so a front-end can
/// surface it (e.g. a `doctor` hint) instead of the memory silently vanishing.
/// The query itself still succeeds regardless — fan-in is best-effort by
/// contract.
#[derive(Debug)]
pub struct ExtraStoresResult {
    /// The project result with every readable extra store merged in.
    pub result: RetrievalResult,
    /// Labels (group ids / `"global"`) of extra stores whose query failed.
    /// Empty on the happy path.
    pub unreadable: Vec<String>,
    /// The owning store of every memory in `result` that came from an extra
    /// store; any id not listed belongs to the primary engine's store. Usage
    /// events are written to the owner's log
    /// ([`crate::ops::usage::record_returned`]).
    pub owners: std::collections::HashMap<String, crate::ops::usage::StoreRef>,
}

/// Over-fetch multiplier for the cross-store candidate pool: each shared store
/// is queried for up to `max * FACTOR` candidates (bounded by
/// [`FANIN_OVERFETCH_CAP`]). This serves two post-query passes that would
/// otherwise be starved by a top-`max`-by-score cut:
/// - the **audience filter**, so an audience-visible memory ranked below `max`
///   is not evicted by higher-scored hidden ones before it is ever filtered; and
/// - the optional **equalization rerank**, so the cross-encoder can lift a
///   genuinely-relevant memory that ranked low under incomparable per-store
///   vector scores.
const FANIN_OVERFETCH_FACTOR: usize = 5;
/// Hard cap on the cross-store candidate pool, keeping the extra query/scoring
/// (and any cross-encoder pass) bounded even for a large `max`. The effective
/// pool is never below `max`.
const FANIN_OVERFETCH_CAP: usize = 100;

/// Run `query` on `engine` (the session's own project store) and fold in
/// results from any number of shared "extra" stores — the everyone/global
/// store and each subscribed group store — reusing [`merge_scored_memories`].
///
/// This is the N-way generalization of [`query_memories_with_global`]: the
/// global store is simply the built-in "everyone" group, one extra store among
/// the subscribed groups. `extra_engines` is invoked lazily (building an engine
/// loads the embedding model), so a caller with global disabled and no
/// subscriptions returns an empty vec and the primary result is untouched. Each
/// engine is paired with a **label** (its group id, or `"global"`) used only to
/// name the store in the `unreadable` report.
///
/// Two cross-repo corrections are applied to every extra store, because a
/// shared memory is authored against a *different* repo than the querying one:
/// - **Physical scope is suppressed.** Physical scopes are repo-relative, so
///   the querying repo's `path` is dropped from the extra-store query — a
///   foreign-repo path must not earn (or lose) physical-proximity score.
///   Logical scope, which is repo-independent, still applies.
/// - **Audience is enforced.** A shared memory surfaces only when
///   [`audience_allows`] passes for `viewer_ids`, giving per-memory sharing
///   precision without a second copy.
///
/// **Parallelized:** the extra-store queries run concurrently (`join_all`); the
/// merge then folds them in the original engine order so dedup stays
/// deterministic regardless of which store finishes first (the project entry,
/// and among extras the earlier-listed store, wins a tie).
///
/// **Cross-store rerank equalization (P2):** when `equalize_cross_store_scores`
/// is set, a single cross-encoder pass re-scores the whole merged union with one
/// model-agnostic scorer after merging — the fix for stores embedded with
/// different models producing incomparable vector scores. The caller sets it
/// only on confirmed embedding-fingerprint drift
/// ([`cross_store_equalization_needed`](crate::ops::cross_store_equalization_needed));
/// the same-fingerprint fast path leaves it `false` and this is skipped. It
/// needs a query text signal and is best-effort (a rerank failure keeps the
/// per-store scores).
///
/// Best-effort by contract: a failed extra-store query is skipped (project
/// results still return) but its label is recorded in
/// [`ExtraStoresResult::unreadable`] and logged, matching the `include_global`
/// band it generalizes. The combined `total` counts only *visible*
/// (audience-passing) extra memories, so it never leaks the existence of
/// memories hidden from the viewer.
///
/// [`RetrievalQuery::skip_load`] is applied to the merged answer, not per
/// store: a store that dropped a skipped id before the merge would let
/// another store's lower-ranked memory into the cut in its place.
pub async fn query_memories_with_extra_stores<F, Fut>(
    engine: &RetrievalEngine,
    query: &RetrievalQuery,
    viewer_ids: &HashSet<String>,
    equalize_cross_store_scores: bool,
    extra_engines: F,
) -> Result<ExtraStoresResult>
where
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = Vec<(String, RetrievalEngine)>>,
{
    fan_in(
        engine,
        query,
        viewer_ids,
        equalize_cross_store_scores,
        None,
        extra_engines,
    )
    .await
}

/// [`query_memories_with_extra_stores`] for a query over many stores (the
/// network server's all-stores query): no engine reranks its own store, and
/// `reranker` reranks once, the top `rerank.top_n` of the merged answer
/// (with `engine`'s `[rerank]` settings), before the cut to `max_results`.
/// One cross-encoder pass instead of one per store; the stores' own
/// `[rerank]` settings are not read. The callers take each engine's
/// reranker off ([`RetrievalEngine::take_reranker`]) before calling.
pub async fn query_memories_with_extra_stores_reranked_once<F, Fut>(
    engine: &RetrievalEngine,
    query: &RetrievalQuery,
    viewer_ids: &HashSet<String>,
    equalize_cross_store_scores: bool,
    reranker: Option<std::sync::Arc<dyn crate::retrieval::reranker::Reranker>>,
    extra_engines: F,
) -> Result<ExtraStoresResult>
where
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = Vec<(String, RetrievalEngine)>>,
{
    fan_in(
        engine,
        query,
        viewer_ids,
        equalize_cross_store_scores,
        reranker,
        extra_engines,
    )
    .await
}

async fn fan_in<F, Fut>(
    engine: &RetrievalEngine,
    query: &RetrievalQuery,
    viewer_ids: &HashSet<String>,
    equalize_cross_store_scores: bool,
    rerank_once: Option<std::sync::Arc<dyn crate::retrieval::reranker::Reranker>>,
    extra_engines: F,
) -> Result<ExtraStoresResult>
where
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = Vec<(String, RetrievalEngine)>>,
{
    let mut query = query.clone();
    let skip = query.skip_load.take();
    let mut out = extra_stores_unskipped(
        engine,
        &query,
        viewer_ids,
        equalize_cross_store_scores,
        rerank_once,
        extra_engines,
    )
    .await?;
    if let Some(skip) = skip {
        out.result
            .memories
            .retain(|sm| !skip.contains(&sm.memory.id));
    }
    Ok(out)
}

async fn extra_stores_unskipped<F, Fut>(
    engine: &RetrievalEngine,
    query: &RetrievalQuery,
    viewer_ids: &HashSet<String>,
    equalize_cross_store_scores: bool,
    rerank_once: Option<std::sync::Arc<dyn crate::retrieval::reranker::Reranker>>,
    extra_engines: F,
) -> Result<ExtraStoresResult>
where
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = Vec<(String, RetrievalEngine)>>,
{
    let max = query.max_results.unwrap_or(10);
    // Link expansion is per query: resolve N once, from the querying
    // project, so every store expands with the same budget (a shared store's
    // own `[retrieval].expand_links` must not turn it on or off).
    let n = resolved_expand_links(engine, query);
    let query = &{
        let mut q = query.clone();
        q.expand_links = Some(n);
        q
    };
    // Over-fetch a deeper candidate pool from the EXTRA (shared) stores on every
    // fan-in — not only when equalizing. The audience filter (and any
    // equalization rerank) run *after* the per-store query returns, so a store
    // that returned only its top-`max` by score would let audience-visible
    // memories ranked below `max` be evicted by higher-scored hidden ones before
    // we ever filter (data-integrity review). A deeper pool lets the filter see
    // them; the final cut to `max` happens afterward. Bounded, never below
    // `max`. (The ideal fix is an index-level `audience` predicate pushed into
    // the store query — the LanceDB column exists — tracked as a follow-up.)
    // A viewer who sees every audience (the network server's one user)
    // loses nothing to the audience filter, so with no equalization the
    // deeper pool would only load and score files the cut drops.
    let extra_pool = if viewer_ids.contains(ALL_VIEWERS) && !equalize_cross_store_scores {
        max
    } else {
        max.saturating_mul(FANIN_OVERFETCH_FACTOR)
            .min(FANIN_OVERFETCH_CAP)
            .max(max)
    };

    // The primary (own project) store is never audience-filtered, so it only
    // needs the deeper pool when equalizing (to let the cross-encoder lift a
    // low-ranked own memory). Otherwise leave the caller's query untouched
    // (preserving `max_results`, including `None` → the engine default).
    let mut result = if equalize_cross_store_scores {
        let mut primary_query = query.clone();
        primary_query.max_results = Some(extra_pool);
        // Only the hits that can survive the cut to `max` expand.
        engine
            .query_expanding_from(&primary_query, Some(max))
            .await?
    } else {
        query_memories(engine, query).await?
    };

    let mut extras = extra_engines().await;
    // Score and expand every shared store with the querying project's graph
    // and usage knobs: they belong to the query, and a store scored by its
    // own (normally default) knobs would rank against the project's memories
    // on a different formula.
    for (_, e) in extras.iter_mut() {
        e.adopt_graph_knobs(engine.config());
    }
    if extras.is_empty() {
        // Nothing to fan in. If we over-fetched a deeper primary pool, trim it
        // back to `max` (no extras ⇒ no cross-store equalization to run).
        truncate_keeping_expansions(&mut result.memories, max);
        return Ok(ExtraStoresResult {
            result,
            unreadable: Vec::new(),
            owners: Default::default(),
        });
    }
    // Cross-repo: drop the repo-relative path so physical proximity isn't
    // scored against a foreign repo's file layout; over-fetch to `extra_pool`
    // (always) so the audience filter below has a deep enough candidate set.
    let mut extra_query = query.clone();
    extra_query.path = None;
    extra_query.max_results = Some(extra_pool);
    // Fan out concurrently; each future borrows its engine and the shared
    // query immutably, so they poll together without contention.
    // Each store over-fetches past `max`, but only its first `max` hits can
    // survive the merge, so only they spend the expansion budget.
    // Each store on its own task, so the scoring and parsing of the stores
    // run on every worker thread, not interleaved on this one. The engines
    // come back with their results; a panicked task is an unreadable store.
    let extra_query = std::sync::Arc::new(extra_query);
    let handles: Vec<_> = extras
        .into_iter()
        .map(|(label, e)| {
            let q = std::sync::Arc::clone(&extra_query);
            let task = tokio::spawn(async move {
                let r = e.query_expanding_from(&q, Some(max)).await;
                (e, r)
            });
            (label, task)
        })
        .collect();
    // Dropped with this future (a client that went away): the store
    // queries stop with it instead of running on detached.
    let _abort = AbortOnDrop(handles.iter().map(|(_, t)| t.abort_handle()).collect());
    let mut extras = Vec::with_capacity(handles.len());
    let mut extra_results = Vec::with_capacity(handles.len());
    let mut panicked = Vec::new();
    for (label, task) in handles {
        match task.await {
            Ok((e, r)) => {
                extras.push((label, e));
                extra_results.push(r);
            }
            Err(e) => {
                tracing::warn!(store = %label, error = %e, "shared store query task failed");
                panicked.push(label);
            }
        }
    }
    // Fold in original order so dedup/tie-breaking is independent of completion
    // order. Audience-filter BEFORE truncation, then merge to `extra_pool` so
    // the deeper visible set survives into the (optional) rerank and the final
    // cut to `max`.
    let mut unreadable = panicked;
    let mut owners: std::collections::HashMap<String, crate::ops::usage::StoreRef> =
        std::collections::HashMap::new();
    for ((label, extra_engine), extra_result) in extras.iter().zip(extra_results) {
        match extra_result {
            Ok(extra_result) => {
                result.dropped_below_threshold += extra_result.dropped_below_threshold;
                let mut visible: Vec<ScoredMemory> = extra_result
                    .memories
                    .into_iter()
                    .filter(|sm| audience_allows(&sm.memory, viewer_ids))
                    .collect();
                // The audience filter applies to expanded neighbours like any
                // result; a neighbour whose *hit* was hidden goes too.
                drop_orphaned_expansions(&mut visible);
                strip_hidden_evidence(extra_engine.store(), &mut visible, viewer_ids).await;
                let visible_count = visible.len();
                // `merge_scored_memories` keeps an entry already present, so
                // an id is this store's exactly when it was not there yet.
                {
                    let present: HashSet<&str> = result
                        .memories
                        .iter()
                        .map(|sm| sm.memory.id.as_str())
                        .collect();
                    let owner = crate::ops::usage::StoreRef::of(extra_engine.store());
                    for sm in visible
                        .iter()
                        .filter(|sm| !present.contains(sm.memory.id.as_str()))
                    {
                        owners.insert(sm.memory.id.clone(), owner.clone());
                    }
                }
                let duplicates = merge_scored_memories(&mut result.memories, visible, extra_pool);
                result.total += visible_count.saturating_sub(duplicates);
            }
            Err(e) => {
                // A corrupt/unreadable extra store — distinct from an empty one,
                // which returns Ok with no memories. Skip it (best-effort), but
                // record and log the failure rather than swallowing it.
                tracing::warn!(
                    store = %label,
                    error = %e,
                    "shared store query failed; skipping it in cross-store fan-in"
                );
                unreadable.push(label.clone());
            }
        }
    }

    // Each store applied rank mode's fallback on its own. Merged, a confident
    // result from any store makes every weak one noise.
    if query.mode == RetrievalMode::Rank {
        let fallback = query
            .rank_fallback
            .unwrap_or(engine.config().retrieval.rank_fallback);
        let removed = reconcile_rank_fallback(&mut result.memories, fallback);
        result.dropped_below_threshold += removed;
        result.total = result.total.saturating_sub(removed);
    }
    // Expansions the cuts below remove leave `total` too: every extra-store
    // one was counted by `visible_count`, and a primary one the engine added
    // on top of its total. (A primary neighbour that was also a cut tail
    // candidate of its store is then counted one short — declared.)
    let expansions_before = expansion_count(&result.memories);

    // P2: cross-store rerank equalization. Memories merged from stores embedded
    // with different models carry scores from different vector spaces, so their
    // relative ranking across the store boundary is arbitrary. A single
    // cross-encoder pass over the merged (over-fetched) union re-scores every
    // entry with one model-agnostic scorer and truncates to `max`, restoring a
    // comparable ranking. The caller sets `equalize_cross_store_scores` only
    // when a fingerprint actually differs (the same-fingerprint fast path leaves
    // it false), so this is off the common query path. It needs a query text
    // signal and is best-effort — a rerank failure (or no reranker configured)
    // keeps the per-store scores.
    let mut equalized = false;
    if equalize_cross_store_scores {
        if let Some(q) = query
            .query
            .as_deref()
            .map(str::trim)
            .filter(|q| !q.is_empty())
        {
            // Link-expanded neighbours stay out of the cross-encoder pass and
            // its cut to `max`: they are added on top of `max`, and a
            // neighbour must never take a direct slot or outrank its hit.
            let original = result.memories.clone();
            let (direct, expansions): (Vec<ScoredMemory>, Vec<ScoredMemory>) =
                std::mem::take(&mut result.memories)
                    .into_iter()
                    .partition(|sm| sm.score_breakdown.via.is_none());
            result.memories = direct;
            match engine.rerank_merged(q, &mut result.memories, max).await {
                Ok(true) => {
                    equalized = true;
                    result.retrieval_quality = format!("{}+equalized", result.retrieval_quality);
                    reattach_expansions(&mut result.memories, expansions);
                }
                Ok(false) => result.memories = original,
                Err(e) => {
                    result.memories = original;
                    tracing::warn!(
                        error = %e,
                        "cross-store rerank equalization failed; keeping per-store scores"
                    )
                }
            }
        }
    }
    // Extras always over-fetch to `extra_pool`, so the merged result can exceed
    // `max`. When equalization ran, `rerank_merged` already cut the direct
    // hits to `max` (and the neighbours were re-attached to the survivors);
    // otherwise trim back to the caller's `max` here.
    if !equalized {
        if let (Some(reranker), Some(q)) = (
            rerank_once.as_ref(),
            query
                .query
                .as_deref()
                .map(str::trim)
                .filter(|q| !q.is_empty()),
        ) {
            // Neighbours stay out of the pass, as in equalization, and
            // are re-attached under their hits' new scores.
            let (mut direct, expansions): (Vec<ScoredMemory>, Vec<ScoredMemory>) =
                std::mem::take(&mut result.memories)
                    .into_iter()
                    .partition(|sm| sm.score_breakdown.via.is_none());
            if let Err(e) = engine.rerank_top_n(reranker, q, &mut direct).await {
                tracing::warn!(error = %e, "all-stores rerank failed; keeping the merged scores");
            }
            result.memories = direct;
            reattach_expansions(&mut result.memories, expansions);
        }
        truncate_keeping_expansions(&mut result.memories, max);
    }
    // Every store's engine added up to `expand_links` neighbours of its own;
    // the caller asked for up to N in the answer, not N per store.
    cap_expansions(&mut result.memories, n);
    result.total = result
        .total
        .saturating_sub(expansions_before.saturating_sub(expansion_count(&result.memories)));
    let kept: HashSet<&str> = result
        .memories
        .iter()
        .map(|sm| sm.memory.id.as_str())
        .collect();
    owners.retain(|id, _| kept.contains(id.as_str()));

    Ok(ExtraStoresResult {
        result,
        unreadable,
        owners,
    })
}

/// Aborts its tasks when dropped. Aborting a finished task does nothing.
pub struct AbortOnDrop(pub Vec<tokio::task::AbortHandle>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        for h in &self.0 {
            h.abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retrieval::engine::ScoredMemory;
    use crate::scoring::ScoreBreakdown;
    use crate::types::{Memory, MemoryType, Provenance, Status, Visibility};

    fn scored(id: &str, score: f64) -> ScoredMemory {
        let now = chrono::Utc::now();
        ScoredMemory {
            memory: Memory {
                id: id.to_string(),
                type_: MemoryType::Decision,
                epistemic: MemoryType::Decision.default_epistemic(),
                valid_while: None,
                valid_from: None,
                invalidated_at: None,
                superseded_by: None,
                summary: format!("summary {id}"),
                title: None,
                content: format!("content {id}"),
                details: None,
                physical: vec![],
                logical: vec![],
                tags: vec![],
                criticality: 0.5,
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
                created_at: now,
                updated_at: now,
                accessed_at: now,
                expires_at: None,
                handoff: None,
                predecessors: vec![],
                successors: vec![],
                loaded_by_sessions: vec![],
                closed_at: None,
                closed_reason: None,
            },
            score,
            score_breakdown: ScoreBreakdown::default(),
        }
    }

    fn weak(id: &str, score: f64) -> ScoredMemory {
        let mut sm = scored(id, score);
        sm.score_breakdown.below_threshold = true;
        sm
    }

    #[test]
    fn reconcile_drops_weak_matches_when_any_store_is_confident() {
        let mut merged = vec![weak("a", 0.40), scored("b", 0.39), weak("c", 0.30)];
        let removed = reconcile_rank_fallback(&mut merged, 3);
        assert_eq!(removed, 2);
        assert_eq!(
            merged
                .iter()
                .map(|m| m.memory.id.as_str())
                .collect::<Vec<_>>(),
            vec!["b"]
        );
    }

    #[test]
    fn reconcile_keeps_the_best_fallback_when_nothing_is_confident() {
        let mut merged = vec![
            weak("a", 0.40),
            weak("b", 0.35),
            weak("c", 0.30),
            weak("d", 0.20),
        ];
        let removed = reconcile_rank_fallback(&mut merged, 3);
        assert_eq!(removed, 1);
        assert_eq!(merged.len(), 3);
        assert!(merged.iter().all(|m| m.score_breakdown.below_threshold));

        let mut empty: Vec<ScoredMemory> = vec![];
        assert_eq!(reconcile_rank_fallback(&mut empty, 3), 0);
    }

    #[test]
    fn merge_dedups_by_id_keeping_project_entry() {
        let mut project = vec![scored("shared", 0.2), scored("p1", 0.9)];
        let global = vec![scored("shared", 0.95), scored("g1", 0.4)];

        merge_scored_memories(&mut project, global, 10);

        // "shared" appears once; the project copy (score 0.2) is kept.
        let shared: Vec<_> = project.iter().filter(|m| m.memory.id == "shared").collect();
        assert_eq!(shared.len(), 1);
        assert_eq!(shared[0].score, 0.2);
        assert_eq!(project.len(), 3);
    }

    #[test]
    fn merge_sorts_desc_and_truncates() {
        let mut project = vec![scored("p1", 0.30)];
        let global = vec![scored("g1", 0.90), scored("g2", 0.10)];

        merge_scored_memories(&mut project, global, 2);

        assert_eq!(project.len(), 2);
        assert_eq!(project[0].memory.id, "g1"); // highest score first
        assert_eq!(project[1].memory.id, "p1");
    }

    #[test]
    fn merge_empty_global_is_noop_aside_from_sort_truncate() {
        let mut project = vec![scored("p1", 0.5), scored("p2", 0.9)];
        merge_scored_memories(&mut project, vec![], 10);
        assert_eq!(project.len(), 2);
        assert_eq!(project[0].memory.id, "p2");
    }

    #[test]
    fn merge_truncation_can_evict_project_entry_for_higher_global() {
        // With max=1, a higher-scoring global hit must displace the lower
        // project hit (proves truncation applies after the merge+sort).
        let mut project = vec![scored("p1", 0.10)];
        merge_scored_memories(&mut project, vec![scored("g1", 0.90)], 1);
        assert_eq!(project.len(), 1);
        assert_eq!(project[0].memory.id, "g1");
    }

    #[test]
    fn merge_with_max_zero_yields_empty() {
        let mut project = vec![scored("p1", 0.5)];
        merge_scored_memories(&mut project, vec![scored("g1", 0.9)], 0);
        assert!(project.is_empty());
    }

    fn viewer(ids: &[&str]) -> HashSet<String> {
        ids.iter().map(|s| s.to_string()).collect()
    }

    // End-to-end fan-in: a memory created in a real group store surfaces in a
    // subscribed project's query (filter mode, keyword-only — no embeddings),
    // and a per-memory `audience` restriction hides it from a non-listed
    // viewer while still showing it to a listed one. This exercises the N-way
    // fan-in the CLI/MCP query handlers drive, without any ML dependency.
    #[tokio::test]
    async fn extra_stores_fan_in_group_respects_audience() {
        use crate::retrieval::engine::{RetrievalEngine, RetrievalMode, RetrievalQuery};
        use crate::storage::{InMemoryRegistry, MemoryStore};
        use crate::types::{EngramConfig, Memory, MemoryType, Provenance};
        use tempfile::TempDir;

        // Querying project store (the viewer) — starts empty.
        let proj_dir = TempDir::new().unwrap();
        let proj_store = MemoryStore::init(proj_dir.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        let proj_id = proj_store.project_id.clone();

        // A real group store shared across projects.
        let gid = crate::storage::paths::compute_group_id("fan-in-audience-test");
        let group_store = MemoryStore::init_group(&gid).await.unwrap();

        // Group-wide memory (audience None) — visible to any subscriber.
        let open = Memory::new(
            MemoryType::Convention,
            "open widget convention",
            "the widget content is shared",
            Provenance::human(),
        );
        group_store.create(&open).await.unwrap();

        // Restricted memory (audience = a different project) — per-memory
        // precision: only a listed viewer may see it.
        let mut restricted = Memory::new(
            MemoryType::Convention,
            "restricted widget rule",
            "the widget content is restricted",
            Provenance::human(),
        );
        restricted.audience = Some(vec!["restricted-target-proj".to_string()]);
        group_store.create(&restricted).await.unwrap();
        drop(group_store);

        let mut config = EngramConfig::default();
        config.retrieval.relevance_threshold = 0.0; // keep all keyword candidates
        let proj_engine = RetrievalEngine::new(proj_store, config.clone());

        let query = RetrievalQuery {
            mode: RetrievalMode::Filter,
            query: Some("widget".to_string()),
            max_results: Some(10),
            ..Default::default()
        };

        // Viewer 1: only the project's own id (NOT the restricted audience).
        let viewer_plain: HashSet<String> = [proj_id.clone()].into_iter().collect();
        let cfg = config.clone();
        let gid1 = gid.clone();
        let result = query_memories_with_extra_stores(
            &proj_engine,
            &query,
            &viewer_plain,
            false,
            || async move {
                vec![(
                    gid1.clone(),
                    RetrievalEngine::new(MemoryStore::open_group(&gid1).await.unwrap(), cfg),
                )]
            },
        )
        .await
        .unwrap()
        .result;
        assert!(
            result
                .memories
                .iter()
                .any(|m| m.memory.summary.contains("open widget")),
            "group-wide (audience None) memory must surface for a subscriber"
        );
        assert!(
            !result
                .memories
                .iter()
                .any(|m| m.memory.summary.contains("restricted")),
            "audience-restricted memory must be hidden from a non-listed viewer"
        );

        // Viewer 2: carries the restricted audience id → now sees it.
        let viewer_listed: HashSet<String> = [proj_id, "restricted-target-proj".to_string()]
            .into_iter()
            .collect();
        let cfg2 = config.clone();
        let gid2 = gid.clone();
        let result2 = query_memories_with_extra_stores(
            &proj_engine,
            &query,
            &viewer_listed,
            false,
            || async move {
                vec![(
                    gid2.clone(),
                    RetrievalEngine::new(MemoryStore::open_group(&gid2).await.unwrap(), cfg2),
                )]
            },
        )
        .await
        .unwrap()
        .result;
        assert!(
            result2
                .memories
                .iter()
                .any(|m| m.memory.summary.contains("restricted")),
            "audience-restricted memory must surface for a listed viewer"
        );
    }

    /// Link expansion in a shared store goes through the same audience filter
    /// as every result: a hidden neighbour never appears, and a visible
    /// neighbour reached only through a *hidden* hit is dropped too (its
    /// `via.from` would name the hidden memory).
    #[tokio::test]
    async fn expansion_in_shared_store_respects_audience() {
        use crate::retrieval::engine::{RetrievalEngine, RetrievalMode, RetrievalQuery};
        use crate::storage::{InMemoryRegistry, MemoryStore};
        use crate::types::{
            EngramConfig, Link, LinkKind, LinkOrigin, Memory, MemoryType, Provenance,
        };
        use tempfile::TempDir;

        let proj_dir = TempDir::new().unwrap();
        let proj_store = MemoryStore::init(proj_dir.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        let proj_id = proj_store.project_id.clone();
        let gid = crate::storage::paths::compute_group_id("expand-audience-test");
        let group_store = MemoryStore::init_group(&gid).await.unwrap();

        let mk = |summary: &str, audience: Option<&str>| {
            let mut m = Memory::new(
                MemoryType::Convention,
                summary,
                format!("{summary} body"),
                Provenance::human(),
            );
            m.audience = audience.map(|a| vec![a.to_string()]);
            m
        };
        // Visible hit, with a visible and a hidden neighbour.
        let open_nb = mk("open neighbour note", None);
        let hidden_nb = mk("hidden neighbour note", Some("someone-else"));
        // Hidden hit whose only neighbour is visible.
        let orphan_nb = mk("orphan neighbour note", None);
        let mut hit = mk("gadget visible hit", None);
        hit.links = vec![
            Link::new(&open_nb.id, LinkKind::RelatedTo, LinkOrigin::Human),
            Link::new(&hidden_nb.id, LinkKind::Supports, LinkOrigin::Human),
        ];
        let mut hidden_hit = mk("gadget hidden hit", Some("someone-else"));
        hidden_hit.criticality = 0.9;
        hidden_hit.links = vec![Link::new(
            &orphan_nb.id,
            LinkKind::RelatedTo,
            LinkOrigin::Human,
        )];
        for m in [&open_nb, &hidden_nb, &orphan_nb, &hit, &hidden_hit] {
            group_store.create(m).await.unwrap();
        }
        drop(group_store);

        let config = EngramConfig::default();
        let proj_engine = RetrievalEngine::new(proj_store, config.clone());
        let query = RetrievalQuery {
            mode: RetrievalMode::Filter,
            query: Some("gadget".to_string()),
            max_results: Some(10),
            expand_links: Some(5),
            ..Default::default()
        };
        let viewer: HashSet<String> = [proj_id].into_iter().collect();
        let gid1 = gid.clone();
        let result =
            query_memories_with_extra_stores(&proj_engine, &query, &viewer, false, || async move {
                vec![(
                    gid1.clone(),
                    RetrievalEngine::new(MemoryStore::open_group(&gid1).await.unwrap(), config),
                )]
            })
            .await
            .unwrap()
            .result;
        let ids: Vec<&str> = result
            .memories
            .iter()
            .map(|m| m.memory.id.as_str())
            .collect();
        assert!(ids.contains(&hit.id.as_str()));
        assert!(
            ids.contains(&open_nb.id.as_str()),
            "visible neighbour is expanded: {ids:?}"
        );
        let open = result
            .memories
            .iter()
            .find(|m| m.memory.id == open_nb.id)
            .unwrap();
        assert_eq!(open.score_breakdown.via.as_ref().unwrap().from, hit.id);
        assert!(!ids.contains(&hidden_nb.id.as_str()), "hidden neighbour");
        assert!(!ids.contains(&hidden_hit.id.as_str()), "hidden hit");
        assert!(
            !ids.contains(&orphan_nb.id.as_str()),
            "a neighbour reached only through a hidden hit must not appear"
        );
    }

    /// The fan-in runs every shared store with the querying project's graph
    /// knobs and expansion budget (findings: a group's own default config
    /// silently turned expansion and the penalty off), and a shared result's
    /// `contradicted_by` / `supported_by` never names an audience-hidden
    /// memory.
    #[tokio::test]
    async fn shared_store_uses_project_knobs_and_hides_hidden_evidence() {
        use crate::retrieval::engine::{RetrievalEngine, RetrievalMode, RetrievalQuery};
        use crate::storage::{InMemoryRegistry, MemoryStore};
        use crate::types::{
            EngramConfig, Link, LinkKind, LinkOrigin, LinkStatus, Memory, MemoryType, Provenance,
        };
        use tempfile::TempDir;

        let proj_dir = TempDir::new().unwrap();
        let proj_store = MemoryStore::init(proj_dir.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        let proj_id = proj_store.project_id.clone();
        let gid = crate::storage::paths::compute_group_id("fan-in-knobs-test");
        let group_store = MemoryStore::init_group(&gid).await.unwrap();

        let mk = |summary: &str, audience: Option<&str>| {
            let mut m = Memory::new(
                MemoryType::Convention,
                summary,
                format!("{summary} body"),
                Provenance::human(),
            );
            m.audience = audience.map(|a| vec![a.to_string()]);
            m
        };
        let confirmed = |to: &str, kind: LinkKind| {
            let mut l = Link::new(to, kind, LinkOrigin::Human);
            l.status = LinkStatus::Confirmed;
            l
        };
        let neighbour = mk("plain neighbour note", None);
        let mut hit = mk("sprocket visible hit", None);
        hit.links = vec![confirmed(&neighbour.id, LinkKind::RelatedTo)];
        let mut open_contra = mk("open dissent note", None);
        open_contra.links = vec![confirmed(&hit.id, LinkKind::Contradicts)];
        let mut hidden_contra = mk("hidden dissent note", Some("someone-else"));
        hidden_contra.links = vec![confirmed(&hit.id, LinkKind::Contradicts)];
        let mut hidden_support = mk("hidden backing note", Some("someone-else"));
        hidden_support.links = vec![confirmed(&hit.id, LinkKind::Supports)];
        for m in [
            &neighbour,
            &hit,
            &open_contra,
            &hidden_contra,
            &hidden_support,
        ] {
            group_store.create(m).await.unwrap();
        }
        drop(group_store);

        // The project turns the knobs on; the group's engine keeps the
        // defaults (every knob off), as a group store's own config does.
        let mut project_config = EngramConfig::default();
        project_config.retrieval.expand_links = 3;
        project_config.retrieval.scoring.contradicts_penalty = 0.1;
        project_config.retrieval.scoring.supports_boost = 0.05;
        let proj_engine = RetrievalEngine::new(proj_store, project_config);
        let query = RetrievalQuery {
            mode: RetrievalMode::Filter,
            query: Some("sprocket".to_string()),
            max_results: Some(10),
            ..Default::default()
        };
        let viewer: HashSet<String> = [proj_id].into_iter().collect();
        let gid1 = gid.clone();
        let result =
            query_memories_with_extra_stores(&proj_engine, &query, &viewer, false, || async move {
                vec![(
                    gid1.clone(),
                    RetrievalEngine::new(
                        MemoryStore::open_group(&gid1).await.unwrap(),
                        EngramConfig::default(),
                    ),
                )]
            })
            .await
            .unwrap()
            .result;
        let got_hit = result
            .memories
            .iter()
            .find(|m| m.memory.id == hit.id)
            .expect("group hit surfaces");
        assert!(
            result
                .memories
                .iter()
                .any(|m| m.memory.id == neighbour.id && m.score_breakdown.via.is_some()),
            "the project's expand_links applies to the group store"
        );
        assert_eq!(
            got_hit.score_breakdown.contradicts_penalty,
            Some(0.1),
            "the project's contradicts_penalty applies to the group store"
        );
        assert_eq!(
            got_hit.score_breakdown.contradicted_by,
            vec![open_contra.id.clone()],
            "an audience-hidden contradicter is not named; a visible one is"
        );
        assert!(
            got_hit.score_breakdown.supported_by.is_empty(),
            "an audience-hidden supporter is not named"
        );
        // `total` counts what is shown: the hit and its one neighbour.
        assert_eq!(result.total, result.memories.len());
    }

    /// Two shared stores each expand up to N on their own; the fan-in caps
    /// the answer at N, and `total` must not keep counting the cut ones.
    #[tokio::test]
    async fn fan_in_total_drops_capped_expansions() {
        use crate::retrieval::engine::{RetrievalEngine, RetrievalMode, RetrievalQuery};
        use crate::storage::{InMemoryRegistry, MemoryStore};
        use crate::types::{
            EngramConfig, Link, LinkKind, LinkOrigin, LinkStatus, Memory, MemoryType, Provenance,
        };
        use tempfile::TempDir;

        let proj_dir = TempDir::new().unwrap();
        let proj_store = MemoryStore::init(proj_dir.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        let proj_id = proj_store.project_id.clone();
        let mut gids = Vec::new();
        for name in ["fan-in-total-a", "fan-in-total-b"] {
            let gid = crate::storage::paths::compute_group_id(name);
            let store = MemoryStore::init_group(&gid).await.unwrap();
            let nb = Memory::new(
                MemoryType::Convention,
                "plain neighbour note",
                "body",
                Provenance::human(),
            );
            let mut hit = Memory::new(
                MemoryType::Convention,
                format!("flange hit {name}"),
                "body",
                Provenance::human(),
            );
            let mut l = Link::new(&nb.id, LinkKind::RelatedTo, LinkOrigin::Human);
            l.status = LinkStatus::Confirmed;
            hit.links = vec![l];
            store.create(&nb).await.unwrap();
            store.create(&hit).await.unwrap();
            gids.push(gid);
        }
        let proj_engine = RetrievalEngine::new(proj_store, EngramConfig::default());
        let query = RetrievalQuery {
            mode: RetrievalMode::Filter,
            query: Some("flange".to_string()),
            max_results: Some(10),
            expand_links: Some(1),
            ..Default::default()
        };
        let viewer: HashSet<String> = [proj_id].into_iter().collect();
        let result =
            query_memories_with_extra_stores(&proj_engine, &query, &viewer, false, || async move {
                let mut v = Vec::new();
                for gid in gids {
                    let store = MemoryStore::open_group(&gid).await.unwrap();
                    v.push((gid, RetrievalEngine::new(store, EngramConfig::default())));
                }
                v
            })
            .await
            .unwrap()
            .result;
        assert_eq!(
            result
                .memories
                .iter()
                .filter(|m| m.score_breakdown.via.is_some())
                .count(),
            1
        );
        assert_eq!(result.memories.len(), 3, "two hits and one neighbour");
        assert_eq!(result.total, 3, "the capped neighbour is not counted");
    }

    fn via(id: &str, from: &str, score: f64) -> ScoredMemory {
        let mut sm = scored(id, score);
        sm.score_breakdown.via = Some(crate::scoring::LinkVia {
            from: from.to_string(),
            kind: crate::types::LinkKind::RelatedTo,
        });
        sm
    }

    #[test]
    fn truncate_keeps_expansions_of_surviving_hits() {
        let mut v = vec![
            scored("a", 0.9),
            via("na", "a", 0.45),
            scored("b", 0.8),
            via("nb", "b", 0.40),
            scored("c", 0.3),
        ];
        truncate_keeping_expansions(&mut v, 1);
        let ids: Vec<&str> = v.iter().map(|m| m.memory.id.as_str()).collect();
        assert_eq!(ids, vec!["a", "na"]);
    }

    #[test]
    fn truncate_without_expansions_is_plain_truncate() {
        let mut v = vec![scored("a", 0.9), scored("b", 0.8), scored("c", 0.3)];
        truncate_keeping_expansions(&mut v, 2);
        let ids: Vec<&str> = v.iter().map(|m| m.memory.id.as_str()).collect();
        assert_eq!(ids, vec!["a", "b"]);
    }

    #[test]
    fn expansions_are_capped_per_query_not_per_store() {
        // Two stores each expanded two neighbours; the caller asked for 2.
        let mut v = vec![
            scored("a", 0.9),
            via("na1", "a", 0.45),
            scored("b", 0.8),
            via("na2", "a", 0.42),
            via("nb1", "b", 0.40),
            via("nb2", "b", 0.30),
        ];
        cap_expansions(&mut v, 2);
        let ids: Vec<&str> = v.iter().map(|m| m.memory.id.as_str()).collect();
        assert_eq!(ids, vec!["a", "na1", "b", "na2"]);
        cap_expansions(&mut v, 0);
        let ids: Vec<&str> = v.iter().map(|m| m.memory.id.as_str()).collect();
        assert_eq!(ids, vec!["a", "b"]);
    }

    /// After a cross-store rerank of the direct hits, neighbours come back
    /// only for surviving hits, never above their hit.
    #[test]
    fn reattached_expansions_stay_below_their_reranked_hit() {
        // Reranked and cut to max = 2: b now leads, a dropped to 0.3, c cut.
        let mut v = vec![scored("b", 0.7), scored("a", 0.3)];
        reattach_expansions(
            &mut v,
            vec![
                via("na", "a", 0.45),
                via("nb", "b", 0.4),
                via("nc", "c", 0.35),
            ],
        );
        let got: Vec<(&str, f64)> = v.iter().map(|m| (m.memory.id.as_str(), m.score)).collect();
        assert_eq!(got, vec![("b", 0.7), ("nb", 0.4), ("a", 0.3), ("na", 0.3)]);
        assert_eq!(v[3].score_breakdown.final_score, 0.3);
    }

    #[test]
    fn orphaned_expansions_are_dropped() {
        let mut v = vec![scored("a", 0.9), via("na", "a", 0.4), via("nx", "x", 0.4)];
        drop_orphaned_expansions(&mut v);
        let ids: Vec<&str> = v.iter().map(|m| m.memory.id.as_str()).collect();
        assert_eq!(ids, vec!["a", "na"]);
    }

    // A corrupt/unreadable extra store must be *reported* (its label in
    // `unreadable`) rather than silently swallowed — and must NOT fail the whole
    // query: the project result and any healthy extra stores still come back.
    // This is the empty-vs-corrupt distinction on the query path (an empty store
    // returns Ok with no memories and is never reported).
    #[tokio::test]
    async fn extra_stores_corrupt_store_is_reported_not_fatal() {
        use crate::retrieval::engine::{RetrievalEngine, RetrievalMode, RetrievalQuery};
        use crate::storage::{InMemoryRegistry, MemoryStore};
        use crate::types::{EngramConfig, Memory, MemoryType, Provenance};
        use tempfile::TempDir;

        let proj_dir = TempDir::new().unwrap();
        let proj_store = MemoryStore::init(proj_dir.path(), &InMemoryRegistry::new())
            .await
            .unwrap();

        // A healthy group with one group-wide memory.
        let gid_ok = crate::storage::paths::compute_group_id("corrupt-test-healthy");
        let group_ok = MemoryStore::init_group(&gid_ok).await.unwrap();
        group_ok
            .create(&Memory::new(
                MemoryType::Convention,
                "healthy widget convention",
                "the widget content is healthy",
                Provenance::human(),
            ))
            .await
            .unwrap();
        drop(group_ok);

        // A "corrupt" group: initialize it, build its engine (open succeeds),
        // then delete its LanceDB directory out from under the open handle so
        // the subsequent query errors.
        let gid_bad = crate::storage::paths::compute_group_id("corrupt-test-broken");
        let _group_bad = MemoryStore::init_group(&gid_bad).await.unwrap();
        drop(_group_bad);

        let mut config = EngramConfig::default();
        config.retrieval.relevance_threshold = 0.0;
        let proj_engine = RetrievalEngine::new(proj_store, config.clone());

        let query = RetrievalQuery {
            mode: RetrievalMode::Filter,
            query: Some("widget".to_string()),
            max_results: Some(10),
            ..Default::default()
        };

        let viewer: HashSet<String> = HashSet::new();
        let cfg_ok = config.clone();
        let cfg_bad = config.clone();
        let gid_ok_c = gid_ok.clone();
        let gid_bad_c = gid_bad.clone();
        let outcome =
            query_memories_with_extra_stores(&proj_engine, &query, &viewer, false, || async move {
                let ok_engine =
                    RetrievalEngine::new(MemoryStore::open_group(&gid_ok_c).await.unwrap(), cfg_ok);
                let bad_engine = RetrievalEngine::new(
                    MemoryStore::open_group(&gid_bad_c).await.unwrap(),
                    cfg_bad,
                );
                // Corrupt the bad group after its engine is built.
                let bad_lance = crate::storage::paths::group_lancedb_dir(&gid_bad_c).unwrap();
                let _ = std::fs::remove_dir_all(&bad_lance);
                std::fs::write(&bad_lance, b"not a directory").unwrap();
                vec![
                    (gid_ok_c.clone(), ok_engine),
                    (gid_bad_c.clone(), bad_engine),
                ]
            })
            .await
            .unwrap();

        // The healthy group's memory still surfaces...
        assert!(
            outcome
                .result
                .memories
                .iter()
                .any(|m| m.memory.summary.contains("healthy widget")),
            "a healthy extra store must still merge in despite a sibling being corrupt"
        );
        // ...and the corrupt group is reported, not swallowed.
        assert!(
            outcome.unreadable.contains(&gid_bad),
            "a corrupt extra store must be reported in `unreadable`, got {:?}",
            outcome.unreadable
        );
        assert!(
            !outcome.unreadable.contains(&gid_ok),
            "the healthy store must not be reported unreadable"
        );
    }

    // Regression for the P2 review: equalization must be able to lift a memory
    // that ranked BELOW `max` under the incomparable per-store scores. That only
    // works if the fan-in over-fetches a deeper pool when equalizing (otherwise
    // the good memory is truncated away before the cross-encoder ever sees it).
    // A deterministic marker reranker on the project engine scores the marked
    // memory highest; without the over-fetch the marked memory (lowest prior
    // score, rank > max) would never reach the rerank.
    #[tokio::test]
    async fn equalization_lifts_a_sub_max_memory_via_overfetch() {
        use crate::retrieval::engine::{RetrievalEngine, RetrievalMode, RetrievalQuery};
        use crate::retrieval::reranker::{RerankScore, Reranker};
        use crate::storage::{InMemoryRegistry, MemoryStore};
        use crate::types::{EngramConfig, Memory, MemoryType, Provenance};
        use tempfile::TempDir;

        struct MarkerReranker;
        #[async_trait::async_trait]
        impl Reranker for MarkerReranker {
            async fn rerank(&self, _q: &str, docs: &[String]) -> anyhow::Result<Vec<RerankScore>> {
                Ok(docs
                    .iter()
                    .enumerate()
                    .map(|(index, d)| RerankScore {
                        index,
                        score: if d.contains("LIFTME") { 12.0 } else { -12.0 },
                    })
                    .collect())
            }
        }

        let proj_dir = TempDir::new().unwrap();
        let proj_store = MemoryStore::init(proj_dir.path(), &InMemoryRegistry::new())
            .await
            .unwrap();

        // Group store: six high-criticality fillers rank above `max`, and one
        // low-criticality marked memory ranks below it.
        let gid = crate::storage::paths::compute_group_id("overfetch-equalize-test");
        let group = MemoryStore::init_group(&gid).await.unwrap();
        for i in 0..6 {
            let mut m = Memory::new(
                MemoryType::Convention,
                format!("widget filler {i}"),
                "widget content",
                Provenance::human(),
            );
            m.criticality = 0.9;
            group.create(&m).await.unwrap();
        }
        let mut winner = Memory::new(
            MemoryType::Convention,
            "widget LIFTME winner",
            "widget content",
            Provenance::human(),
        );
        winner.criticality = 0.05;
        group.create(&winner).await.unwrap();
        drop(group);

        let mut config = EngramConfig::default();
        config.retrieval.relevance_threshold = 0.0;
        config.rerank.enabled = true;
        config.rerank.weight = 1.0;

        let proj_engine = RetrievalEngine::new(proj_store, config.clone())
            .with_reranker(std::sync::Arc::new(MarkerReranker));

        let query = RetrievalQuery {
            mode: RetrievalMode::Filter,
            query: Some("widget".to_string()),
            max_results: Some(3), // marked memory ranks ~7th → excluded without over-fetch
            ..Default::default()
        };
        let viewer: HashSet<String> = HashSet::new();
        let cfg = config.clone();
        let gid_c = gid.clone();
        // equalize = true: the fan-in over-fetches, so the marked memory is in
        // the merged pool for the cross-encoder to lift.
        let outcome =
            query_memories_with_extra_stores(&proj_engine, &query, &viewer, true, || async move {
                vec![(
                    gid_c.clone(),
                    RetrievalEngine::new(MemoryStore::open_group(&gid_c).await.unwrap(), cfg),
                )]
            })
            .await
            .unwrap();

        assert!(
            outcome
                .result
                .memories
                .first()
                .is_some_and(|m| m.memory.summary.contains("LIFTME")),
            "over-fetch + equalization must surface and lift the sub-`max` marked memory; got: {:?}",
            outcome
                .result
                .memories
                .iter()
                .map(|m| m.memory.summary.clone())
                .collect::<Vec<_>>()
        );
        assert!(
            outcome.result.retrieval_quality.contains("+equalized"),
            "retrieval_quality must record that equalization ran"
        );
        assert!(
            outcome.result.memories.len() <= 3,
            "final result must be truncated to max"
        );
    }

    /// The all-stores form reranks once, over the merged answer, with the
    /// reranker it was handed: the stores' engines rerank nothing.
    #[tokio::test]
    async fn reranked_once_reranks_the_merged_answer_once() {
        use crate::retrieval::engine::{RetrievalEngine, RetrievalMode, RetrievalQuery};
        use crate::retrieval::reranker::{RerankScore, Reranker};
        use crate::storage::{InMemoryRegistry, MemoryStore};
        use crate::types::{EngramConfig, Memory, MemoryType, Provenance};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        use tempfile::TempDir;

        struct CountingReranker(AtomicUsize);
        #[async_trait::async_trait]
        impl Reranker for CountingReranker {
            async fn rerank(&self, _q: &str, docs: &[String]) -> anyhow::Result<Vec<RerankScore>> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok(docs
                    .iter()
                    .enumerate()
                    .map(|(index, d)| RerankScore {
                        index,
                        score: if d.contains("LIFTME") { 12.0 } else { -12.0 },
                    })
                    .collect())
            }
        }

        let proj_dir = TempDir::new().unwrap();
        let proj_store = MemoryStore::init(proj_dir.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        let mut own = Memory::new(
            MemoryType::Convention,
            "widget primary",
            "widget content",
            Provenance::human(),
        );
        own.criticality = 0.9;
        proj_store.create(&own).await.unwrap();

        let gid = crate::storage::paths::compute_group_id("rerank-once-test");
        let group = MemoryStore::init_group(&gid).await.unwrap();
        for i in 0..3 {
            let mut m = Memory::new(
                MemoryType::Convention,
                format!("widget filler {i}"),
                "widget content",
                Provenance::human(),
            );
            m.criticality = 0.9;
            group.create(&m).await.unwrap();
        }
        let mut marked = Memory::new(
            MemoryType::Convention,
            "widget LIFTME marked",
            "widget content",
            Provenance::human(),
        );
        marked.criticality = 0.05;
        group.create(&marked).await.unwrap();
        drop(group);

        let mut config = EngramConfig::default();
        config.retrieval.relevance_threshold = 0.0;
        config.rerank.enabled = true;
        config.rerank.weight = 1.0;
        let reranker = Arc::new(CountingReranker(AtomicUsize::new(0)));
        let proj_engine = RetrievalEngine::new(proj_store, config.clone());
        let query = RetrievalQuery {
            mode: RetrievalMode::Filter,
            query: Some("widget".to_string()),
            max_results: Some(5),
            ..Default::default()
        };
        let viewer: HashSet<String> = [ALL_VIEWERS.to_string()].into_iter().collect();
        let cfg = config.clone();
        let gid_c = gid.clone();
        let outcome = query_memories_with_extra_stores_reranked_once(
            &proj_engine,
            &query,
            &viewer,
            false,
            Some(reranker.clone() as Arc<dyn Reranker>),
            || async move {
                vec![(
                    gid_c.clone(),
                    RetrievalEngine::new(MemoryStore::open_group(&gid_c).await.unwrap(), cfg),
                )]
            },
        )
        .await
        .unwrap();

        let summaries: Vec<String> = outcome
            .result
            .memories
            .iter()
            .map(|m| m.memory.summary.clone())
            .collect();
        assert_eq!(reranker.0.load(Ordering::SeqCst), 1, "{summaries:?}");
        assert!(
            summaries.first().is_some_and(|s| s.contains("LIFTME")),
            "the merged rerank must lift the marked memory: {summaries:?}"
        );
        assert_eq!(summaries.len(), 5, "{summaries:?}");
    }

    // Regression (data-integrity review): an audience-VISIBLE memory ranked
    // below `max` must still surface even when higher-scored audience-HIDDEN
    // memories would fill the top-`max`. This only holds if the fan-in
    // over-fetches the extra store deeply enough that the audience filter runs
    // before the cut to `max` (not after a top-`max`-by-score truncation).
    #[tokio::test]
    async fn audience_visible_memory_below_max_still_surfaces() {
        use crate::retrieval::engine::{RetrievalEngine, RetrievalMode, RetrievalQuery};
        use crate::storage::{InMemoryRegistry, MemoryStore};
        use crate::types::{EngramConfig, Memory, MemoryType, Provenance};
        use tempfile::TempDir;

        let proj_dir = TempDir::new().unwrap();
        let proj_store = MemoryStore::init(proj_dir.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        let proj_id = proj_store.project_id.clone();

        let gid = crate::storage::paths::compute_group_id("audience-truncation-test");
        let group = MemoryStore::init_group(&gid).await.unwrap();
        // 15 HIGH-criticality memories hidden from the viewer (audience = a
        // project the viewer is not) — these dominate the score order.
        for i in 0..15 {
            let mut m = Memory::new(
                MemoryType::Convention,
                format!("widget hidden {i}"),
                "widget content",
                Provenance::human(),
            );
            m.criticality = 0.9;
            m.audience = Some(vec!["someone-else".to_string()]);
            group.create(&m).await.unwrap();
        }
        // 1 LOW-criticality memory visible to everyone (audience = None) — it
        // ranks well below `max` by score.
        let mut visible = Memory::new(
            MemoryType::Convention,
            "widget public note",
            "widget content",
            Provenance::human(),
        );
        visible.criticality = 0.05;
        group.create(&visible).await.unwrap();
        drop(group);

        let mut config = EngramConfig::default();
        config.retrieval.relevance_threshold = 0.0;
        let proj_engine = RetrievalEngine::new(proj_store, config.clone());

        let query = RetrievalQuery {
            mode: RetrievalMode::Filter,
            query: Some("widget".to_string()),
            max_results: Some(5), // the public note ranks ~16th by score
            ..Default::default()
        };
        // Viewer is only the project itself — NOT "someone-else".
        let viewer: HashSet<String> = [proj_id].into_iter().collect();
        let cfg = config.clone();
        let gid_c = gid.clone();
        let outcome =
            query_memories_with_extra_stores(&proj_engine, &query, &viewer, false, || async move {
                vec![(
                    gid_c.clone(),
                    RetrievalEngine::new(MemoryStore::open_group(&gid_c).await.unwrap(), cfg),
                )]
            })
            .await
            .unwrap();

        assert!(
            outcome
                .result
                .memories
                .iter()
                .any(|m| m.memory.summary.contains("widget public note")),
            "the audience-visible memory must surface despite ranking below max; got: {:?}",
            outcome
                .result
                .memories
                .iter()
                .map(|m| m.memory.summary.clone())
                .collect::<Vec<_>>()
        );
        assert!(
            !outcome
                .result
                .memories
                .iter()
                .any(|m| m.memory.summary.contains("hidden")),
            "no audience-hidden memory may leak to the viewer"
        );
        assert!(
            outcome.result.memories.len() <= 5,
            "result truncated to max"
        );
    }

    #[test]
    fn audience_none_is_visible_to_any_viewer() {
        let m = scored("x", 0.5).memory; // audience defaults to None
        assert!(m.audience.is_none());
        assert!(audience_allows(&m, &viewer(&[])));
        assert!(audience_allows(&m, &viewer(&["projA"])));
    }

    #[test]
    fn audience_some_requires_project_or_group_membership() {
        let mut m = scored("x", 0.5).memory;
        m.audience = Some(vec!["projA".to_string(), "__g_grpx".to_string()]);

        // Own project id in the audience → visible.
        assert!(audience_allows(&m, &viewer(&["projA"])));
        // A subscribed group in the audience → visible (viewer_ids carries the
        // project's own id plus every group it subscribes to).
        assert!(audience_allows(&m, &viewer(&["projB", "__g_grpx"])));
        // Neither the viewer's project nor any subscribed group is listed →
        // hidden. Per-memory precision: not everyone in the store sees it.
        assert!(!audience_allows(&m, &viewer(&["projB", "__g_other"])));
        // No identity at all → hidden.
        assert!(!audience_allows(&m, &viewer(&[])));
    }

    /// The owner's all-projects view sees every memory, whatever its
    /// audience, and naming `*` in an audience grants nobody else anything.
    #[test]
    fn all_viewers_sees_every_audience() {
        let mut m = scored("x", 0.5).memory;
        m.audience = Some(vec!["projA".to_string()]);
        assert!(audience_allows(&m, &viewer(&[ALL_VIEWERS])));
        m.audience = Some(vec![ALL_VIEWERS.to_string()]);
        assert!(!audience_allows(&m, &viewer(&["projB"])));
    }
}
