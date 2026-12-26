//! Memory compression operations.
//!
//! Provides two functions:
//! - `compress_candidates` — lists memories eligible for compression
//! - `compress_apply` — creates a summary memory that supersedes the given sources

use crate::ops::{create_memory, CreateParams};
use crate::storage::MemoryStore;
use crate::title::TitleStrategy;
use crate::types::{MemoryType, Provenance, Visibility};
use anyhow::{bail, Result};
use fearless_simd::{dispatch, prelude::*, Level};
use serde::Serialize;

/// A memory eligible for compression.
#[derive(Debug, Clone, Serialize)]
pub struct CompressCandidate {
    pub id: String,
    #[serde(rename = "type")]
    pub type_: String,
    pub summary: String,
    pub criticality: f64,
}

/// Result of listing compression candidates.
#[derive(Debug, Serialize)]
pub struct CompressCandidatesResult {
    pub candidates: Vec<CompressCandidate>,
    pub total: usize,
    pub threshold: f64,
}

/// Result of applying compression.
#[derive(Debug, Serialize)]
pub struct CompressApplyResult {
    pub new_id: String,
    /// Number of source memories the summary supersedes (always
    /// `source_ids.len()` — the `supersedes` list on the new memory).
    pub superseded_count: usize,
    /// Source IDs that were already gone when deletion ran (deleted
    /// concurrently after validation). The summary memory is still valid;
    /// its `supersedes` may reference these missing IDs, which is harmless —
    /// `supersedes` is informational metadata and is never dereferenced.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub skipped_sources: Vec<String>,
}

/// List memories eligible for compression based on criticality threshold and scope.
pub async fn compress_candidates(
    store: &MemoryStore,
    scope: Option<&str>,
    threshold: Option<f64>,
) -> Result<CompressCandidatesResult> {
    let entries = store.list_filterable_here().await?;
    let threshold = threshold.unwrap_or(0.4);

    let candidates: Vec<CompressCandidate> = entries
        .iter()
        .filter(|e| {
            if let Some(scope) = scope {
                e.logical.iter().any(|s| s == scope) || e.physical.iter().any(|p| p == scope)
            } else {
                true
            }
        })
        .filter(|e| e.criticality <= threshold)
        // A handoff is a note for the next session with its own life cycle
        // (open, continued, closed); compressing it would leave it open and
        // invalidated, which nothing ever clears.
        .filter(|e| !e.type_.keeps_own_lifecycle())
        .map(|e| CompressCandidate {
            id: e.id.clone(),
            type_: e.type_.as_str().to_string(),
            summary: e.summary.clone(),
            criticality: e.criticality,
        })
        .collect();

    let total = candidates.len();
    Ok(CompressCandidatesResult {
        candidates,
        total,
        threshold,
    })
}

/// Parameters for applying compression (mirrors `CreateParams`/`UpdateParams`).
pub struct CompressApplyParams {
    pub source_ids: Vec<String>,
    pub summary: String,
    pub content: String,
    pub scope: Option<Vec<String>>,
    pub tags: Option<Vec<String>>,
    /// Forwarded to `create_memory` for the replacement summary — see there.
    pub embed_async: bool,
}

/// Create a summary memory that supersedes the given source memories.
///
/// The new memory is created as type Context with provenance agent("compress").
/// The caller (typically an LLM agent) provides the summary and content.
///
/// `engine` embeds the replacement memory: compression invalidates sources
/// that had vectors (default retrieval excludes them), so leaving the
/// consolidated summary UN-embedded would make exactly the compressed
/// knowledge invisible to semantic search until a manual reindex. Pass the
/// same engine the front-end uses for `create`.
/// The audience a consolidated memory should carry when it supersedes
/// `sources` in a shared (group/global) store.
///
/// Safe-by-construction — it never widens visibility beyond the union of the
/// sources' explicitly-listed audiences. If every source is unrestricted
/// (`audience == None`), the result is `None` (whole-group). If any source is
/// restricted, the result is the union of the restricted audiences; an
/// unrestricted source contributes nothing, so consolidating a public source
/// with a restricted one *over-restricts* the summary rather than re-publishing
/// the restricted content store-wide. Returns `None` on a project-local store
/// (audience is inert there), so consolidation outside a shared store is
/// unchanged.
fn consolidated_audience(
    store: &MemoryStore,
    sources: &[crate::types::Memory],
) -> Option<Vec<String>> {
    if !(store.is_group() || store.is_global()) {
        return None;
    }
    let mut union: Vec<String> = Vec::new();
    for s in sources {
        if let Some(list) = &s.audience {
            for id in list {
                if !union.contains(id) {
                    union.push(id.clone());
                }
            }
        }
    }
    (!union.is_empty()).then_some(union)
}

/// Records `created` for the new memory and `merged` (with `related_id` =
/// the new id) for each source still present, all from `surface`.
pub async fn compress_apply(
    store: &MemoryStore,
    params: CompressApplyParams,
    engine: Option<&crate::retrieval::engine::RetrievalEngine>,
    surface: super::usage::Surface,
) -> Result<CompressApplyResult> {
    let CompressApplyParams {
        source_ids,
        summary,
        content,
        scope,
        tags,
        embed_async,
    } = params;
    if source_ids.is_empty() {
        bail!("source_ids must not be empty");
    }

    // Validate all source IDs exist (single dir scan, no file reads),
    // immediately before creating the summary. This cannot be transactional
    // (no cross-file transactions exist), but keeping the check adjacent to
    // the create shrinks the window in which a source can vanish unnoticed.
    let existing = store
        .batch_exists(&source_ids)
        .await
        .map_err(|e| anyhow::anyhow!("Failed to check source IDs: {}", e))?;
    for id in &source_ids {
        if !existing.contains(id.as_str()) {
            bail!("Source memory not found: {}", id);
        }
    }
    let sources = store.get_batch(&source_ids).await?;
    if let Some((id, m)) = sources.iter().find(|(_, m)| m.type_.keeps_own_lifecycle()) {
        if m.type_.is_known() {
            bail!("{id} is a handoff: handoffs are closed with `handoff close`, not compressed");
        }
        bail!(
            "{id} has type {}, which this version does not know: it is not compressed",
            m.type_.as_str()
        );
    }
    // The summary supersedes (names) every source, so it takes their
    // visibility: personal sources get a personal summary. A project store's
    // shared files are committed and must never name a personal memory, so
    // a set mixing the two is refused there, naming the split to make.
    let personal: Vec<&str> = sources
        .iter()
        .filter(|(_, m)| m.visibility == Visibility::Personal)
        .map(|(id, _)| id.as_str())
        .collect();
    let visibility = if !personal.is_empty() && personal.len() == sources.len() {
        Visibility::Personal
    } else {
        if !personal.is_empty() && !store.is_group() && !store.is_global() {
            bail!(
                "cannot compress shared and personal memories into one summary: a shared \
                 summary is committed with the repository and would name the personal \
                 memor{} {}. Compress the personal and the shared memories separately.",
                if personal.len() == 1 { "y" } else { "ies" },
                personal.join(", ")
            );
        }
        Visibility::Shared
    };

    let superseded_count = source_ids.len();

    // On a shared store, carry a safe (never-widening) audience from the sources
    // so consolidating an audience-restricted memory doesn't re-publish it to
    // the whole group. No-op (None) on a project-local store, so the common path
    // pays no extra reads.
    let audience = if store.is_group() || store.is_global() {
        // One batched read: the file already uses `batch_exists` on this exact
        // list a few lines up, so a per-id `get` loop here was gratuitous.
        //
        // The completeness check is NOT optional. `consolidated_audience`
        // unions the sources' restricted audiences, so a source silently
        // dropped from the batch (unreadable file — `get_batch` warns and
        // skips) would contribute nothing and the summary would end up LESS
        // restricted than its evidence. That is precisely the widening
        // `consolidated_audience` is documented never to do, so a short batch
        // has to fail the way the per-id `get(...)?` it replaced did.
        let refs: Vec<&str> = source_ids.iter().map(String::as_str).collect();
        let loaded = store.get_batch(&refs).await?;
        if loaded.len() != source_ids.len() {
            let missing: Vec<&str> = {
                let got: std::collections::HashSet<&str> =
                    loaded.iter().map(|(id, _)| id.as_str()).collect();
                source_ids
                    .iter()
                    .map(String::as_str)
                    .filter(|id| !got.contains(id))
                    .collect()
            };
            bail!(
                "Cannot compute the consolidated audience: source memor{} {} could not be read. \
                 Refusing to proceed — a partial read would produce a summary visible more \
                 widely than its sources.",
                if missing.len() == 1 { "y" } else { "ies" },
                missing.join(", ")
            );
        }
        let mems: Vec<crate::types::Memory> = loaded.into_iter().map(|(_, m)| m).collect();
        consolidated_audience(store, &mems)
    } else {
        None
    };

    let result = create_memory(
        store,
        CreateParams {
            type_: MemoryType::Context,
            content,
            summary,
            title: None,
            physical: vec!["/".to_string()],
            logical: scope.unwrap_or_default(),
            tags: tags.unwrap_or_default(),
            criticality: 0.5,
            confidence: 0.8,
            details: None,
            visibility,
            provenance: Provenance::agent("compress"),
            supersedes: source_ids.clone(),
            audience,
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
            title_strategy: TitleStrategy::None,
            embed_async,
        },
        engine,
        surface,
    )
    .await?;

    // Sources are INVALIDATED, not deleted (§2.4 writer 3): `create_memory`
    // already closed each live source's validity window (`invalidated_at =
    // now`, `superseded_by = <summary id>`) via its supersession pass. The
    // files stay on disk — queryable under `include_invalidated`, purged
    // eventually by gc's retention rule. Here we verify the outcome so
    // partial failures surface exactly like the old delete loop did:
    // - a source that vanished concurrently is skipped and reported in
    //   `skipped_sources`;
    // - a source still live (its window-close failed, e.g. I/O) is recorded,
    //   the REMAINING sources are still checked, and a partial-failure error
    //   listing the un-invalidated IDs (and the new memory's ID) is returned
    //   so the user can re-run. The summary memory remains valid either way.
    let Verified {
        memories: verified,
        skipped: skipped_sources,
        failed: failed_sources,
    } = verify_closed(store, &source_ids).await?;

    // "Closed by this compress": invalidated *and* superseded by the new
    // summary. A source another memory had already superseded is not a
    // failure (above), but it was not merged here and its edges are not ours
    // to move.
    let closed_here = |m: &crate::types::Memory| {
        m.is_invalidated() && m.superseded_by.as_deref() == Some(result.id.as_str())
    };

    if super::usage::usage_enabled(store).await {
        // Only sources this compress actually closed: one whose
        // invalidation failed is still active and was not merged.
        for id in source_ids
            .iter()
            .filter(|id| verified.get(*id).is_some_and(closed_here))
        {
            super::usage::record_resolved(
                store,
                id,
                super::usage::UsageKind::Merged,
                surface,
                Some(&result.id),
            );
        }
    }

    // Edges (schema 0.9.0): the closed sources' outbound edges move onto the
    // summary, edges between sources are absorbed, and inbound edges resolve
    // through each source's `superseded_by` (see `links::carry_links_onto`).
    // Only sources this compress actually closed — a still-active one keeps
    // its edges, like it keeps everything else.
    let closed: Vec<crate::types::Memory> = source_ids
        .iter()
        .filter_map(|id| verified.get(id).filter(|m| closed_here(m)).cloned())
        .collect();
    super::links::carry_links_onto(store, &result.id, &closed).await;

    if !failed_sources.is_empty() {
        bail!(not_all_closed(&result.id, &failed_sources));
    }

    Ok(CompressApplyResult {
        new_id: result.id,
        superseded_count,
        skipped_sources,
    })
}

/// The sources of a compress, read again after the summary closed them.
struct Verified {
    memories: std::collections::HashMap<String, crate::types::Memory>,
    /// No file any more: deleted meanwhile.
    skipped: Vec<String>,
    /// Still active or unreadable, each with the reason.
    failed: Vec<String>,
}

async fn verify_closed(store: &MemoryStore, source_ids: &[String]) -> Result<Verified> {
    let mut skipped = Vec::new();
    let mut failed: Vec<String> = Vec::new();
    // One batched read rather than a `get` (full directory scan) per source.
    //
    // `get_batch` drops unreadable files with a warning, so "absent from the
    // map" alone cannot distinguish a source that was concurrently deleted
    // (benign — skip) from one whose file is corrupt or unreadable (a real
    // failure the caller must be told about so it can re-run). The per-id loop
    // this replaced drew that line via `Err(NotFound)` vs `Err(other)`.
    // `batch_exists` restores it in one extra directory scan: a source with no
    // file on disk is gone, one whose file is present but did not load is a
    // failure.
    let verify_refs: Vec<&str> = source_ids.iter().map(String::as_str).collect();
    let on_disk = store
        .batch_exists(&verify_refs)
        .await
        .map_err(|e| anyhow::anyhow!("Failed to re-check source IDs: {}", e))?;
    let memories: std::collections::HashMap<String, crate::types::Memory> =
        store.get_batch(&verify_refs).await?.into_iter().collect();
    for id in source_ids {
        match memories.get(id) {
            None if !on_disk.contains(id.as_str()) => skipped.push(id.clone()),
            // File present but did not load — corrupt, unreadable, or replaced
            // by something that is not a memory file.
            None => failed.push(format!("{} (unreadable)", id)),
            // Invalidated — by this compress or an earlier writer; either
            // way the window is closed.
            Some(m) if m.is_invalidated() => {}
            Some(_) => failed.push(format!("{} (still active)", id)),
        }
    }
    Ok(Verified {
        memories,
        skipped,
        failed,
    })
}

fn not_all_closed(summary_id: &str, failed: &[String]) -> String {
    format!(
        "Compressed memory {summary_id} was created, but {} source memor{} could not be \
         invalidated: {}. \
         Re-run compress, or invalidate the listed memories yourself (CLI: \
         `engramdb update <id> --invalidate`; MCP: `resolve` with `action: \"invalidate\"`); \
         the compressed memory is valid and supersedes them.",
        failed.len(),
        if failed.len() == 1 { "y" } else { "ies" },
        failed.join(", ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::InMemoryRegistry;
    use crate::types::{Memory, MemoryType, Provenance, ProvenanceSource, Visibility};
    use tempfile::TempDir;

    async fn setup_store() -> (TempDir, MemoryStore) {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();
        (temp_dir, store)
    }

    /// Deterministic pseudo-random vector at the embedding dimension.
    fn synth_vector(seed: u64, dims: usize) -> Vec<f32> {
        let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (0..dims)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((state >> 33) as f32 / (1u32 << 31) as f32) - 0.5
            })
            .collect()
    }

    /// The whole justification for the fast path: it has to compute the same
    /// number the straightforward version does.
    ///
    /// Tolerance is 1e-5 because the fast path accumulates in `f32` across
    /// eight lanes while the reference accumulates in `f64` — the results are
    /// equal in exact arithmetic and differ only in rounding. Includes a
    /// length that is not a multiple of `DOT_LANES` (385) so the scalar
    /// remainder tail is covered, and the odd sizes around the lane boundary.
    #[test]
    fn dot_unit_agrees_with_cosine() {
        for dims in [1, 7, 8, 9, 15, 16, 384, 385, 768] {
            for seed in 0..8u64 {
                let a = synth_vector(seed * 2, dims);
                let b = synth_vector(seed * 2 + 1, dims);
                let reference = cosine(&a, &b);
                let fast = dot_unit(&l2_normalized(&a), &l2_normalized(&b));
                assert!(
                    (reference - fast).abs() < 1e-5,
                    "dims={dims} seed={seed}: reference {reference} vs fast {fast}"
                );
            }
        }
    }

    /// The dispatched kernel must agree with the scalar reference. Lengths
    /// deliberately straddle the 4/8/16-element strides so the tail loop after
    /// `chunks_exact` is exercised, including inputs shorter than one vector.
    ///
    /// **This covers one SIMD level: whichever this host has.** When the
    /// backends were hand-written they could be called directly, so a single
    /// run checked all of them. `fearless_simd`'s `dispatch!` normalises *up*
    /// to the best level the CPU supports and offers no runtime way down
    /// (`Level::__dispatch_target`), so the lower levels are now only
    /// reachable by rebuilding. A developer box and CI both run AVX2 or
    /// better, which would leave SSE2 — what every pre-Haswell CPU and every
    /// AVX2-masking VM executes — compiled, shipped and never executed.
    ///
    /// The `simd-levels` CI job is what restores that guarantee: it re-runs
    /// this module under each `--cfg disable_dispatch_*` combination. If you
    /// are debugging a level-specific result locally, that is the knob:
    ///
    /// ```text
    /// RUSTFLAGS='--cfg disable_dispatch_avx512 --cfg disable_dispatch_avx2 \
    ///            --cfg disable_dispatch_sse4_2' \
    ///   cargo nextest run -p engramdb --lib -E 'test(compress::tests)'
    /// ```
    #[test]
    fn dot_unit_backends_agree() {
        // Straddles every stride the kernel has: N (4/8/16), the
        // single-accumulator mop-up loop, and the 4*N wide loop (up to 64
        // on AVX-512), plus the real embedding widths.
        for dims in [
            1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65, 127, 128, 129, 384, 385,
            768,
        ] {
            for seed in 0..4u64 {
                let a = l2_normalized(&synth_vector(seed * 2, dims));
                let b = l2_normalized(&synth_vector(seed * 2 + 1, dims));
                let reference = dot_unit_scalar(&a, &b);
                let dispatched = dot_unit(&a, &b);
                // `Level::new()` is the CPU's level; `dispatch!` normalises to
                // the level actually *selected*, which is what the
                // `--cfg disable_dispatch_*` CI legs change. Printing the
                // former would name the wrong backend in exactly the runs the
                // `simd-levels` job exists to cover.
                let selected = dispatch!(Level::new(), simd => simd.level());
                assert!(
                    (reference - dispatched).abs() < 1e-5,
                    "dims={dims} seed={seed}: scalar {reference} vs dispatched \
                     {dispatched} (level {selected:?})"
                );
            }
        }
    }

    /// A source that exists but cannot be READ must fail the compress, not be
    /// silently skipped.
    ///
    /// Regression guard for the `get` -> `get_batch` conversion. The per-id
    /// loops propagated a read error; `get_batch` warns and omits the row, so
    /// a naive conversion turns "this source is corrupt" into "this source is
    /// fine". Two places cared: the post-invalidation verification (which
    /// would report success while leaving a source active) and the audience
    /// union (which would publish the summary wider than its evidence).
    #[tokio::test]
    async fn unreadable_source_fails_compress_rather_than_being_skipped() {
        let (temp, store) = setup_store().await;
        let broken = add_memory(&store, MemoryType::Debug, "broken", 0.1, vec![]).await;
        let ok = add_memory(&store, MemoryType::Debug, "fine", 0.1, vec![]).await;

        // A directory where the memory file should be: the id still "exists"
        // on disk (batch_exists sees the stem) but no read can succeed.
        let memories_dir = temp.path().join(".engramdb").join("memories");
        for entry in std::fs::read_dir(&memories_dir).unwrap() {
            let path = entry.unwrap().path();
            if path
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.contains(&broken))
            {
                std::fs::remove_file(&path).unwrap();
                std::fs::create_dir(&path).unwrap();
            }
        }

        let err = compress_apply(
            &store,
            CompressApplyParams {
                source_ids: vec![broken.clone(), ok.clone()],
                summary: "Summary".to_string(),
                content: "Content".to_string(),
                scope: None,
                tags: None,
                embed_async: false,
            },
            None,
            crate::ops::Surface::Cli,
        )
        .await
        .unwrap_err();

        let msg = err.to_string();
        assert!(
            msg.contains(&broken),
            "the unreadable source must be named in the error, got: {msg}"
        );
        assert!(
            !msg.contains(&ok),
            "the readable source must not be reported as failed, got: {msg}"
        );
    }

    /// Max-over-chunk-pairs: two memories are similar if ANY chunk of one is
    /// similar to ANY chunk of the other.
    ///
    /// This is the aggregation choice, so it gets a test that would fail under
    /// mean (which would average the strong match away) and under
    /// first-chunk-only (which would miss it entirely).
    #[test]
    fn similar_pairs_aggregates_chunks_by_max() {
        let dims = 384;
        let shared = synth_vector(7, dims);
        let noise_a = synth_vector(100, dims);
        let noise_b = synth_vector(200, dims);
        let noise_c = synth_vector(300, dims);

        // Memory 0 and memory 1 share one near-identical chunk each, buried
        // behind unrelated ones. Memory 2 shares nothing.
        let vectors = vec![
            vec![noise_a.clone(), shared.clone()],
            vec![shared.clone(), noise_b.clone()],
            vec![noise_c.clone()],
        ];

        // 0.99: only the shared pair clears it, so the assertion is about the
        // aggregation and not about the corpus happening to be similar.
        let pairs = similar_pairs(&vectors, 0.99);
        assert_eq!(
            pairs,
            vec![(0, 1)],
            "max over chunk pairs must find the shared chunk; mean or \
             first-chunk-only would miss it"
        );

        // The same corpus with the shared chunks removed must find nothing —
        // otherwise the test above proves nothing.
        let unrelated = vec![
            vec![noise_a.clone()],
            vec![noise_b.clone()],
            vec![noise_c.clone()],
        ];
        assert!(similar_pairs(&unrelated, 0.99).is_empty());
    }

    /// A memory with no stored vectors participates in no pair rather than
    /// panicking or matching everything.
    #[test]
    fn similar_pairs_skips_memories_without_vectors() {
        let dims = 384;
        let v = synth_vector(1, dims);
        let vectors = vec![vec![v.clone()], Vec::new(), vec![v.clone()]];
        // 0 and 2 are identical; 1 has nothing.
        assert_eq!(similar_pairs(&vectors, 0.99), vec![(0, 2)]);
    }

    /// Degenerate inputs must behave like the reference, not panic or produce
    /// a NaN that would then poison the `>= similarity` comparison.
    #[test]
    fn dot_unit_handles_degenerate_vectors() {
        let zero = vec![0.0f32; 384];
        let v = synth_vector(1, 384);
        assert_eq!(dot_unit(&l2_normalized(&zero), &l2_normalized(&v)), 0.0);
        assert_eq!(dot_unit(&l2_normalized(&zero), &l2_normalized(&zero)), 0.0);
        // Length mismatch and empty input are guards, matching `cosine`.
        assert_eq!(dot_unit(&v, &synth_vector(2, 128)), 0.0);
        assert_eq!(dot_unit(&[], &[]), 0.0);
        // A unit vector against itself is 1.0.
        let unit = l2_normalized(&v);
        assert!((dot_unit(&unit, &unit) - 1.0).abs() < 1e-5);
    }

    /// `similar_pairs` must return exactly what the sequential nested loop
    /// returned, in the same order — including the `None` (failed-to-embed)
    /// holes, which take part in no pair.
    #[test]
    fn similar_pairs_matches_sequential_reference() {
        let dims = 384;
        // One vector per memory here, so max-over-chunk-pairs degenerates to
        // the plain pairwise cosine the sequential reference computes. The
        // multi-chunk aggregation is covered by
        // `similar_pairs_aggregates_chunks_by_max`.
        let mut vectors: Vec<Vec<Vec<f32>>> = (0..40u64)
            .map(|i| vec![synth_vector(i % 12, dims)])
            .collect();
        // Memories with no stored vectors take part in no pair.
        vectors[3] = Vec::new();
        vectors[17] = Vec::new();

        // Threshold low enough that plenty of pairs qualify, so this is not
        // vacuously "both returned nothing".
        let similarity = 0.5;
        let mut expected: Vec<(usize, usize)> = Vec::new();
        for i in 0..vectors.len() {
            for j in (i + 1)..vectors.len() {
                if let (Some(a), Some(b)) = (vectors[i].first(), vectors[j].first()) {
                    if cosine(a, b) >= similarity {
                        expected.push((i, j));
                    }
                }
            }
        }
        assert!(
            !expected.is_empty(),
            "test corpus produced no pairs; the comparison would be vacuous"
        );
        assert_eq!(similar_pairs(&vectors, similarity), expected);
    }

    async fn add_memory(
        store: &MemoryStore,
        type_: MemoryType,
        summary: &str,
        criticality: f64,
        logical: Vec<String>,
    ) -> String {
        let result = create_memory(
            store,
            CreateParams {
                type_,
                content: format!("Content for {}", summary),
                summary: summary.to_string(),
                title: None,
                physical: vec!["/".to_string()],
                logical,
                tags: vec![],
                criticality,
                confidence: 0.8,
                details: None,
                visibility: Visibility::Shared,
                provenance: Provenance::human(),
                supersedes: vec![],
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
                title_strategy: TitleStrategy::None,
                embed_async: false,
            },
            None,
            crate::ops::Surface::Cli,
        )
        .await
        .unwrap();
        result.id
    }

    #[tokio::test]
    async fn test_compress_candidates_basic() {
        let (_temp, store) = setup_store().await;

        add_memory(&store, MemoryType::Debug, "low crit debug", 0.1, vec![]).await;
        add_memory(
            &store,
            MemoryType::Decision,
            "high crit decision",
            0.9,
            vec![],
        )
        .await;
        add_memory(
            &store,
            MemoryType::Context,
            "medium crit context",
            0.3,
            vec![],
        )
        .await;

        let result = compress_candidates(&store, None, Some(0.4)).await.unwrap();

        assert_eq!(result.total, 2);
        assert_eq!(result.threshold, 0.4);
        let summaries: Vec<&str> = result
            .candidates
            .iter()
            .map(|c| c.summary.as_str())
            .collect();
        assert!(summaries.contains(&"low crit debug"));
        assert!(summaries.contains(&"medium crit context"));
        assert!(!summaries.contains(&"high crit decision"));
    }

    #[tokio::test]
    async fn test_compress_candidates_scope_filter() {
        let (_temp, store) = setup_store().await;

        add_memory(
            &store,
            MemoryType::Debug,
            "auth debug",
            0.1,
            vec!["auth".to_string()],
        )
        .await;
        add_memory(
            &store,
            MemoryType::Debug,
            "db debug",
            0.1,
            vec!["db".to_string()],
        )
        .await;

        let result = compress_candidates(&store, Some("auth"), Some(0.4))
            .await
            .unwrap();

        assert_eq!(result.total, 1);
        assert_eq!(result.candidates[0].summary, "auth debug");
    }

    #[tokio::test]
    async fn test_compress_candidates_empty() {
        let (_temp, store) = setup_store().await;

        add_memory(&store, MemoryType::Decision, "important", 0.9, vec![]).await;

        let result = compress_candidates(&store, None, Some(0.4)).await.unwrap();
        assert_eq!(result.total, 0);
        assert!(result.candidates.is_empty());
    }

    /// OR-4: compressing personal memories gives a personal summary (a
    /// shared one was refused by the privacy check, so the feature never
    /// worked for them); a set mixing shared and personal is refused with a
    /// message that says how to split it.
    #[tokio::test]
    async fn compress_apply_follows_the_sources_visibility() {
        let (_temp, store) = setup_store().await;
        let mut ids = Vec::new();
        for (summary, visibility) in [
            ("personal 1", Visibility::Personal),
            ("personal 2", Visibility::Personal),
            ("shared 1", Visibility::Shared),
        ] {
            let mut m =
                crate::types::Memory::new(MemoryType::Debug, summary, "body", Provenance::human());
            m.visibility = visibility;
            m.criticality = 0.1;
            ids.push(store.create(&m).await.unwrap());
        }
        let params = |source_ids: Vec<String>| CompressApplyParams {
            source_ids,
            summary: "Summary".to_string(),
            content: "Merged".to_string(),
            scope: None,
            tags: None,
            embed_async: false,
        };

        let err = compress_apply(
            &store,
            params(vec![ids[0].clone(), ids[2].clone()]),
            None,
            crate::ops::Surface::Cli,
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("Compress the personal and the shared"),
            "{err}"
        );
        assert!(!store.get(&ids[0]).await.unwrap().is_invalidated());

        let result = compress_apply(
            &store,
            params(vec![ids[0].clone(), ids[1].clone()]),
            None,
            crate::ops::Surface::Cli,
        )
        .await
        .unwrap();
        assert_eq!(
            store.get(&result.new_id).await.unwrap().visibility,
            Visibility::Personal
        );
        assert!(store.get(&ids[0]).await.unwrap().is_invalidated());
    }

    #[tokio::test]
    async fn test_compress_apply_basic() {
        let (_temp, store) = setup_store().await;

        let id1 = add_memory(&store, MemoryType::Debug, "debug 1", 0.1, vec![]).await;
        let id2 = add_memory(&store, MemoryType::Debug, "debug 2", 0.2, vec![]).await;

        let result = compress_apply(
            &store,
            CompressApplyParams {
                source_ids: vec![id1.clone(), id2.clone()],
                summary: "Combined debug summary".to_string(),
                content: "Merged content from debug 1 and 2".to_string(),
                scope: None,
                tags: None,
                embed_async: false,
            },
            None,
            crate::ops::Surface::Cli,
        )
        .await
        .unwrap();

        assert_eq!(result.superseded_count, 2);
        assert!(
            result.skipped_sources.is_empty(),
            "all sources existed, nothing should be skipped"
        );

        // Verify the new memory exists and has correct supersedes
        let new_memory = store.get(&result.new_id).await.unwrap();
        assert_eq!(new_memory.type_, MemoryType::Context);
        assert_eq!(new_memory.summary, "Combined debug summary");
        assert!(new_memory.supersedes.contains(&id1));
        assert!(new_memory.supersedes.contains(&id2));

        // Both sources survive on disk with CLOSED validity windows (§2.4
        // writer 3) — invalidated, superseded by the summary, not deleted.
        for id in [&id1, &id2] {
            let source = store.get(id).await.unwrap();
            assert!(source.invalidated_at.is_some(), "window must be closed");
            assert_eq!(
                source.superseded_by.as_deref(),
                Some(result.new_id.as_str())
            );
        }
    }

    /// A source another memory had already superseded is not a failure, but
    /// it was not closed by this compress: its outbound edges stay where they
    /// are (they used to move onto the summary).
    #[tokio::test]
    async fn compress_leaves_edges_of_a_source_another_memory_superseded() {
        use crate::types::{LinkKind, LinkOrigin};
        let (_temp, store) = setup_store().await;
        let a = add_memory(&store, MemoryType::Debug, "source a", 0.1, vec![]).await;
        let b = add_memory(&store, MemoryType::Debug, "source b", 0.1, vec![]).await;
        let c = add_memory(&store, MemoryType::Decision, "target c", 0.9, vec![]).await;
        crate::ops::links::link(
            &store,
            crate::ops::links::LinkParams {
                src: a.clone(),
                kind: LinkKind::Supports,
                dst: c.clone(),
                dst_store: None,
                confidence: None,
                origin: LinkOrigin::Human,
                status: None,
                note: None,
            },
            crate::ops::Surface::Cli,
        )
        .await
        .unwrap();
        // `x` supersedes `a` before the compress runs.
        let x = create_memory(
            &store,
            CreateParams {
                type_: MemoryType::Decision,
                content: "replaces a".to_string(),
                summary: "x".to_string(),
                title: None,
                physical: vec!["/".to_string()],
                logical: vec![],
                tags: vec![],
                criticality: 0.5,
                confidence: 0.8,
                details: None,
                visibility: Visibility::Shared,
                provenance: Provenance::human(),
                supersedes: vec![a.clone()],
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
                title_strategy: TitleStrategy::None,
                embed_async: false,
            },
            None,
            crate::ops::Surface::Cli,
        )
        .await
        .unwrap()
        .id;
        assert_eq!(
            store.get(&a).await.unwrap().superseded_by.as_deref(),
            Some(x.as_str())
        );

        let result = compress_apply(
            &store,
            CompressApplyParams {
                source_ids: vec![a.clone(), b.clone()],
                summary: "Summary".to_string(),
                content: "Content".to_string(),
                scope: None,
                tags: None,
                embed_async: false,
            },
            None,
            crate::ops::Surface::Cli,
        )
        .await
        .unwrap();

        let summary = store.get(&result.new_id).await.unwrap();
        assert!(
            !summary.links.iter().any(|l| l.to == c),
            "a's edge must not move onto the summary: {:?}",
            summary.links
        );
        let a_mem = store.get(&a).await.unwrap();
        assert!(a_mem.links.iter().any(|l| l.to == c), "a keeps its edge");
        assert_eq!(a_mem.superseded_by.as_deref(), Some(x.as_str()));
    }

    /// A source whose index row is missing (half-deleted by a crash) is
    /// still invalidated through its on-disk file — the window-closing pass
    /// operates on files, so nothing is skipped and the summary stays valid.
    #[tokio::test]
    async fn test_compress_apply_source_without_index_row_still_invalidated() {
        let (temp, store) = setup_store().await;

        let real_id = add_memory(&store, MemoryType::Debug, "real source", 0.1, vec![]).await;

        let ghost = Memory::new(
            MemoryType::Debug,
            "ghost source",
            "gone before deletion",
            Provenance::human(),
        );
        let ghost_id = ghost.id.clone();
        let content = crate::storage::memory_file::write_memory_file(&ghost).unwrap();
        let memories_dir = temp.path().join(".engramdb").join("memories");
        std::fs::write(memories_dir.join(format!("{}.md", ghost_id)), content).unwrap();

        let result = compress_apply(
            &store,
            CompressApplyParams {
                source_ids: vec![real_id.clone(), ghost_id.clone()],
                summary: "Summary".to_string(),
                content: "Content".to_string(),
                scope: None,
                tags: None,
                embed_async: false,
            },
            None,
            crate::ops::Surface::Cli,
        )
        .await
        .unwrap();

        assert_eq!(result.superseded_count, 2);
        assert!(
            result.skipped_sources.is_empty(),
            "a file-backed source is invalidatable even without an index row"
        );

        let new_memory = store.get(&result.new_id).await.unwrap();
        assert!(new_memory.supersedes.contains(&real_id));
        assert!(new_memory.supersedes.contains(&ghost_id));

        // Both sources were invalidated in place, not deleted.
        for id in [&real_id, &ghost_id] {
            let source = store.get(id).await.unwrap();
            assert!(source.invalidated_at.is_some());
        }
    }

    /// A source that broke or came back after the checks (another process;
    /// `compress_apply` refuses one that was unreadable before) is reported,
    /// one that is gone is not a failure, and every source is looked at.
    #[tokio::test]
    async fn sources_that_did_not_close_are_reported() {
        let (temp, store) = setup_store().await;
        let broken = add_memory(&store, MemoryType::Debug, "broken", 0.1, vec![]).await;
        let active = add_memory(&store, MemoryType::Debug, "active", 0.1, vec![]).await;
        let closed = add_memory(&store, MemoryType::Debug, "closed", 0.1, vec![]).await;
        store
            .invalidate_with(&closed, None, chrono::Utc::now())
            .await
            .unwrap();
        // A directory at its path: an I/O error, for root too.
        let dir = temp.path().join(".engramdb/memories");
        let file = crate::storage::paths::find_memory_in_dir(&dir, &broken)
            .await
            .unwrap();
        std::fs::remove_file(&file).unwrap();
        std::fs::create_dir(&file).unwrap();

        let ids = [&broken, &"gone".to_string(), &active, &closed].map(Clone::clone);
        let v = verify_closed(&store, &ids).await.unwrap();
        assert_eq!(v.skipped, ["gone"]);
        assert_eq!(
            v.failed,
            [
                format!("{broken} (unreadable)"),
                format!("{active} (still active)")
            ]
        );
        assert!(v.memories.contains_key(&closed));
        // The remedy must name commands that exist on both front ends
        // (the CLI has no `resolve` command; MCP has no `update --invalidate`).
        let msg = not_all_closed("new", &v.failed);
        assert!(msg.contains(&broken) && msg.contains("2 source memories could not"));
        assert!(
            msg.contains("engramdb update <id> --invalidate") && !msg.contains("resolve --"),
            "{msg}"
        );
    }

    /// The summary's file would name the source. When the source cannot be
    /// read, whether it is personal is not known, so nothing is written.
    #[tokio::test]
    async fn compress_apply_refuses_an_unreadable_source() {
        let (temp, store) = setup_store().await;
        let broken = add_memory(&store, MemoryType::Debug, "broken", 0.1, vec![]).await;
        let ok = add_memory(&store, MemoryType::Debug, "fine", 0.1, vec![]).await;
        let dir = temp.path().join(".engramdb/memories");
        let file = crate::storage::paths::find_memory_in_dir(&dir, &broken)
            .await
            .unwrap();
        std::fs::write(&file, "<<<<<<< HEAD\n").unwrap();
        let err = compress_apply(
            &store,
            CompressApplyParams {
                source_ids: vec![broken.clone(), ok.clone()],
                summary: "Summary".to_string(),
                content: "Content".to_string(),
                scope: None,
                tags: None,
                embed_async: false,
            },
            None,
            crate::ops::Surface::Cli,
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(
            err.contains(&broken) && err.contains("cannot be read"),
            "{err}"
        );
        assert!(!store.get(&ok).await.unwrap().is_invalidated());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2, "no summary");
    }

    #[tokio::test]
    async fn test_compress_apply_invalid_source() {
        let (_temp, store) = setup_store().await;

        let result = compress_apply(
            &store,
            CompressApplyParams {
                source_ids: vec!["nonexistent-id".to_string()],
                summary: "Summary".to_string(),
                content: "Content".to_string(),
                scope: None,
                tags: None,
                embed_async: false,
            },
            None,
            crate::ops::Surface::Cli,
        )
        .await;

        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("Source memory not found"));
    }

    #[tokio::test]
    async fn test_compress_candidates_default_threshold_is_0_4() {
        let (_temp, store) = setup_store().await;

        add_memory(&store, MemoryType::Debug, "low crit", 0.3, vec![]).await;
        add_memory(&store, MemoryType::Decision, "high crit", 0.9, vec![]).await;

        let result = compress_candidates(&store, None, None).await.unwrap();

        assert_eq!(result.threshold, 0.4);
        assert_eq!(result.total, 1);
    }

    #[tokio::test]
    async fn test_compress_candidates_includes_equal_to_threshold() {
        let (_temp, store) = setup_store().await;

        add_memory(&store, MemoryType::Debug, "below threshold", 0.39, vec![]).await;
        add_memory(&store, MemoryType::Debug, "at threshold", 0.4, vec![]).await;
        add_memory(&store, MemoryType::Debug, "above threshold", 0.41, vec![]).await;

        let result = compress_candidates(&store, None, Some(0.4)).await.unwrap();

        assert_eq!(result.total, 2);
        let summaries: Vec<&str> = result
            .candidates
            .iter()
            .map(|c| c.summary.as_str())
            .collect();
        assert!(summaries.contains(&"below threshold"));
        assert!(summaries.contains(&"at threshold"));
        assert!(!summaries.contains(&"above threshold"));
    }

    #[tokio::test]
    async fn test_compress_candidates_physical_scope_match() {
        let (_temp, store) = setup_store().await;

        // Create memory with specific physical scope using Memory::new directly
        let mut mem_auth = Memory::new(
            MemoryType::Debug,
            "auth debug",
            "Auth content",
            Provenance::human(),
        );
        mem_auth.physical = vec!["/src/auth/".to_string()];
        mem_auth.criticality = 0.1;
        store.create(&mem_auth).await.unwrap();

        let mut mem_db = Memory::new(
            MemoryType::Debug,
            "db debug",
            "DB content",
            Provenance::human(),
        );
        mem_db.physical = vec!["/src/db/".to_string()];
        mem_db.criticality = 0.1;
        store.create(&mem_db).await.unwrap();

        let result = compress_candidates(&store, Some("/src/auth/"), Some(0.4))
            .await
            .unwrap();

        assert_eq!(result.total, 1);
        assert_eq!(result.candidates[0].summary, "auth debug");
    }

    #[tokio::test]
    async fn test_compress_apply_empty_source_ids_returns_error() {
        let (_temp, store) = setup_store().await;

        let result = compress_apply(
            &store,
            CompressApplyParams {
                source_ids: vec![],
                summary: "Summary".to_string(),
                content: "Content".to_string(),
                scope: None,
                tags: None,
                embed_async: false,
            },
            None,
            crate::ops::Surface::Cli,
        )
        .await;

        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("must not be empty"));
    }

    #[tokio::test]
    async fn test_compress_apply_creates_context_type_with_agent_provenance() {
        let (_temp, store) = setup_store().await;

        let id = add_memory(&store, MemoryType::Debug, "source debug", 0.1, vec![]).await;

        let result = compress_apply(
            &store,
            CompressApplyParams {
                source_ids: vec![id],
                summary: "Compressed summary".to_string(),
                content: "Compressed content".to_string(),
                scope: None,
                tags: None,
                embed_async: false,
            },
            None,
            crate::ops::Surface::Cli,
        )
        .await
        .unwrap();

        let new_memory = store.get(&result.new_id).await.unwrap();
        assert_eq!(new_memory.type_, MemoryType::Context);
        assert_eq!(new_memory.provenance.source, ProvenanceSource::Agent);
        assert_eq!(new_memory.provenance.agent_id, Some("compress".to_string()));
    }

    #[tokio::test]
    async fn test_compress_apply_with_scope_and_tags() {
        let (_temp, store) = setup_store().await;

        let id = add_memory(&store, MemoryType::Debug, "source", 0.1, vec![]).await;

        let result = compress_apply(
            &store,
            CompressApplyParams {
                source_ids: vec![id],
                summary: "Scoped summary".to_string(),
                content: "Scoped content".to_string(),
                scope: Some(vec!["app.auth".to_string(), "app.core".to_string()]),
                tags: Some(vec!["compressed".to_string(), "auth".to_string()]),
                embed_async: false,
            },
            None,
            crate::ops::Surface::Cli,
        )
        .await
        .unwrap();

        let new_memory = store.get(&result.new_id).await.unwrap();
        assert_eq!(
            new_memory.logical,
            vec!["app.auth".to_string(), "app.core".to_string()]
        );
        assert_eq!(
            new_memory.tags,
            vec!["compressed".to_string(), "auth".to_string()]
        );
    }

    #[tokio::test]
    async fn test_compress_apply_partial_invalid_source_ids_returns_error() {
        let (_temp, store) = setup_store().await;

        let valid_id = add_memory(&store, MemoryType::Debug, "valid source", 0.1, vec![]).await;
        let count_before = store.count().await.unwrap();

        let result = compress_apply(
            &store,
            CompressApplyParams {
                source_ids: vec![valid_id, "nonexistent-id".to_string()],
                summary: "Summary".to_string(),
                content: "Content".to_string(),
                scope: None,
                tags: None,
                embed_async: false,
            },
            None,
            crate::ops::Surface::Cli,
        )
        .await;

        assert!(result.is_err());
        // Verify no new memory was created
        let count_after = store.count().await.unwrap();
        assert_eq!(count_before, count_after);
    }
}

// ---------------------------------------------------------------------------
// Consolidation (§11.4): observation clusters → derived fact
// ---------------------------------------------------------------------------

/// One consolidation candidate cluster.
#[derive(Debug, Clone)]
pub struct ConsolidationCluster {
    pub source_ids: Vec<String>,
    pub summaries: Vec<String>,
}

/// Report from one consolidation pass.
#[derive(Debug, Default)]
pub struct ConsolidationReport {
    /// Candidate clusters (suggestion mode reports these; apply mode also
    /// records what it created).
    pub clusters: Vec<ConsolidationCluster>,
    /// Ids of the Fact memories created (apply mode only).
    pub created: Vec<String>,
    /// True when embedding/NLI providers were unavailable and the pass
    /// skipped (§14.11 graceful-skip contract).
    pub skipped_no_providers: bool,
    /// True when the store had more active observations than one throttled
    /// pass will pairwise-compare (O(n²) bound); nothing was clustered.
    pub skipped_too_many: bool,
}

/// Union-find clustering over similarity pairs. Returns clusters of size ≥
/// `min_size`, each sorted ascending. Pure so the geometry is testable
/// without providers.
pub fn cluster_pairs(n: usize, pairs: &[(usize, usize)], min_size: usize) -> Vec<Vec<usize>> {
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut Vec<usize>, x: usize) -> usize {
        if parent[x] != x {
            let root = find(parent, parent[x]);
            parent[x] = root;
        }
        parent[x]
    }
    for &(a, b) in pairs {
        if a >= n || b >= n {
            continue;
        }
        let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
        if ra != rb {
            parent[ra] = rb;
        }
    }
    let mut groups: std::collections::HashMap<usize, Vec<usize>> = std::collections::HashMap::new();
    for i in 0..n {
        let root = find(&mut parent, i);
        groups.entry(root).or_default().push(i);
    }
    let mut clusters: Vec<Vec<usize>> = groups
        .into_values()
        .filter(|g| g.len() >= min_size.max(2))
        .collect();
    for c in &mut clusters {
        c.sort_unstable();
    }
    clusters.sort_by_key(|c| c[0]);
    clusters
}

/// The straightforward cosine: one `f64` accumulator chain, norms recomputed
/// per call.
///
/// Superseded on the hot path by [`l2_normalized`] + [`dot_unit`], and kept as
/// the reference the equivalence test scores against — the fast path is only
/// worth having if it agrees with this to floating-point tolerance.
#[cfg(test)]
fn cosine(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b.iter()) {
        dot += (*x as f64) * (*y as f64);
        na += (*x as f64) * (*x as f64);
        nb += (*y as f64) * (*y as f64);
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

/// A memory's embedding scaled to unit length, so that the cosine of two of
/// them is just their dot product.
///
/// `consolidation_pass` compares every observation against every other one,
/// and [`cosine`] recomputes `‖a‖` and `‖b‖` inside each of those n(n-1)/2
/// comparisons even though a vector has exactly one norm. Hoisting the norms
/// into an O(n) prepass removes two thirds of the arithmetic, and leaves the
/// O(n²) body a bare dot product.
///
/// `‖v‖²` is itself a dot product, so it reuses [`dot_unit`] and gets the same
/// vector instructions rather than a second scalar reduction. The scaling pass
/// is left scalar deliberately: this whole function is O(n) against the O(n²)
/// body it feeds — at the 500-observation cap it is ~0.4% of the pass — so a
/// third set of per-architecture intrinsics would be maintenance for a
/// rounding error.
///
/// Returns the vector unchanged when it has no length — matching [`cosine`],
/// which reports `0.0` similarity for a zero vector, since `dot_unit` against
/// an unscaled zero vector is likewise `0.0`.
pub fn l2_normalized(v: &[f32]) -> Vec<f32> {
    let norm = (dot_unit(v, v) as f32).sqrt();
    if norm == 0.0 || !norm.is_finite() {
        return v.to_vec();
    }
    v.iter().map(|x| x / norm).collect()
}

/// Cosine similarity of two [`l2_normalized`] vectors: their dot product.
///
/// `pub` so `benches/parallel_simd.rs` measures *this* function rather than a
/// copy. A benchmark that reimplements the code it claims to measure silently
/// stops being true the moment production changes — which had already happened
/// here once.
///
/// Written with explicit SIMD — via [`fearless_simd`] — rather than a shape
/// the auto-vectorizer might pick up, and that is *not* a consequence of the
/// optimization level. A plain `f32` reduction does not vectorize at `-Oz`,
/// at `2`, or at `3`: IEEE addition is not associative, so LLVM will not
/// reassociate the accumulator without fast-math. Measured, 384-dim pairs, the
/// scalar loop is 441 / 442 / 446 ns at those three levels — flat.
///
/// What the optimization level *does* decide is whether a safe SIMD
/// abstraction can be used at all. Under the old `opt-level = "z"` profile
/// nothing inlined, so this function was four hand-written `std::arch`
/// backends and portable crates measured 1.3-7x slower than them. At the
/// current `opt-level = 3` that reverses: one generic kernel over
/// `fearless_simd` is *faster* than the intrinsics it replaced, and this was
/// the last `unsafe` in EngramDB's own logic.
///
/// Measured with the real release profile (`lto = true`, `codegen-units = 1`),
/// 384-dim pairs, interleaved (`tools/simd-probe`):
///
/// | form | `-Oz` | `opt-level = 3` |
/// |---|---|---|
/// | plain scalar loop | 441 | 446 |
/// | eight unrolled accumulators (no SIMD) | 720 | — |
/// | old: SSE2 intrinsics | 61 | 62 |
/// | old: AVX2 + FMA intrinsics, dispatched | 50 | 37 |
/// | **this, `fearless_simd` x4 accumulators** | 185 | **37** |
///
/// Read the last two rows together: the profile change is what bought the
/// speed (50 -> 37), and it would have bought it for the intrinsics too. What
/// `fearless_simd` adds is that it matches them *and* deletes the `unsafe`.
///
/// Why not the plain loop `fastembed::similarity::cosine_similarity` used (the
/// shape this replaced, when `fastembed` was still a dependency)? It made
/// three `dot` calls per comparison
/// (recomputing both norms every time) over a single non-vectorizing
/// accumulator chain. Measured at `-Oz`, 384-dim, identical results: 1358 ns
/// against 51 ns here.
///
/// Mismatched lengths score `0.0`, as in [`cosine`] — the callers pair vectors
/// from one provider, so this is a guard, not a code path.
pub fn dot_unit(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    dispatch!(Level::new(), simd => dot_unit_kernel(simd, a, b))
}

/// The kernel, generic over `fearless_simd`'s SIMD level.
///
/// `#[inline(always)]` is not optional: the crate creates target-feature
/// contexts by inlining this body into a per-level wrapper, so without it the
/// vector work compiles for the baseline and the whole thing is pointless.
///
/// **Four accumulators, not two.** Two was the obvious choice — it matches the
/// old hand-written backends — and it left ~10% on the table against them. A
/// 512-bit `mul_add` has enough latency that two dependency chains do not fill
/// the pipeline; four do, and that alone is what took this from 0.90x of the
/// intrinsics to 1.02x. Measured, not reasoned: `tools/simd-probe` carries the
/// 1/2/4-accumulator variants side by side.
///
/// The loop shape is the crate's documented idiom — zip two `chunks_exact`
/// iterators — from its own `sigmoid.rs` example. Hand-rolled `&a[i..i + w]`
/// indexing was measured too and is slower here.
///
/// The four accumulators are folded with `reduce_sum` (added in `fearless_simd`
/// 1.0): an in-register halving fold, log2(N) adds, in a fixed order that is
/// identical on every backend for a given lane count. 0.7.0 had no horizontal
/// sum, so this used to be a scalar walk over the lanes. It runs once per
/// call, so the gain is small — measured equal-to-1% on AVX2 and 1-4% on
/// SSE4.2 at 384 dims (`tools/simd-probe`, against the old lane walk).
///
/// **The second loop is not redundant.** Four accumulators means the first one
/// only consumes multiples of `4 * N` — 64 floats on AVX-512 — so without it
/// everything shorter runs entirely scalar, which the old hand-written
/// backends did not do (they vectorized from 16 on AVX2, 8 on SSE2).
/// `[embeddings].dimensions` is user-settable up to 4096, so a small-dimension
/// config would otherwise fall off the ~10x cliff to the scalar path with no
/// indication. The single-accumulator pass mops up the remaining whole vectors
/// before the scalar tail gets what is genuinely left.
#[inline(always)]
fn dot_unit_kernel<S: Simd>(simd: S, a: &[f32], b: &[f32]) -> f64 {
    let n = S::f32s::LEN;
    let mut acc = [S::f32s::splat(simd, 0.0); 4];

    // Four independent FMA chains, `4 * N` floats per iteration.
    let (mut wide_a, mut wide_b) = (a.chunks_exact(n * 4), b.chunks_exact(n * 4));
    for (x, y) in (&mut wide_a).zip(&mut wide_b) {
        for k in 0..4 {
            acc[k] = S::f32s::from_slice(simd, &x[k * n..(k + 1) * n])
                .mul_add(S::f32s::from_slice(simd, &y[k * n..(k + 1) * n]), acc[k]);
        }
    }

    // Up to three whole vectors the wide loop could not take.
    let (mut tail_a, mut tail_b) = (
        wide_a.remainder().chunks_exact(n),
        wide_b.remainder().chunks_exact(n),
    );
    for (x, y) in (&mut tail_a).zip(&mut tail_b) {
        acc[0] = S::f32s::from_slice(simd, x).mul_add(S::f32s::from_slice(simd, y), acc[0]);
    }

    let mut dot: f32 = ((acc[0] + acc[1]) + (acc[2] + acc[3])).reduce_sum();
    for (x, y) in tail_a.remainder().iter().zip(tail_b.remainder()) {
        dot += x * y;
    }
    dot as f64
}

/// The scalar reference the kernel is scored against.
///
/// Production no longer has a scalar path — `fearless_simd` supplies a
/// `Fallback` level on targets with no SIMD baseline — but the equivalence
/// tests need something to compare to that is obviously correct.
#[cfg(test)]
fn dot_unit_scalar(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
    }
    dot as f64
}

/// Every pair of observations whose embeddings are at least `similarity`
/// alike, as `(i, j)` index pairs with `i < j`.
///
/// This is the O(n²) heart of [`consolidation_pass`]. Three things make it
/// cheap enough to keep running inline in the maintenance pass:
///
/// 1. norms hoisted out of the inner loop ([`l2_normalized`]),
/// 2. an inner product split into independent accumulator chains
///    ([`dot_unit`]),
/// 3. the outer index spread across the rayon pool.
///
/// Row `i` does `n - i` comparisons, so the per-index work is triangular;
/// rayon's work stealing absorbs that without manual chunking. Results are
/// collected per outer index and concatenated in order, so the pair list is
/// identical to the sequential one — `cluster_pairs` is order-insensitive
/// anyway, but a stable order keeps the reports reproducible.
///
/// A memory with no vectors takes part in no pair, exactly as before.
///
/// **Aggregation is max over chunk pairs.** A memory is represented by several
/// vectors (a metadata row plus one per content chunk), so "how similar are
/// these two memories" needs a reduction. Max matches what the query path
/// already does when it aggregates chunk hits by `memory_id`
/// (`LmdbIndex::vector_search`), so consolidation and search agree on what
/// "similar" means. Mean would dilute a strong match on one chunk against
/// unrelated chunks in a long memory — precisely the case consolidation is
/// looking for.
pub fn similar_pairs(vectors: &[Vec<Vec<f32>>], similarity: f64) -> Vec<(usize, usize)> {
    use rayon::prelude::*;

    // Normalize every chunk once into a single flat slab so the O(n^2 * k^2)
    // inner loop walks contiguous memory with zero per-chunk heap chasing.
    let total_chunks: usize = vectors.iter().map(Vec::len).sum();
    let total_floats: usize = vectors
        .iter()
        .flat_map(|chunks| chunks.iter())
        .map(Vec::len)
        .sum();
    let mut flat_data = Vec::with_capacity(total_floats);
    let mut chunk_spans: Vec<(usize, usize)> = Vec::with_capacity(total_chunks);
    let mut mem_chunks: Vec<(usize, usize)> = Vec::with_capacity(vectors.len());

    for chunks in vectors {
        let c_start = chunk_spans.len();
        for v in chunks {
            let f_start = flat_data.len();
            // Exactly `l2_normalized`: divide (a multiply by `1 / norm`
            // rounds differently) and keep a zero or non-finite vector as is.
            let norm = (dot_unit(v, v) as f32).sqrt();
            if norm == 0.0 || !norm.is_finite() {
                flat_data.extend_from_slice(v);
            } else {
                flat_data.extend(v.iter().map(|&x| x / norm));
            }
            chunk_spans.push((f_start, flat_data.len()));
        }
        mem_chunks.push((c_start, chunk_spans.len()));
    }

    let level = Level::new();
    let n = mem_chunks.len();

    (0..n)
        .into_par_iter()
        .map(|i| {
            let (ci_start, ci_end) = mem_chunks[i];
            if ci_start == ci_end {
                return Vec::new();
            }
            dispatch!(level, simd => similar_pairs_row(
                simd,
                i,
                ci_start,
                ci_end,
                &mem_chunks,
                &chunk_spans,
                &flat_data,
                similarity,
            ))
        })
        .reduce(Vec::new, |mut acc, mut v| {
            acc.append(&mut v);
            acc
        })
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn similar_pairs_row<S: Simd>(
    simd: S,
    i: usize,
    ci_start: usize,
    ci_end: usize,
    mem_chunks: &[(usize, usize)],
    chunk_spans: &[(usize, usize)],
    flat_data: &[f32],
    similarity: f64,
) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    for (j, &(cj_start, cj_end)) in mem_chunks.iter().enumerate().skip(i + 1) {
        let mut matched = false;
        'chunk_pair: for &(bs, be) in &chunk_spans[cj_start..cj_end] {
            let b = &flat_data[bs..be];
            for &(as_, ae) in &chunk_spans[ci_start..ci_end] {
                let a = &flat_data[as_..ae];
                // `dot_unit` scores mismatched or empty vectors 0.0.
                let score = if a.len() == b.len() && !a.is_empty() {
                    dot_unit_kernel(simd, a, b)
                } else {
                    0.0
                };
                if score >= similarity {
                    matched = true;
                    break 'chunk_pair;
                }
            }
        }
        if matched {
            pairs.push((i, j));
        }
    }
    pairs
}

/// §11.4 consolidation pass: find clusters of ≥
/// `[epistemic] consolidation_min_sources` Active observation-class memories
/// with pairwise embedding similarity ≥ `consolidation_similarity` and no
/// pairwise NLI contradiction. Suggestion-first: clusters are returned;
/// `apply` (the `[epistemic] auto_consolidate` path) additionally creates
/// the derived Fact and demotes the sources.
///
/// Model-dependent steps run only where providers already run — with no
/// embedding or NLI provider the pass skips gracefully with a logged notice.
pub async fn consolidation_pass(
    store: &MemoryStore,
    engine: &crate::retrieval::engine::RetrievalEngine,
    config: &crate::types::EngramConfig,
    apply: bool,
) -> Result<ConsolidationReport> {
    use crate::types::{Epistemic, Status};

    let mut report = ConsolidationReport::default();
    if !engine.embeddings_available() || !engine.nli_available() {
        tracing::info!(
            "consolidation: skipped — embedding/NLI providers unavailable (graceful skip)"
        );
        report.skipped_no_providers = true;
        return Ok(report);
    }

    let min_sources = config.epistemic.consolidation_min_sources;
    let similarity = config.epistemic.consolidation_similarity;
    let ids = store.list_ids().await?;
    let loaded = store.get_batch(&ids).await?;
    let now = chrono::Utc::now();

    // Idempotence: observations already consumed by a live derived fact must
    // not re-cluster — without this, every throttled maintenance pass would
    // mint a duplicate fact from the same (demoted-but-Active) sources. If
    // the derived fact is later invalidated, its sources become eligible
    // again, which is the desired "re-derive after retraction" behavior.
    let already_derived: std::collections::HashSet<&str> = loaded
        .iter()
        .filter(|(_, m)| !m.is_invalidated_at(now))
        .filter_map(|(_, m)| m.valid_while.as_ref())
        .flat_map(|v| v.derived_from.iter().map(String::as_str))
        .collect();

    let observations: Vec<&(String, crate::types::Memory)> = loaded
        .iter()
        .filter(|(id, m)| {
            m.epistemic == Epistemic::Observation
                && !m.type_.keeps_own_lifecycle()
                && m.status == Status::Active
                && !m.is_invalidated_at(now)
                && !already_derived.contains(id.as_str())
        })
        .collect();
    if observations.len() < min_sources.max(2) {
        return Ok(report);
    }
    // Pairwise-similarity bound: n observations cost n(n-1)/2 cosines. Past
    // this size the throttled maintenance pass is the wrong tool — defer with
    // a notice instead of stalling (same gated-O(n²) discipline as #58).
    const MAX_OBSERVATIONS_PER_PASS: usize = 500;
    if observations.len() > MAX_OBSERVATIONS_PER_PASS {
        tracing::info!(
            count = observations.len(),
            "consolidation: more than {MAX_OBSERVATIONS_PER_PASS} active observations; \
             skipping this pass (use compress for bulk cleanup)"
        );
        report.skipped_too_many = true;
        return Ok(report);
    }

    // Vectors come from the chunk table — the ones the write path already
    // produced — rather than being re-derived here.
    //
    // This is a correctness fix as much as a speed one. The pass used to embed
    // `format!("{summary} {content}")` as ONE string, which the tokenizer
    // truncates at the model's `max_length`: long observations were compared
    // on their first ~256 tokens and nothing else, and `title`/`tags` never
    // entered the comparison at all. The write path meanwhile chunks
    // (`embedding_texts` -> `chunk_text`) and emits a metadata row carrying
    // exactly those fields. Two compositions for the same store, and only one
    // of them was the documented one. Reading the stored vectors makes this
    // pass see what search sees.
    //
    // Reading is also now ~8x faster than re-embedding (`export_chunks_batch`,
    // one scan instead of one per memory).
    let obs_ids: Vec<&str> = observations.iter().map(|(id, _)| id.as_str()).collect();
    let mut stored = store
        .export_chunks_batch(&obs_ids)
        .await
        .unwrap_or_else(|e| {
            tracing::warn!("consolidation: batched chunk read failed ({e}); embedding on demand");
            std::collections::HashMap::new()
        });

    // Fallback for memories with no stored vectors — created before embedding
    // was available, or written while the provider was down. Embedding them
    // here keeps them eligible instead of silently dropping them from
    // consolidation, and uses `embedding_texts` so the composition matches
    // what the write path would have stored.
    let missing: Vec<&crate::types::Memory> = observations
        .iter()
        .map(|(_, m)| m)
        .filter(|m| !stored.contains_key(&m.id))
        .collect();
    if !missing.is_empty() {
        tracing::debug!(
            count = missing.len(),
            "consolidation: embedding memories with no stored vectors"
        );
        let owned: Vec<crate::types::Memory> = missing.into_iter().cloned().collect();
        for (id, chunks) in engine.embed_memory_texts(&owned).await {
            stored.insert(id, chunks);
        }
    }

    let vectors: Vec<Vec<Vec<f32>>> = observations
        .iter()
        .map(|(id, _)| stored.remove(id).unwrap_or_default())
        .collect();

    // Pairwise similarity → union-find clusters.
    // Never across visibilities: a consolidated fact names its sources and
    // quotes their summaries, so a shared fact (committed with the
    // repository) built from a personal observation would publish it.
    // Personal and shared observations cluster separately.
    let pairs: Vec<(usize, usize)> = similar_pairs(&vectors, similarity)
        .into_iter()
        .filter(|&(i, j)| observations[i].1.visibility == observations[j].1.visibility)
        .collect();
    let clusters = cluster_pairs(observations.len(), &pairs, min_sources);

    // Pairwise-NLI bound per cluster: k sources cost k(k-1)/2 cross-encoder
    // inferences, so an unbounded near-duplicate cluster would stall the
    // (synchronous) maintenance pass for minutes. Oversized clusters are
    // deferred with a notice rather than half-checked — mirroring the
    // gated-O(n²) discipline from the workspace robustness pass (#58).
    const MAX_CLUSTER_SOURCES: usize = 12;

    for cluster in clusters {
        if cluster.len() > MAX_CLUSTER_SOURCES {
            tracing::info!(
                size = cluster.len(),
                "consolidation: cluster exceeds {MAX_CLUSTER_SOURCES} sources; skipping this pass \
                 (compress it manually or raise consolidation_similarity)"
            );
            continue;
        }
        // NLI gate: any pairwise contradiction disqualifies the cluster
        // (contradictory observations are a dispute, not a consolidation).
        let mut nli_pairs: Vec<(&str, &str)> = Vec::new();
        for (pos, &i) in cluster.iter().enumerate() {
            for &j in &cluster[pos + 1..] {
                nli_pairs.push((
                    observations[i].1.summary.as_str(),
                    observations[j].1.summary.as_str(),
                ));
            }
        }
        let contradicted = match engine.nli_contradictions(&nli_pairs).await {
            Some(scores) => scores
                .iter()
                .any(|s| *s as f64 >= config.nli.contradiction_threshold),
            // NLI failed mid-pass: be conservative, skip the cluster.
            None => true,
        };
        if contradicted {
            continue;
        }

        let source_ids: Vec<String> = cluster.iter().map(|&i| observations[i].0.clone()).collect();
        let summaries: Vec<String> = cluster
            .iter()
            .map(|&i| observations[i].1.summary.clone())
            .collect();

        if apply {
            match consolidate_cluster_apply(store, &source_ids, Some(engine)).await {
                Ok(new_id) => report.created.push(new_id),
                Err(e) => {
                    tracing::warn!("consolidation apply failed for {source_ids:?}: {e}");
                    continue;
                }
            }
        }
        report.clusters.push(ConsolidationCluster {
            source_ids,
            summaries,
        });
    }
    Ok(report)
}

/// Apply one consolidation cluster (§11.4): create a Fact-class memory (type
/// `context` unless all sources share a type) with
/// `valid_while.derived_from = sources`, `provenance: inferred`,
/// criticality = max(sources), decay = none — then DEMOTE the sources
/// (decay → exponential 30d, floor 0.1). Sources are never deleted: they are
/// the evidence the §10.3 derived-from check depends on.
pub async fn consolidate_cluster_apply(
    store: &MemoryStore,
    source_ids: &[String],
    engine: Option<&crate::retrieval::engine::RetrievalEngine>,
) -> Result<String> {
    use crate::types::{Epistemic, Memory, MemoryType, Provenance, Validity};

    if source_ids.len() < 2 {
        bail!("a consolidation cluster needs at least 2 sources");
    }
    // One batched read for the cluster's sources.
    let src_refs: Vec<&str> = source_ids.iter().map(String::as_str).collect();
    let by_id: std::collections::HashMap<String, crate::types::Memory> =
        store.get_batch(&src_refs).await?.into_iter().collect();
    let mut sources = Vec::with_capacity(source_ids.len());
    for id in source_ids {
        sources.push(
            by_id
                .get(id)
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("source memory not found: {id}"))?,
        );
    }

    if let Some(h) = sources.iter().find(|m| m.type_.keeps_own_lifecycle()) {
        bail!(
            "{} has type {}: it is never consolidated",
            h.id,
            h.type_.as_str()
        );
    }
    // The fact takes its sources' visibility, and the sources must agree:
    // it quotes every source summary and names every source id, so a shared
    // fact over a personal source would publish it with the repository.
    let visibility = sources[0].visibility;
    if let Some(m) = sources.iter().find(|m| m.visibility != visibility) {
        bail!(
            "consolidation sources mix shared and personal memories ({} is {:?}, {} is {:?}); \
             consolidate each visibility on its own",
            sources[0].id,
            visibility,
            m.id,
            m.visibility
        );
    }
    let all_same_type = sources.windows(2).all(|w| w[0].type_ == w[1].type_);
    let common_type = if all_same_type {
        sources[0].type_
    } else {
        MemoryType::Context
    };
    let criticality = sources.iter().map(|m| m.criticality).fold(0.0f64, |a, b| {
        if b.is_finite() {
            a.max(b)
        } else {
            a
        }
    });

    let summary_max_chars = engine
        .map(crate::retrieval::engine::RetrievalEngine::summary_max_chars)
        .unwrap_or(crate::types::DEFAULT_SUMMARY_MAX_CHARS);
    let mut summary = format!("Consolidated: {}", sources[0].summary);
    if summary.chars().count() > summary_max_chars {
        // Reserve 3 chars for the ellipsis so the result still fits the bound.
        let keep = summary_max_chars.saturating_sub(3);
        summary = summary.chars().take(keep).collect::<String>() + "...";
    }
    let content = sources
        .iter()
        .map(|m| format!("- {}", m.summary))
        .collect::<Vec<_>>()
        .join("\n");

    let mut fact = Memory::new(common_type, &summary, &content, Provenance::inferred());
    fact.visibility = visibility;
    fact.epistemic = Epistemic::Fact;
    fact.criticality = criticality;
    fact.decay = Some(crate::types::Decay::none());
    fact.valid_while = Some(Validity {
        derived_from: source_ids.to_vec(),
        ..Default::default()
    });
    // Union the sources' scopes so the fact applies where its evidence did.
    let mut physical: Vec<String> = sources.iter().flat_map(|m| m.physical.clone()).collect();
    physical.sort();
    physical.dedup();
    fact.physical = physical;
    let mut logical: Vec<String> = sources.iter().flat_map(|m| m.logical.clone()).collect();
    logical.sort();
    logical.dedup();
    fact.logical = logical;

    // Shared-store hygiene: this path uses the raw `store.create` (not
    // `create_memory`), so it must itself strip repo-relative physical scope and
    // carry a safe (never-widening) audience — otherwise consolidation would
    // leak local paths and re-publish audience-restricted content store-wide.
    if store.is_group() || store.is_global() {
        fact.physical.clear();
        fact.audience = consolidated_audience(store, &sources);
    }

    // The raw `store.create` below skips `create_memory`'s privacy check:
    // run it here (no personal id in a committed file).
    super::links::check_privacy(store, None, fact.visibility, source_ids, &[], false).await?;

    let new_id = store.create(&fact).await?;

    // Embed the derived fact so it participates in vector search immediately
    // (plain `store.create` writes no vector). Best-effort: a failed embed
    // leaves the fact index-searchable until the next reindex.
    if let Some(engine) = engine {
        if engine.embeddings_available() {
            if let Ok(saved) = store.get(&new_id).await {
                if let Err(e) = engine.embed_memory(&saved).await {
                    tracing::warn!(memory_id = %new_id, "consolidated fact embed failed: {e}");
                }
            }
        }
    }

    // Demote sources: 30d exponential, floor 0.1 — evidence fades, never
    // vanishes.
    let (_, demote_failures) = store
        .update_batch_with(source_ids, |m| {
            m.decay =
                Some(crate::types::Decay::exponential(chrono::Duration::days(30)).with_floor(0.1));
            Ok(())
        })
        .await?;
    for (id, e) in demote_failures {
        tracing::warn!(memory_id = %id, "consolidation source demotion failed: {e}");
    }
    // Consolidation only ever runs from the lifecycle pass.
    if super::usage::usage_enabled(store).await {
        use super::usage::{record_resolved, Surface, UsageKind};
        record_resolved(
            store,
            &new_id,
            UsageKind::Created,
            Surface::Maintenance,
            None,
        );
        for id in source_ids {
            record_resolved(
                store,
                id,
                UsageKind::Merged,
                Surface::Maintenance,
                Some(&new_id),
            );
        }
    }
    Ok(new_id)
}

#[cfg(test)]
mod consolidation_tests {
    use super::*;
    use crate::storage::InMemoryRegistry;
    use crate::types::{DecayStrategy, Epistemic, Memory, MemoryType, Provenance};
    use tempfile::TempDir;

    #[test]
    fn cluster_pairs_union_find() {
        // 0-1-2 chained, 3-4 pair, 5 isolated.
        let pairs = [(0, 1), (1, 2), (3, 4)];
        let clusters = cluster_pairs(6, &pairs, 3);
        assert_eq!(clusters, vec![vec![0, 1, 2]]);
        let clusters = cluster_pairs(6, &pairs, 2);
        assert_eq!(clusters, vec![vec![0, 1, 2], vec![3, 4]]);
        // Out-of-range pairs are ignored; empty input yields nothing.
        assert!(cluster_pairs(2, &[(0, 5)], 2).is_empty());
        assert!(cluster_pairs(0, &[], 2).is_empty());
    }

    // Consolidating in a group store must NOT re-publish audience-restricted
    // content store-wide: the merged memory inherits the union of the sources'
    // restrictive audiences (a public source contributes nothing → over-restrict,
    // never leak), and its physical scope is stripped (cross-repo hygiene).
    #[tokio::test]
    async fn consolidation_preserves_restrictive_audience_in_group_store() {
        let gid = crate::storage::paths::compute_group_id("consolidate-audience-test");
        let store = MemoryStore::init_group(&gid).await.unwrap();

        let mut restricted = Memory::new(
            MemoryType::Convention,
            "rule a",
            "content a",
            Provenance::human(),
        );
        restricted.audience = Some(vec!["projX".to_string()]);
        restricted.physical = vec!["src/a.rs".to_string()];
        let id_a = store.create(&restricted).await.unwrap();

        // audience None (public within the group).
        let mut public = Memory::new(
            MemoryType::Convention,
            "rule b",
            "content b",
            Provenance::human(),
        );
        public.physical = vec!["src/b.rs".to_string()];
        let id_b = store.create(&public).await.unwrap();

        let new_id = consolidate_cluster_apply(&store, &[id_a, id_b], None)
            .await
            .unwrap();
        let merged = store.get(&new_id).await.unwrap();

        assert_eq!(
            merged.audience,
            Some(vec!["projX".to_string()]),
            "merged memory must stay restricted to the restrictive source's audience"
        );
        assert!(
            merged.physical.is_empty(),
            "group-store consolidation must strip repo-relative physical scope"
        );
    }

    #[tokio::test]
    async fn consolidation_skips_without_providers() {
        let tmp = TempDir::new().unwrap();
        let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        let engine = crate::retrieval::engine::RetrievalEngine::new(
            store.clone(),
            crate::types::EngramConfig::default(),
        );
        let config = crate::types::EngramConfig::default();
        let report = consolidation_pass(&store, &engine, &config, false)
            .await
            .unwrap();
        assert!(report.skipped_no_providers);
        assert!(report.clusters.is_empty());
    }

    #[tokio::test]
    async fn consolidate_cluster_apply_creates_fact_and_demotes_sources() {
        let tmp = TempDir::new().unwrap();
        let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
            .await
            .unwrap();

        for (id, crit) in [("con-a", 0.4), ("con-b", 0.7), ("con-c", 0.5)] {
            let mut m = Memory::new(
                MemoryType::Debug,
                format!("Observation {id}"),
                "body",
                Provenance::human(),
            );
            m.id = id.to_string();
            m.criticality = crit;
            m.physical = vec![format!("src/{id}.rs")];
            store.create(&m).await.unwrap();
        }

        let ids: Vec<String> = ["con-a", "con-b", "con-c"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let new_id = consolidate_cluster_apply(&store, &ids, None).await.unwrap();

        let fact = store.get(&new_id).await.unwrap();
        assert_eq!(fact.epistemic, Epistemic::Fact);
        assert_eq!(fact.type_, MemoryType::Debug, "all sources share a type");
        assert_eq!(fact.criticality, 0.7, "max of sources");
        assert_eq!(
            fact.valid_while.as_ref().unwrap().derived_from,
            ids,
            "derivation links recorded for the §10.3 cascade"
        );
        assert_eq!(
            fact.provenance.source,
            crate::types::ProvenanceSource::Inferred
        );
        assert_eq!(fact.decay.as_ref().unwrap().strategy, DecayStrategy::None);
        assert_eq!(fact.physical.len(), 3, "scope union");

        // Sources demoted, never deleted.
        for id in &ids {
            let m = store.get(id).await.unwrap();
            let decay = m.decay.unwrap();
            assert_eq!(decay.strategy, DecayStrategy::Exponential);
            assert_eq!(decay.half_life, Some(chrono::Duration::days(30)));
            assert_eq!(decay.floor, 0.1);
        }

        // Mixed types fall back to Context.
        let mut other = Memory::new(MemoryType::Convention, "Other", "b", Provenance::human());
        other.id = "con-d".to_string();
        store.create(&other).await.unwrap();
        let mixed: Vec<String> = vec!["con-a".into(), "con-d".into()];
        let mixed_id = consolidate_cluster_apply(&store, &mixed, None)
            .await
            .unwrap();
        assert_eq!(
            store.get(&mixed_id).await.unwrap().type_,
            MemoryType::Context
        );
    }

    /// OR-2: a consolidated fact takes its sources' visibility, and a
    /// cluster mixing shared and personal memories is refused, so no shared
    /// (committed) fact ever quotes or names a personal memory.
    #[tokio::test]
    async fn consolidation_never_mixes_visibilities() {
        let tmp = TempDir::new().unwrap();
        let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        for (id, visibility) in [
            ("vis-p1", crate::types::Visibility::Personal),
            ("vis-p2", crate::types::Visibility::Personal),
            ("vis-s1", crate::types::Visibility::Shared),
        ] {
            let mut m = Memory::new(MemoryType::Debug, id, "body", Provenance::human());
            m.id = id.to_string();
            m.visibility = visibility;
            store.create(&m).await.unwrap();
        }
        let personal: Vec<String> = vec!["vis-p1".into(), "vis-p2".into()];
        let id = consolidate_cluster_apply(&store, &personal, None)
            .await
            .unwrap();
        assert_eq!(
            store.get(&id).await.unwrap().visibility,
            crate::types::Visibility::Personal
        );

        let mixed: Vec<String> = vec!["vis-s1".into(), "vis-p1".into()];
        let err = consolidate_cluster_apply(&store, &mixed, None)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("mix shared and personal"), "{err}");
    }

    /// OR-2, the pass: similar shared and personal observations never form
    /// one cluster.
    #[tokio::test]
    async fn consolidation_pass_clusters_each_visibility_apart() {
        let (_t, store, engine, config) = gate_fixture().await;
        for id in ["vp-1", "vp-2"] {
            observation(&store, id, &format!("groupA behavior seen in {id}")).await;
        }
        let mut m = Memory::new(
            MemoryType::Debug,
            "groupA behavior seen in vp-3",
            "groupA behavior seen in vp-3",
            Provenance::human(),
        );
        m.id = "vp-3".to_string();
        m.visibility = crate::types::Visibility::Personal;
        store.create(&m).await.unwrap();

        let report = consolidation_pass(&store, &engine, &config, false)
            .await
            .unwrap();
        assert!(
            report.clusters.is_empty(),
            "2 shared + 1 personal must not reach min_sources together: {:?}",
            report.clusters
        );
    }

    // --- Gate tests: stub providers so similarity + NLI gating is
    // --- deterministic without loading any real model.

    /// Deterministic embeddings: texts containing the same `group<X>` marker
    /// share an identical (cosine 1.0) vector; different markers are
    /// orthogonal (cosine 0.0).
    struct MarkerEmbedding;

    #[async_trait::async_trait]
    impl crate::embeddings::EmbeddingProvider for MarkerEmbedding {
        async fn embed(&self, text: &str) -> anyhow::Result<Vec<f32>> {
            let mut v = vec![0.0f32; 384];
            if text.contains("groupA") {
                v[0] = 1.0;
            } else if text.contains("groupB") {
                v[1] = 1.0;
            } else {
                v[2] = 1.0;
            }
            Ok(v)
        }
        async fn embed_batch(&self, texts: &[&str]) -> anyhow::Result<Vec<Vec<f32>>> {
            let mut out = Vec::with_capacity(texts.len());
            for t in texts {
                out.push(self.embed(t).await?);
            }
            Ok(out)
        }
        fn dimensions(&self) -> usize {
            384
        }
        fn max_tokens(&self) -> usize {
            256
        }
        fn model_id(&self) -> String {
            "onnx/marker-stub".to_string()
        }
    }

    /// `compress apply` with `embed_async` (the MCP path) creates the summary,
    /// starts its embed in the background, then carries the sources' edges
    /// onto it — an `update_with` racing that embed. The summary must keep
    /// its vectors (the `updated_at` guard dropped them).
    #[tokio::test]
    async fn compress_apply_async_summary_keeps_its_vectors() {
        use crate::types::{LinkKind, LinkOrigin};
        let tmp = TempDir::new().unwrap();
        let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        let mut ids = Vec::new();
        for summary in ["source a", "source b", "target c"] {
            let m = Memory::new(MemoryType::Debug, summary, "body", Provenance::human());
            ids.push(m.id.clone());
            store.create(&m).await.unwrap();
        }
        crate::ops::links::link(
            &store,
            crate::ops::links::LinkParams {
                src: ids[0].clone(),
                kind: LinkKind::Supports,
                dst: ids[2].clone(),
                dst_store: None,
                confidence: None,
                origin: LinkOrigin::Human,
                status: None,
                note: None,
            },
            crate::ops::Surface::Cli,
        )
        .await
        .unwrap();
        let engine = crate::retrieval::engine::RetrievalEngine::new(
            store.clone(),
            crate::types::EngramConfig::default(),
        )
        .with_embedding_provider(std::sync::Arc::new(MarkerEmbedding));

        let result = compress_apply(
            &store,
            CompressApplyParams {
                source_ids: vec![ids[0].clone(), ids[1].clone()],
                summary: "Summary".to_string(),
                content: "Merged".to_string(),
                scope: None,
                tags: None,
                embed_async: true,
            },
            Some(&engine),
            crate::ops::Surface::Cli,
        )
        .await
        .unwrap();
        assert_eq!(
            crate::retrieval::drain_ingests(std::time::Duration::from_secs(60)).await,
            0
        );
        let summary = store.get(&result.new_id).await.unwrap();
        assert!(
            summary.links.iter().any(|l| l.to == ids[2]),
            "the edge was carried onto the summary"
        );
        assert!(
            store.has_chunks_for(&result.new_id).await.unwrap(),
            "the summary must keep its vectors"
        );
    }

    /// Stub NLI: any pair where either side contains "flaky" is a full
    /// contradiction; everything else is neutral.
    struct MarkerNli;

    #[async_trait::async_trait]
    impl crate::nli::NliProvider for MarkerNli {
        async fn classify(
            &self,
            premise: &str,
            hypothesis: &str,
        ) -> anyhow::Result<crate::nli::NliResult> {
            let contradicted = premise.contains("flaky") || hypothesis.contains("flaky");
            Ok(crate::nli::NliResult {
                label: if contradicted {
                    crate::nli::NliLabel::Contradiction
                } else {
                    crate::nli::NliLabel::Neutral
                },
                entailment: 0.0,
                neutral: if contradicted { 0.0 } else { 1.0 },
                contradiction: if contradicted { 1.0 } else { 0.0 },
            })
        }
        async fn classify_batch(
            &self,
            pairs: &[(&str, &str)],
        ) -> anyhow::Result<Vec<crate::nli::NliResult>> {
            let mut out = Vec::with_capacity(pairs.len());
            for (p, h) in pairs {
                out.push(self.classify(p, h).await?);
            }
            Ok(out)
        }
    }

    async fn gate_fixture() -> (
        TempDir,
        MemoryStore,
        crate::retrieval::engine::RetrievalEngine,
        crate::types::EngramConfig,
    ) {
        let tmp = TempDir::new().unwrap();
        let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        let mut config = crate::types::EngramConfig::default();
        config.nli.enabled = true;
        let engine = crate::retrieval::engine::RetrievalEngine::new(store.clone(), config.clone())
            .with_embedding_provider(std::sync::Arc::new(MarkerEmbedding))
            .with_nli_provider(std::sync::Arc::new(MarkerNli));
        (tmp, store, engine, config)
    }

    async fn observation(store: &MemoryStore, id: &str, summary: &str) {
        // Debug is diagonally Observation-class.
        let mut m = Memory::new(MemoryType::Debug, summary, summary, Provenance::human());
        m.id = id.to_string();
        store.create(&m).await.unwrap();
    }

    /// The §11.4 similarity gate: only observations whose embeddings clear
    /// `consolidation_similarity` cluster; sub-threshold (orthogonal)
    /// observations never do, and clusters below `consolidation_min_sources`
    /// are dropped.
    #[tokio::test]
    async fn consolidation_gate_clusters_by_similarity_only() {
        let (_t, store, engine, config) = gate_fixture().await;

        for id in ["ga-1", "ga-2", "ga-3"] {
            observation(&store, id, &format!("groupA behavior seen in {id}")).await;
        }
        // Only two of these — below min_sources (3) — plus orthogonal class.
        for id in ["gb-1", "gb-2"] {
            observation(&store, id, &format!("groupB behavior seen in {id}")).await;
        }

        let report = consolidation_pass(&store, &engine, &config, false)
            .await
            .unwrap();
        assert!(!report.skipped_no_providers);
        assert_eq!(report.clusters.len(), 1, "only the 3-strong groupA cluster");
        let mut ids = report.clusters[0].source_ids.clone();
        ids.sort();
        assert_eq!(ids, vec!["ga-1", "ga-2", "ga-3"]);
        assert!(report.created.is_empty(), "suggestion mode creates nothing");
    }

    /// The §11.4 NLI gate: a similarity cluster containing a pairwise
    /// contradiction is a dispute, not a consolidation — it must be dropped.
    #[tokio::test]
    async fn consolidation_gate_rejects_contradicting_cluster() {
        let (_t, store, engine, config) = gate_fixture().await;

        observation(&store, "gc-1", "groupA the cache is fast").await;
        observation(&store, "gc-2", "groupA the cache is quick").await;
        // Same embedding group, but the stub NLI contradicts this one.
        observation(&store, "gc-3", "groupA the cache is flaky").await;

        let report = consolidation_pass(&store, &engine, &config, false)
            .await
            .unwrap();
        assert!(
            report.clusters.is_empty(),
            "contradicting cluster must not consolidate: {:?}",
            report.clusters
        );
    }

    /// Idempotence: after an applied consolidation, the (still-Active,
    /// demoted) sources must not re-cluster on the next pass — one derived
    /// fact, not one per maintenance interval.
    #[tokio::test]
    async fn consolidation_apply_is_idempotent_across_passes() {
        let (_t, store, engine, config) = gate_fixture().await;

        for id in ["gi-1", "gi-2", "gi-3"] {
            observation(&store, id, &format!("groupA metric drift in {id}")).await;
        }

        let first = consolidation_pass(&store, &engine, &config, true)
            .await
            .unwrap();
        assert_eq!(first.created.len(), 1, "first pass consolidates");
        let fact = store.get(&first.created[0]).await.unwrap();
        assert_eq!(fact.epistemic, Epistemic::Fact);

        let second = consolidation_pass(&store, &engine, &config, true)
            .await
            .unwrap();
        assert!(
            second.created.is_empty() && second.clusters.is_empty(),
            "consumed sources must not re-cluster: {:?}",
            second.clusters
        );

        // Invalidating the derived fact frees its sources to re-derive.
        store
            .invalidate_with(&first.created[0], None, chrono::Utc::now())
            .await
            .unwrap();
        let third = consolidation_pass(&store, &engine, &config, false)
            .await
            .unwrap();
        assert_eq!(
            third.clusters.len(),
            1,
            "retracted derivation reopens the cluster"
        );
    }

    /// O(n²) bound (#58 discipline): a cluster larger than the per-pass NLI
    /// budget is deferred with a notice, not half-checked or consolidated.
    #[tokio::test]
    async fn consolidation_defers_oversized_clusters() {
        let (_t, store, engine, config) = gate_fixture().await;

        // 13 same-group observations: one cluster of 13 > MAX_CLUSTER_SOURCES.
        for i in 0..13 {
            observation(
                &store,
                &format!("gx-{i}"),
                &format!("groupA repeated pattern {i}"),
            )
            .await;
        }

        let report = consolidation_pass(&store, &engine, &config, true)
            .await
            .unwrap();
        assert!(
            report.clusters.is_empty() && report.created.is_empty(),
            "oversized cluster must be deferred: {:?}",
            report.clusters
        );
    }
}
