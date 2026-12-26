//! Writing challenges to memories, including the NLI-contradiction flow.
//!
//! These helpers live in the `nli` layer (which depends only on `storage` and
//! `types`) rather than in `ops`, so that `retrieval` — which detects
//! contradictions during background ingestion — can drive the challenge write
//! without depending "upward" on `ops`. The `ops` module re-exports them so the
//! `ops::challenge_*` call sites (CLI/MCP) are unchanged.

use crate::nli::NliResult;
use anyhow::Result;
use chrono::{DateTime, Utc};
use engram_storage::MemoryStore;
use engram_types::{
    Challenge, Epistemic, LinkKind, LinkStatus, Memory, ProvenanceSource, Status, Visibility,
};

/// Result of a challenge operation.
pub struct ChallengeResult {
    pub challenged: bool,
    pub memory: Memory,
}

/// The projection of a just-created memory that conflict routing needs
/// (§9.1–9.2). A smaller-than-`Memory` struct so the routing tests can build
/// it without a store; `From<&Memory>` covers the engine ingestion tail.
#[derive(Debug, Clone)]
pub struct NewMemoryMeta {
    pub id: String,
    pub summary: String,
    pub epistemic: Epistemic,
    pub provenance_source: ProvenanceSource,
    pub confidence: f64,
    /// Entrenchment timestamp: `verified_at.unwrap_or(created_at)`.
    pub anchor: DateTime<Utc>,
    /// Who sees the new memory. A challenge's evidence names the other
    /// memory (id and summary), so a shared file in a project store must
    /// never get one about a personal memory.
    pub visibility: Visibility,
}

impl From<&Memory> for NewMemoryMeta {
    fn from(m: &Memory) -> Self {
        Self {
            id: m.id.clone(),
            summary: m.summary.clone(),
            epistemic: m.epistemic,
            provenance_source: m.provenance.source,
            confidence: m.confidence,
            anchor: m.verified_at.unwrap_or(m.created_at),
            visibility: m.visibility,
        }
    }
}

/// Trust-class rank for the entrenchment order (§9.2):
/// human > agent > imported > inferred.
fn trust_rank(source: ProvenanceSource) -> u8 {
    match source {
        ProvenanceSource::Human => 3,
        ProvenanceSource::Agent => 2,
        ProvenanceSource::Imported => 1,
        ProvenanceSource::Inferred => 0,
    }
}

/// Which side of a same-class contradiction yields (gets challenged),
/// per the entrenchment order (§9.2): lower trust class first, then older
/// `verified_at.unwrap_or(created_at)`, then lower confidence. Ties
/// challenge the existing memory (status quo: new information wins).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Yielder {
    Existing,
    New,
}

fn entrenchment_yielder(new: &NewMemoryMeta, existing: &Memory) -> Yielder {
    let existing_anchor = existing.verified_at.unwrap_or(existing.created_at);
    let new_rank = trust_rank(new.provenance_source);
    let existing_rank = trust_rank(existing.provenance.source);
    if new_rank != existing_rank {
        return if existing_rank < new_rank {
            Yielder::Existing
        } else {
            Yielder::New
        };
    }
    if new.anchor != existing_anchor {
        return if existing_anchor < new.anchor {
            Yielder::Existing
        } else {
            Yielder::New
        };
    }
    if new.confidence != existing.confidence {
        return if existing.confidence < new.confidence {
            Yielder::Existing
        } else {
            Yielder::New
        };
    }
    Yielder::Existing
}

/// Challenge a memory by adding evidence against it.
///
/// Adds a challenge to the memory, sets its status to Challenged,
/// and persists the change via an atomic read-modify-write
/// ([`MemoryStore::update_with`]): the memory is re-read and mutated inside
/// the per-project write lock, so a challenge written by a background NLI
/// task can never erase a concurrent user edit, and a concurrent edit can
/// never wipe a freshly written challenge.
pub async fn challenge_memory(
    store: &MemoryStore,
    id: &str,
    evidence: &str,
    source_file: Option<&str>,
) -> Result<ChallengeResult> {
    // A challenge says why the memory may be wrong; without that a reviewer
    // has nothing to judge.
    if evidence.trim().is_empty() {
        anyhow::bail!("a challenge needs evidence: say what contradicts the memory");
    }
    let mut challenge = Challenge::new(evidence);
    if let Some(sf) = source_file {
        challenge = challenge.with_source_file(sf);
    }

    let memory = store
        .update_with(id, move |memory| {
            memory.add_challenge(challenge);
            memory.status = Status::Challenged;
            Ok(())
        })
        .await?;

    Ok(ChallengeResult {
        challenged: true,
        memory,
    })
}

/// What the routing table (§9.1) decided for one contradiction pair.
/// Public for the model-free routing tests; the store write happens in
/// [`challenge_for_contradictions`].
#[derive(Debug, Clone, PartialEq)]
pub enum ConflictAction {
    /// Standard challenge against the existing memory with this evidence.
    ChallengeExisting { evidence: String },
    /// Entrenchment picked the NEW memory as the yielding side (§9.2).
    ChallengeNew { evidence: String },
    /// Decision-vs-decision: the existing decision is a supersession
    /// candidate — flip to `NeedsReview` (zero score penalty; "probably
    /// replaced, human confirms") with a challenge record naming the new
    /// memory. The flow never auto-writes `supersedes` or closes windows —
    /// window closure is an explicit agent/human act (§2.4 writers 1–3).
    SupersessionCandidate { evidence: String },
}

/// Route one contradiction through the (new, existing) class table (§9.1).
/// Pure data-in/data-out so the full matrix is testable without NLI models.
pub fn route_contradiction(
    new: &NewMemoryMeta,
    existing: &Memory,
    nli: &NliResult,
) -> ConflictAction {
    let score = nli.contradiction;
    let premise_evidence = || {
        format!(
            "premise may have changed: contradicted by {} (NLI {score:.2})",
            new.id
        )
    };
    let stale_fact_evidence = || {
        format!(
            "stale-fact: contradicted by {} dated {} (NLI {score:.2}): '{}'",
            new.id,
            new.anchor.format("%Y-%m-%d"),
            new.summary
        )
    };
    let standard_evidence = |what: &str| {
        format!(
            "NLI contradiction (score: {score:.2}): new memory '{}' ({}) contradicts this {what}",
            new.summary, new.id
        )
    };

    match (new.epistemic, existing.epistemic) {
        // Decision vs decision: supersession candidate.
        (Epistemic::Decision, Epistemic::Decision) => ConflictAction::SupersessionCandidate {
            evidence: format!(
                "possibly superseded by {} (NLI {score:.2}) — resolve: supersede \
                 (update --supersedes, which closes this window) or reject",
                new.id
            ),
        },
        // Anything vs decision: mild premise challenge.
        (_, Epistemic::Decision) => ConflictAction::ChallengeExisting {
            evidence: premise_evidence(),
        },
        // Same-class fact/observation pairs: entrenchment picks the yielder.
        (Epistemic::Fact, Epistemic::Fact) | (Epistemic::Observation, Epistemic::Observation) => {
            match entrenchment_yielder(new, existing) {
                Yielder::Existing => ConflictAction::ChallengeExisting {
                    evidence: if new.epistemic == Epistemic::Fact {
                        stale_fact_evidence()
                    } else {
                        standard_evidence("observation")
                    },
                },
                Yielder::New => ConflictAction::ChallengeNew {
                    evidence: format!(
                        "NLI contradiction (score: {score:.2}): contradicts more entrenched \
                         memory '{}' ({})",
                        existing.summary, existing.id
                    ),
                },
            }
        }
        // Observation (or decision) vs fact: stale-fact challenge on the
        // fact, with the contradicting memory's date in evidence.
        (_, Epistemic::Fact) => ConflictAction::ChallengeExisting {
            evidence: stale_fact_evidence(),
        },
        // Fact/decision vs observation: challenge the observation.
        (_, Epistemic::Observation) => ConflictAction::ChallengeExisting {
            evidence: standard_evidence("observation"),
        },
    }
}

/// Whether `challenge` is one [`challenge_for_contradictions`] wrote about
/// the memory `other_id`: every NLI evidence string carries `NLI` and the
/// other memory's id (the `ChallengeNew` and standard forms name it in
/// parentheses). Used to resolve that challenge when a reviewer settles the
/// matching `contradicts` edge, so a dismissed contradiction stops costing
/// the memory its score. A hand-written challenge that happens to mention
/// both is matched too; that is accepted, since the reviewer just settled
/// the same pair.
pub fn names_nli_contradiction_with(challenge: &Challenge, other_id: &str) -> bool {
    !other_id.is_empty()
        && challenge.evidence.contains("NLI")
        && challenge.evidence.contains(other_id)
}

/// Apply the routing table (§9.1) to each contradiction, writing challenges
/// / review flags attributed to `new_memory`.
///
/// Best-effort: per-iteration errors are logged via `tracing` and never
/// propagate. Intended to run inside a `tokio::spawn`ed task or as the tail
/// of one.
///
/// Nothing is written for a pair that needs no (new) review:
/// - `new_memory` was invalidated meanwhile: it is history, and would flag
///   the memory that replaced it;
/// - a `contradicts` edge between the two was already reviewed (rejected, or
///   confirmed as both standing);
/// - the challenged memory already carries an NLI challenge about the other;
/// - the challenged memory is shared (its file is committed) and the other is
///   personal. A visibility change checks the other direction under the same
///   lock, so no order of the two leaves a committed file quoting a personal
///   memory. Declared: an edit by hand, and changes merged from two synced
///   devices, pass neither check; `doctor` reports what they leave.
///
/// When the edges cannot be read, a review cannot be ruled out, so no
/// challenge is written (logged; the contradictions of this ingest are lost).
///
/// Note: every write goes through an atomic read-modify-write under the
/// per-project write lock, so a challenge written by a background NLI task
/// can never erase a concurrent user edit, and vice versa.
pub async fn challenge_for_contradictions(
    store: &MemoryStore,
    new_memory: &NewMemoryMeta,
    contradictions: &[(String, NliResult)],
) {
    if contradictions.is_empty() {
        return;
    }
    if matches!(store.get(&new_memory.id).await, Ok(m) if m.is_invalidated()) {
        return;
    }
    let reviewed: std::collections::HashSet<String> =
        match store.edges_touching(&new_memory.id).await {
            Ok(rows) => rows
                .into_iter()
                .filter(|r| {
                    r.kind == LinkKind::Contradicts
                        && r.dst_store.is_none()
                        && r.status != LinkStatus::Proposed
                })
                .map(|r| {
                    if r.src_id == new_memory.id {
                        r.dst_id
                    } else {
                        r.src_id
                    }
                })
                .collect(),
            Err(e) => {
                tracing::warn!(
                    memory_id = %new_memory.id,
                    "NLI challenges skipped: cannot read the reviewed contradictions: {e}"
                );
                return;
            }
        };
    let committed = !store.is_global() && !store.is_group();
    for (existing_id, nli_result) in contradictions {
        if reviewed.contains(existing_id) {
            tracing::debug!(
                "NLI contradiction between {} and {existing_id}: already reviewed",
                new_memory.id
            );
            continue;
        }
        // Load the existing side for its class/provenance/anchor. Invalidated
        // candidates were already excluded by the caller's candidate set.
        let existing = match store.get(existing_id).await {
            Ok(m) => m,
            Err(e) => {
                tracing::warn!("Skipping NLI challenge for {existing_id}: load failed: {e}");
                continue;
            }
        };

        // The memory the write lands on, the one its evidence names, and the
        // status it gets. Supersession candidates deliberately sit in
        // NeedsReview: zero score penalty, human confirms.
        let (target, named, evidence, status) =
            match route_contradiction(new_memory, &existing, nli_result) {
                ConflictAction::ChallengeExisting { evidence } => {
                    (existing_id, &new_memory.id, evidence, Status::Challenged)
                }
                ConflictAction::ChallengeNew { evidence } => {
                    (&new_memory.id, existing_id, evidence, Status::Challenged)
                }
                ConflictAction::SupersessionCandidate { evidence } => {
                    (existing_id, &new_memory.id, evidence, Status::NeedsReview)
                }
            };
        // Both memories are read under the write lock: neither the ingest's
        // snapshot nor `existing` says what they are by now. An error from
        // the check writes nothing.
        let mut skipped: Option<&str> = None;
        let skip = &mut skipped;
        let write_result = store
            .update_checked(
                target,
                |memory| async move {
                    let why = match store.get(named).await {
                        // A project's shared files are committed to its
                        // repository: one must never name a personal memory,
                        // let alone quote its summary (the rule
                        // `ops::links::check_privacy` enforces for edges).
                        // The pair still gets its proposed `contradicts`
                        // edge, which `link` places on the personal side.
                        Ok(n)
                            if committed
                                && memory.visibility == Visibility::Shared
                                && n.visibility == Visibility::Personal =>
                        {
                            "a shared memory must not name a personal one"
                        }
                        Ok(n) if n.is_invalidated() => "the other memory was invalidated",
                        Ok(_)
                            if memory
                                .challenges
                                .iter()
                                .any(|c| names_nli_contradiction_with(c, named)) =>
                        {
                            "it already has one about the same memory"
                        }
                        Ok(_) => return Ok(()),
                        // Deleted, or not readable: whether it is personal
                        // is not known.
                        Err(_) => "the other memory cannot be read",
                    };
                    *skip = Some(why);
                    anyhow::bail!("{why}")
                },
                |memory| {
                    memory.add_challenge(Challenge::new(evidence));
                    memory.status = status;
                    Ok(())
                },
            )
            .await;
        match (skipped, write_result) {
            (Some(why), _) => {
                tracing::debug!("no NLI challenge about {named} on {target}: {why}")
            }
            (None, Err(e)) => {
                tracing::warn!("Failed to write NLI conflict action for {target}: {e}")
            }
            (None, Ok(_)) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engram_storage::{InMemoryRegistry, MemoryStore};
    use engram_types::{MemoryType, Provenance};
    use tempfile::TempDir;

    async fn setup_test_store() -> (TempDir, MemoryStore) {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();
        (temp_dir, store)
    }

    async fn create_test_memory(store: &MemoryStore) -> String {
        let memory = Memory::new(
            MemoryType::Decision,
            "Use SQLite for the database",
            "We decided to use SQLite.",
            Provenance::human(),
        );
        store.create(&memory).await.unwrap()
    }

    #[tokio::test]
    async fn test_challenge_persists_status_and_evidence() {
        let (_temp, store) = setup_test_store().await;
        let id = create_test_memory(&store).await;

        let result = challenge_memory(&store, &id, "Contradicts PostgreSQL decision", None)
            .await
            .unwrap();

        assert!(result.challenged);
        assert_eq!(result.memory.status, Status::Challenged);
        assert_eq!(result.memory.challenges.len(), 1);
        assert_eq!(
            result.memory.challenges[0].evidence,
            "Contradicts PostgreSQL decision"
        );

        // Verify the change roundtrips through the store
        let reloaded = store.get(&id).await.unwrap();
        assert_eq!(reloaded.status, Status::Challenged);
        assert_eq!(reloaded.challenges.len(), 1);
        assert_eq!(
            reloaded.challenges[0].evidence,
            "Contradicts PostgreSQL decision"
        );
    }

    #[tokio::test]
    async fn test_multiple_challenges_accumulate() {
        let (_temp, store) = setup_test_store().await;
        let id = create_test_memory(&store).await;

        challenge_memory(&store, &id, "First contradiction", None)
            .await
            .unwrap();
        let result = challenge_memory(&store, &id, "Second contradiction", None)
            .await
            .unwrap();

        assert_eq!(result.memory.challenges.len(), 2);
        assert_eq!(result.memory.challenges[0].evidence, "First contradiction");
        assert_eq!(result.memory.challenges[1].evidence, "Second contradiction");

        // Verify both survive a roundtrip
        let reloaded = store.get(&id).await.unwrap();
        assert_eq!(reloaded.challenges.len(), 2);
    }

    /// Concurrent challenges against the same memory must all survive —
    /// `challenge_memory` uses `update_with`, so each challenge re-reads the
    /// challenges vec inside the per-project write lock instead of racing on
    /// a stale snapshot.
    #[tokio::test]
    async fn test_concurrent_challenges_all_persist() {
        let (_temp, store) = setup_test_store().await;
        let id = create_test_memory(&store).await;

        let tasks: Vec<_> = (0..4)
            .map(|i| {
                let store = store.clone();
                let id = id.clone();
                tokio::spawn(async move {
                    challenge_memory(&store, &id, &format!("Evidence {}", i), None)
                        .await
                        .unwrap();
                })
            })
            .collect();
        for task in tasks {
            task.await.unwrap();
        }

        let reloaded = store.get(&id).await.unwrap();
        assert_eq!(
            reloaded.challenges.len(),
            4,
            "a concurrent challenge was lost: {:?}",
            reloaded
                .challenges
                .iter()
                .map(|c| c.evidence.clone())
                .collect::<Vec<_>>()
        );
        assert_eq!(reloaded.status, Status::Challenged);
    }

    #[tokio::test]
    async fn test_challenge_with_source_file() {
        let (_temp, store) = setup_test_store().await;
        let id = create_test_memory(&store).await;

        let result = challenge_memory(&store, &id, "File-based evidence", Some("src/main.rs"))
            .await
            .unwrap();

        assert_eq!(
            result.memory.challenges[0].source_file.as_deref(),
            Some("src/main.rs")
        );

        let reloaded = store.get(&id).await.unwrap();
        assert_eq!(
            reloaded.challenges[0].source_file.as_deref(),
            Some("src/main.rs")
        );
    }

    #[tokio::test]
    async fn test_challenge_preserves_memory_content() {
        let (_temp, store) = setup_test_store().await;
        let id = create_test_memory(&store).await;

        challenge_memory(&store, &id, "Some evidence", None)
            .await
            .unwrap();

        let reloaded = store.get(&id).await.unwrap();
        assert_eq!(reloaded.summary, "Use SQLite for the database");
        assert_eq!(reloaded.content, "We decided to use SQLite.");
        assert_eq!(reloaded.type_, MemoryType::Decision);
    }

    #[tokio::test]
    async fn test_challenge_preserves_memory_id() {
        let (_temp, store) = setup_test_store().await;
        let id = create_test_memory(&store).await;

        let result = challenge_memory(&store, &id, "Some evidence", None)
            .await
            .unwrap();

        assert_eq!(result.memory.id, id);

        let reloaded = store.get(&id).await.unwrap();
        assert_eq!(reloaded.id, id);
    }
}

#[cfg(test)]
mod routing_tests {
    use super::*;
    use crate::nli::NliLabel;
    use engram_types::{MemoryType, Provenance};

    fn nli(score: f32) -> NliResult {
        NliResult {
            label: NliLabel::Contradiction,
            entailment: 0.05,
            neutral: 0.05,
            contradiction: score,
        }
    }

    fn new_meta(epistemic: Epistemic) -> NewMemoryMeta {
        NewMemoryMeta {
            id: "new-id".into(),
            summary: "new claim".into(),
            epistemic,
            provenance_source: ProvenanceSource::Agent,
            confidence: 0.8,
            anchor: "2026-07-01T00:00:00Z".parse().unwrap(),
            visibility: Visibility::Shared,
        }
    }

    fn existing(epistemic: Epistemic) -> Memory {
        let mut m = Memory::new(
            MemoryType::Context,
            "old claim",
            "content",
            Provenance::agent("test"),
        );
        m.id = "old-id".into();
        m.epistemic = epistemic;
        m.confidence = 0.8;
        m.created_at = "2026-06-01T00:00:00Z".parse().unwrap();
        m
    }

    #[test]
    fn decision_vs_decision_is_supersession_candidate() {
        let action = route_contradiction(
            &new_meta(Epistemic::Decision),
            &existing(Epistemic::Decision),
            &nli(0.9),
        );
        match action {
            ConflictAction::SupersessionCandidate { evidence } => {
                assert!(evidence.contains("new-id"));
                assert!(evidence.contains("supersede"));
            }
            other => panic!("expected supersession candidate, got {other:?}"),
        }
    }

    #[test]
    fn anything_vs_decision_is_premise_challenge() {
        for new_class in [Epistemic::Fact, Epistemic::Observation] {
            let action = route_contradiction(
                &new_meta(new_class),
                &existing(Epistemic::Decision),
                &nli(0.87),
            );
            match action {
                ConflictAction::ChallengeExisting { evidence } => {
                    assert!(
                        evidence.starts_with("premise may have changed: contradicted by new-id"),
                        "premise challenge text: {evidence}"
                    );
                    assert!(evidence.contains("0.87"));
                }
                other => panic!("expected premise challenge, got {other:?}"),
            }
        }
    }

    #[test]
    fn observation_or_decision_vs_fact_is_stale_fact_with_date() {
        for new_class in [Epistemic::Observation, Epistemic::Decision] {
            let action =
                route_contradiction(&new_meta(new_class), &existing(Epistemic::Fact), &nli(0.9));
            match action {
                ConflictAction::ChallengeExisting { evidence } => {
                    assert!(evidence.contains("stale-fact"), "{evidence}");
                    assert!(
                        evidence.contains("2026-07-01"),
                        "stale-fact evidence carries the contradicting memory's date: {evidence}"
                    );
                }
                other => panic!("expected stale-fact challenge, got {other:?}"),
            }
        }
    }

    #[test]
    fn fact_or_decision_vs_observation_challenges_observation() {
        for new_class in [Epistemic::Fact, Epistemic::Decision] {
            let action = route_contradiction(
                &new_meta(new_class),
                &existing(Epistemic::Observation),
                &nli(0.9),
            );
            match action {
                ConflictAction::ChallengeExisting { evidence } => {
                    assert!(evidence.contains("observation"), "{evidence}");
                }
                other => panic!("expected observation challenge, got {other:?}"),
            }
        }
    }

    #[test]
    fn same_class_entrenchment_trust_then_age_then_confidence() {
        // Trust: inferred existing yields to agent new.
        let mut low_trust = existing(Epistemic::Fact);
        low_trust.provenance = Provenance::inferred();
        assert!(matches!(
            route_contradiction(&new_meta(Epistemic::Fact), &low_trust, &nli(0.9)),
            ConflictAction::ChallengeExisting { .. }
        ));

        // Trust: HUMAN existing outranks agent new → the NEW side yields.
        let mut high_trust = existing(Epistemic::Fact);
        high_trust.provenance = Provenance::human();
        assert!(matches!(
            route_contradiction(&new_meta(Epistemic::Fact), &high_trust, &nli(0.9)),
            ConflictAction::ChallengeNew { .. }
        ));

        // Equal trust: older side yields (existing created 2026-06-01 <
        // new anchor 2026-07-01 → existing yields).
        assert!(matches!(
            route_contradiction(
                &new_meta(Epistemic::Observation),
                &existing(Epistemic::Observation),
                &nli(0.9)
            ),
            ConflictAction::ChallengeExisting { .. }
        ));
        // …and a NEWER existing (via verified_at) flips it: new yields.
        let mut newer = existing(Epistemic::Observation);
        newer.verified_at = Some("2026-07-15T00:00:00Z".parse().unwrap());
        assert!(matches!(
            route_contradiction(&new_meta(Epistemic::Observation), &newer, &nli(0.9)),
            ConflictAction::ChallengeNew { .. }
        ));

        // Equal trust + equal anchor: lower confidence yields.
        let mut same_age = existing(Epistemic::Fact);
        same_age.created_at = "2026-07-01T00:00:00Z".parse().unwrap();
        same_age.confidence = 0.4; // below new's 0.8
        assert!(matches!(
            route_contradiction(&new_meta(Epistemic::Fact), &same_age, &nli(0.9)),
            ConflictAction::ChallengeExisting { .. }
        ));

        // Full tie: existing yields (status quo — new information wins).
        let mut tie = existing(Epistemic::Fact);
        tie.created_at = "2026-07-01T00:00:00Z".parse().unwrap();
        tie.confidence = 0.8;
        assert!(matches!(
            route_contradiction(&new_meta(Epistemic::Fact), &tie, &nli(0.9)),
            ConflictAction::ChallengeExisting { .. }
        ));
    }

    #[tokio::test]
    async fn supersession_candidate_write_sets_needs_review_no_penalty_status() {
        use engram_storage::{InMemoryRegistry, MemoryStore};
        use tempfile::TempDir;

        let tmp = TempDir::new().unwrap();
        let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
            .await
            .unwrap();

        let mut old_decision = existing(Epistemic::Decision);
        old_decision.type_ = MemoryType::Decision;
        store.create(&old_decision).await.unwrap();
        let mut new = existing(Epistemic::Decision);
        new.id = "new-id".into();
        store.create(&new).await.unwrap();

        challenge_for_contradictions(
            &store,
            &new_meta(Epistemic::Decision),
            &[("old-id".to_string(), nli(0.9))],
        )
        .await;

        let m = store.get("old-id").await.unwrap();
        assert_eq!(
            m.status,
            Status::NeedsReview,
            "supersession candidate sits in NeedsReview, not Challenged"
        );
        assert_eq!(m.challenges.len(), 1);
        assert!(m.challenges[0].evidence.contains("new-id"));
    }

    #[tokio::test]
    async fn challenge_new_write_lands_on_the_new_memory() {
        use engram_storage::{InMemoryRegistry, MemoryStore};
        use tempfile::TempDir;

        let tmp = TempDir::new().unwrap();
        let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
            .await
            .unwrap();

        // Entrenched human fact…
        let mut fact = existing(Epistemic::Fact);
        fact.provenance = Provenance::human();
        store.create(&fact).await.unwrap();
        // …and the (stored) new agent memory that contradicts it.
        let mut new_mem = Memory::new(
            MemoryType::Context,
            "new claim",
            "content",
            Provenance::agent("test"),
        );
        new_mem.id = "new-id".into();
        new_mem.epistemic = Epistemic::Fact;
        store.create(&new_mem).await.unwrap();

        challenge_for_contradictions(
            &store,
            &new_meta(Epistemic::Fact),
            &[("old-id".to_string(), nli(0.9))],
        )
        .await;

        assert_eq!(
            store.get("old-id").await.unwrap().status,
            Status::Active,
            "entrenched side keeps its status"
        );
        let new_mem = store.get("new-id").await.unwrap();
        assert_eq!(new_mem.status, Status::Challenged, "new side yields");
        assert!(new_mem.challenges[0].evidence.contains("old-id"));
    }

    /// OR-1: an NLI contradiction between a shared and a personal memory of
    /// a project store never writes a challenge into the shared (committed)
    /// file, in either direction; the personal side may still be challenged.
    #[tokio::test]
    async fn a_shared_memory_never_gets_a_challenge_naming_a_personal_one() {
        use engram_storage::{InMemoryRegistry, MemoryStore};
        use tempfile::TempDir;

        let tmp = TempDir::new().unwrap();
        let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
            .await
            .unwrap();

        // New personal observation vs an existing shared one:
        // ChallengeExisting would write the personal summary into the
        // shared file.
        let shared_old = existing(Epistemic::Observation);
        store.create(&shared_old).await.unwrap();
        let mut personal_new = new_meta(Epistemic::Observation);
        personal_new.visibility = Visibility::Personal;
        personal_new.summary = "secret personal claim".into();
        challenge_for_contradictions(&store, &personal_new, &[("old-id".to_string(), nli(0.9))])
            .await;
        let old = store.get("old-id").await.unwrap();
        assert!(old.challenges.is_empty(), "{:?}", old.challenges);
        assert_eq!(old.status, Status::Active);

        // New shared fact vs an entrenched personal fact: ChallengeNew would
        // write the personal summary into the new shared file.
        let mut fact = existing(Epistemic::Fact);
        fact.id = "personal-fact".into();
        fact.summary = "secret entrenched claim".into();
        fact.visibility = Visibility::Personal;
        fact.provenance = Provenance::human();
        store.create(&fact).await.unwrap();
        let mut new_mem = Memory::new(
            MemoryType::Context,
            "new claim",
            "content",
            Provenance::agent("test"),
        );
        new_mem.id = "new-id".into();
        new_mem.epistemic = Epistemic::Fact;
        store.create(&new_mem).await.unwrap();
        challenge_for_contradictions(
            &store,
            &new_meta(Epistemic::Fact),
            &[("personal-fact".to_string(), nli(0.9))],
        )
        .await;
        let new_mem = store.get("new-id").await.unwrap();
        assert!(new_mem.challenges.is_empty(), "{:?}", new_mem.challenges);

        // The personal side may name the shared one: a shared new memory
        // still challenges an existing personal observation.
        let mut personal_obs = existing(Epistemic::Observation);
        personal_obs.id = "personal-obs".into();
        personal_obs.visibility = Visibility::Personal;
        store.create(&personal_obs).await.unwrap();
        challenge_for_contradictions(
            &store,
            &new_meta(Epistemic::Observation),
            &[("personal-obs".to_string(), nli(0.9))],
        )
        .await;
        assert_eq!(store.get("personal-obs").await.unwrap().challenges.len(), 1);
    }

    /// The memory was made personal while its ingest was still running: the
    /// snapshot the ingest holds says shared, the store does not.
    #[tokio::test]
    async fn a_memory_made_personal_during_its_ingest_is_not_quoted() {
        let (_tmp, store) = contradicting_pair().await;
        store
            .update_with("new-id", |m| {
                m.visibility = Visibility::Personal;
                Ok(())
            })
            .await
            .unwrap();
        assert!(ingest(&store).await.is_empty());
    }

    async fn contradicting_pair() -> (tempfile::TempDir, engram_storage::MemoryStore) {
        let tmp = tempfile::TempDir::new().unwrap();
        let store = MemoryStore::init(tmp.path(), &engram_storage::InMemoryRegistry::new())
            .await
            .unwrap();
        store
            .create(&existing(Epistemic::Observation))
            .await
            .unwrap();
        let mut new_mem = Memory::new(
            MemoryType::Context,
            "new claim",
            "content",
            Provenance::agent("test"),
        );
        new_mem.id = "new-id".into();
        store.create(&new_mem).await.unwrap();
        (tmp, store)
    }

    async fn ingest(store: &MemoryStore) -> Vec<Challenge> {
        challenge_for_contradictions(
            store,
            &new_meta(Epistemic::Observation),
            &[("old-id".to_string(), nli(0.9))],
        )
        .await;
        store.get("old-id").await.unwrap().challenges
    }

    /// The same contradiction found again adds no second challenge.
    #[tokio::test]
    async fn a_known_contradiction_is_challenged_once() {
        let (_tmp, store) = contradicting_pair().await;
        assert_eq!(ingest(&store).await.len(), 1);
        assert_eq!(ingest(&store).await.len(), 1);
    }

    /// A reviewer settled the pair, either way: it is not flagged again. An
    /// edge nobody reviewed settles nothing.
    #[tokio::test]
    async fn a_reviewed_contradiction_is_not_challenged_again() {
        for (status, challenges) in [
            (LinkStatus::Rejected, 0),
            (LinkStatus::Confirmed, 0),
            (LinkStatus::Proposed, 1),
        ] {
            let (_tmp, store) = contradicting_pair().await;
            store
                .update_with("new-id", |m| {
                    m.links.push(engram_types::Link {
                        status: status.clone(),
                        ..engram_types::Link::new(
                            "old-id",
                            LinkKind::Contradicts,
                            engram_types::LinkOrigin::Nli,
                        )
                    });
                    Ok(())
                })
                .await
                .unwrap();
            assert_eq!(ingest(&store).await.len(), challenges, "{status:?}");
        }
    }

    /// An invalidated memory is history, and flags nothing that is current.
    #[tokio::test]
    async fn an_invalidated_memory_challenges_nothing() {
        let (_tmp, store) = contradicting_pair().await;
        store
            .invalidate_with("new-id", Some("old-id".into()), Utc::now())
            .await
            .unwrap();
        assert!(ingest(&store).await.is_empty());
        assert_eq!(store.get("old-id").await.unwrap().status, Status::Active);
    }
}
