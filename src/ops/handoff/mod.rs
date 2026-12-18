//! Handoff memories: the rules every surface shares (plan D4, D5).
//!
//! A handoff is **open** when it is not closed and no live handoff
//! continues it, **continued** when a live successor names it, and
//! **closed** when `handoff close` set `closed_at`. Openness is always
//! worked out from live ids when read, never stored: a successor marker
//! left by a crash or by an older binary names a handoff that is gone, and
//! must not hide its predecessor.
//!
//! gc keeps a handoff until `[handoff] keep_closed_days` after it was
//! continued or closed, and never deletes one whose successor is still
//! open ([`gc_due`]).

mod close;
mod digest;
mod discover;
mod draft;
pub mod git;
mod import;
pub mod names;
mod read;
mod save;
pub mod sections;
mod tidy;

pub use close::{close, reopen, CloseResult};
pub use digest::{
    digest, prompt_mentions, session_handoffs, Digest, DigestScope, LOAD_HINT, MIN_DIGEST_CHARS,
    SAVE_REMINDER,
};
pub use discover::{list_all_projects, DiscoveredHandoff, ProjectHandoffs};
pub use draft::{build_drafts, drafts_pending, DraftReport, MAX_DRAFTS_PER_PASS};
pub use import::{import, ImportReport, ImportedFile, SkippedFile};
pub use read::{
    list, load, Ancestor, HandoffSummary, Handoffs, ListFilter, LoadQuery, LoadResult,
    LoadedHandoff, Lookup,
};
pub use save::{
    save, Imported, LearnedInput, PredecessorSource, Predecessors, SaveInput, SaveResult,
    IMPORT_SHA256,
};
pub use tidy::{apply as tidy_apply, tidy, Learnable, Signal, TidyCandidate, TidyReport};

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use anyhow::Result;
use chrono::{DateTime, Utc};
use serde::Serialize;

use crate::storage::{MemoryStore, SuccessorView};
use crate::types::{EngramConfig, Memory, MemoryType};

/// Where a handoff stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandoffStatus {
    /// Not closed, and no live handoff continues it: session start loads it.
    Open,
    /// A live handoff continues it. It stays as history.
    Continued,
    /// `handoff close` closed it.
    Closed,
}

impl HandoffStatus {
    /// The lowercase name shown in lists.
    pub fn as_str(&self) -> &'static str {
        match self {
            HandoffStatus::Open => "open",
            HandoffStatus::Continued => "continued",
            HandoffStatus::Closed => "closed",
        }
    }
}

/// The status of handoff `m`, given which ids are live.
pub fn status(m: &Memory, live: impl Fn(&str) -> bool) -> HandoffStatus {
    if m.closed_at.is_some() {
        HandoffStatus::Closed
    } else if m.successors.iter().any(|s| live(s)) {
        HandoffStatus::Continued
    } else {
        HandoffStatus::Open
    }
}

/// Whether gc may delete handoff `m` (plan D5): it is continued or closed,
/// none of its live successors is open, and it was continued (its newest
/// live successor's `created_at`) or closed before `cutoff`; or it is an
/// automatic draft (origin `auto`) still open, never loaded, and drafted
/// before `cutoff`.
///
/// `view` holds `m`'s successors and which ids are live, read under the
/// write lock that deletes, so a successor saved or closed since planning
/// changes the verdict. A successor id that is live but not in
/// `view.memories` (its file did not parse) counts as open: gc keeps what it
/// cannot judge.
pub fn gc_due(m: &Memory, view: &SuccessorView, cutoff: DateTime<Utc>) -> bool {
    if m.type_ != MemoryType::Handoff {
        return false;
    }
    let live = |id: &str| view.live.contains(id);
    if status(m, live) == HandoffStatus::Open {
        // An automatic draft nobody continued, loaded or closed within
        // `keep_closed_days` of being drafted: drafts of short sessions
        // would otherwise stay open forever.
        return m
            .handoff
            .as_ref()
            .is_some_and(|h| h.origin == crate::types::HandoffMeta::ORIGIN_AUTO)
            && m.loaded_by_sessions.is_empty()
            && m.created_at < cutoff;
    }
    let mut since = m.closed_at;
    for s in m.successors.iter().filter(|s| live(s)) {
        let Some(succ) = view.memories.get(s) else {
            return false;
        };
        if status(succ, live) == HandoffStatus::Open {
            return false;
        }
        since = since.max(Some(succ.created_at));
    }
    since.is_some_and(|t| t < cutoff)
}

/// Whether `m` is an automatic draft (origin `auto`) still open and saved
/// before `cutoff`: nobody loaded or continued it in that time.
pub fn is_stale_draft(m: &Memory, cutoff: Option<DateTime<Utc>>) -> bool {
    m.handoff
        .as_ref()
        .is_some_and(|h| h.origin == crate::types::HandoffMeta::ORIGIN_AUTO)
        && m.closed_at.is_none()
        && m.successors.is_empty()
        && cutoff.is_some_and(|c| m.created_at < c)
}

/// The instant before which an open handoff is too old for the digest and
/// for a load without a target: `[handoff] max_age_days` (0 = no limit).
pub fn digest_cutoff(config: &EngramConfig, now: DateTime<Utc>) -> Option<DateTime<Utc>> {
    let days = config.handoff.max_age_days;
    (days > 0)
        .then(|| crate::ops::parsing::days_before(now, u64::from(days)))
        .flatten()
}

/// A [`SuccessorView`] over memories already loaded (gc's plan): every one
/// of them is live.
pub fn view_of<'a>(memories: impl Iterator<Item = &'a Memory>) -> SuccessorView {
    let mut view = SuccessorView::default();
    for m in memories {
        view.live.insert(m.id.clone());
        view.memories.insert(m.id.clone(), m.clone());
    }
    view
}

/// One successor marker that is wrong in a predecessor's file.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct MarkerProblem {
    /// The handoff whose `successors` set is wrong.
    pub predecessor: String,
    /// The successor it lacks (missing) or wrongly names (stale).
    pub successor: String,
}

/// What `doctor` reports about handoff chains (plan D16): the `successors`
/// markers that disagree with the `predecessors` the successors name.
#[derive(Debug, Clone, Default, Serialize)]
pub struct MarkerHealth {
    /// Handoffs in the store.
    pub handoffs: usize,
    /// A live handoff names this predecessor, whose file lacks the marker
    /// (a crash between the two writes, or a file from another device).
    pub missing: Vec<MarkerProblem>,
    /// A predecessor names a successor that is gone or does not name it
    /// back (a delete whose marker removal failed, a hand edit).
    pub stale: Vec<MarkerProblem>,
}

impl MarkerHealth {
    pub fn is_clean(&self) -> bool {
        self.missing.is_empty() && self.stale.is_empty()
    }
}

/// Compare every handoff's `predecessors` with its predecessors'
/// `successors` sets. Side-effect free.
///
/// A predecessor that is gone is not a problem: `predecessors` is write-once
/// and gc removes old handoffs by design. A live id whose file does not parse
/// is never judged: its markers are neither missing nor stale until it reads.
pub async fn marker_health(store: &MemoryStore) -> Result<MarkerHealth> {
    let rows = store.list_filterable().await?;
    let ids: Vec<&str> = rows
        .iter()
        .filter(|r| r.type_ == MemoryType::Handoff)
        .map(|r| r.id.as_str())
        .collect();
    let handoffs: HashMap<String, Memory> = store.get_batch(&ids).await?.into_iter().collect();
    // Which successors exist, read AFTER the files: a marker is written in
    // the same lock as its successor's create (create first), so a marker
    // these files show names a successor that this later read finds. Read
    // before, a save in between made a valid marker look stale.
    let named: Vec<&str> = handoffs
        .values()
        .flat_map(|h| h.successors.iter().map(String::as_str))
        .collect();
    let mut live: HashSet<String> = store.batch_exists(&named).await?;
    // With sync on, a successor live in the fold but with no file here (a
    // newer binary's memory this one cannot write) is live, not stale: a
    // repair that dropped its marker would reopen the predecessor on every
    // device.
    if let Some(sync) = store.sync().cloned() {
        let fold = tokio::task::spawn_blocking(move || sync.fold_summary()).await;
        if let Ok(Ok(fold)) = fold {
            live.extend(
                named
                    .iter()
                    .filter(|id| fold.live.contains_key(**id))
                    .map(|id| id.to_string()),
            );
        }
    }
    let types: HashMap<&str, MemoryType> = rows.iter().map(|r| (r.id.as_str(), r.type_)).collect();
    let mut missing = BTreeSet::new();
    let mut stale = BTreeSet::new();
    let mut health = MarkerHealth {
        handoffs: ids.len(),
        ..Default::default()
    };
    for h in handoffs.values() {
        for p in &h.predecessors {
            if let Some(pred) = handoffs.get(p) {
                if !pred.successors.contains(&h.id) {
                    missing.insert(MarkerProblem {
                        predecessor: p.clone(),
                        successor: h.id.clone(),
                    });
                }
            }
        }
        for s in &h.successors {
            let wrong = if !live.contains(s) {
                true
            } else if let Some(succ) = handoffs.get(s) {
                !succ.predecessors.contains(&h.id)
            } else {
                // Live but unread: an unparseable file (never judged), or
                // (in a hand-edited store) a memory that is not a handoff.
                types
                    .get(s.as_str())
                    .is_some_and(|t| *t != MemoryType::Handoff)
            };
            if wrong {
                stale.insert(MarkerProblem {
                    predecessor: h.id.clone(),
                    successor: s.clone(),
                });
            }
        }
    }
    // Sets: an id listed twice is one problem.
    health.missing = missing.into_iter().collect();
    health.stale = stale.into_iter().collect();
    Ok(health)
}

/// `doctor --fix`: write every missing marker and drop every stale one.
/// Returns what it found before repairing. Each predecessor is one write.
pub async fn repair_markers(store: &MemoryStore) -> Result<MarkerHealth> {
    let health = marker_health(store).await?;
    let mut changes: BTreeMap<&str, (BTreeSet<&str>, BTreeSet<&str>)> = BTreeMap::new();
    for m in &health.missing {
        changes
            .entry(&m.predecessor)
            .or_default()
            .0
            .insert(&m.successor);
    }
    for m in &health.stale {
        changes
            .entry(&m.predecessor)
            .or_default()
            .1
            .insert(&m.successor);
    }
    // Same-visibility rule: a marker is never added across visibilities,
    // or a shared (committed) file could come to name a personal handoff.
    // Such a pair stays reported; it needs a person, not a repair.
    let ends: Vec<&str> = health
        .missing
        .iter()
        .flat_map(|m| [m.predecessor.as_str(), m.successor.as_str()])
        .collect();
    let visibility: HashMap<String, crate::types::Visibility> = store
        .get_batch(&ends)
        .await?
        .into_iter()
        .map(|(id, m)| (id, m.visibility))
        .collect();
    for m in &health.missing {
        let (p, s) = (visibility.get(&m.predecessor), visibility.get(&m.successor));
        if p.is_none() || p != s {
            tracing::warn!(
                "not adding the marker for handoff {} on {}: they differ in visibility",
                m.successor,
                m.predecessor
            );
            if let Some((add, _)) = changes.get_mut(m.predecessor.as_str()) {
                add.remove(m.successor.as_str());
            }
        }
    }
    for (pred, (add, drop)) in changes {
        if add.is_empty() && drop.is_empty() {
            continue;
        }
        store
            .update_with(pred, |m| {
                let mut seen = HashSet::new();
                m.successors
                    .retain(|s| !drop.contains(s.as_str()) && seen.insert(s.clone()));
                for s in &add {
                    if !m.successors.iter().any(|x| x == s) {
                        m.successors.push((*s).to_string());
                    }
                }
                Ok(())
            })
            .await?;
    }
    Ok(health)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{HandoffMeta, Provenance};
    use chrono::Duration;

    fn handoff(id: &str, created: DateTime<Utc>) -> Memory {
        let mut m = Memory::new(MemoryType::Handoff, id, "body", Provenance::human());
        m.id = id.into();
        m.created_at = created;
        m.handoff = Some(HandoffMeta::new(id, HandoffMeta::ORIGIN_AGENT));
        m
    }

    #[test]
    fn status_is_worked_out_from_live_ids() {
        let now = Utc::now();
        let mut a = handoff("a", now);
        assert_eq!(status(&a, |_| true), HandoffStatus::Open);
        a.successors = vec!["b".into()];
        assert_eq!(status(&a, |id| id == "b"), HandoffStatus::Continued);
        // A marker naming a gone handoff does not hide its predecessor.
        assert_eq!(status(&a, |_| false), HandoffStatus::Open);
        a.closed_at = Some(now);
        assert_eq!(status(&a, |_| false), HandoffStatus::Closed);
    }

    #[test]
    fn gc_keeps_open_handoffs_and_those_with_an_open_successor() {
        let long_ago = Utc::now() - Duration::days(200);
        let cutoff = Utc::now() - Duration::days(90);
        let mut a = handoff("a", long_ago);
        let b = handoff("b", long_ago);
        // Open: kept.
        assert!(!gc_due(&a, &view_of([&a, &b].into_iter()), cutoff));
        // Continued by an open successor: kept.
        a.successors = vec!["b".into()];
        assert!(!gc_due(&a, &view_of([&a, &b].into_iter()), cutoff));
        // Continued by a closed successor, long ago: due.
        let mut b_closed = b.clone();
        b_closed.closed_at = Some(long_ago);
        assert!(gc_due(&a, &view_of([&a, &b_closed].into_iter()), cutoff));
        // Continued recently: kept.
        let mut b_recent = b_closed.clone();
        b_recent.created_at = Utc::now();
        assert!(!gc_due(&a, &view_of([&a, &b_recent].into_iter()), cutoff));
        // Closed long ago, no successor: due; closed recently: kept.
        let mut c = handoff("c", long_ago);
        c.closed_at = Some(long_ago);
        assert!(gc_due(&c, &view_of([&c].into_iter()), cutoff));
        c.closed_at = Some(Utc::now());
        assert!(!gc_due(&c, &view_of([&c].into_iter()), cutoff));
        // An automatic draft still open: due once drafted before the
        // cutoff and never loaded.
        let mut e = handoff("e", long_ago);
        e.handoff.as_mut().unwrap().origin = crate::types::HandoffMeta::ORIGIN_AUTO.into();
        assert!(gc_due(&e, &view_of([&e].into_iter()), cutoff));
        e.loaded_by_sessions.push("s1".into());
        assert!(!gc_due(&e, &view_of([&e].into_iter()), cutoff));
        let mut f = handoff("f", Utc::now());
        f.handoff.as_mut().unwrap().origin = crate::types::HandoffMeta::ORIGIN_AUTO.into();
        assert!(!gc_due(&f, &view_of([&f].into_iter()), cutoff));
        // Not a handoff: never by this rule.
        let mut d = Memory::new(MemoryType::Context, "d", "x", Provenance::human());
        d.closed_at = Some(long_ago);
        assert!(!gc_due(&d, &view_of([&d].into_iter()), cutoff));
    }

    #[test]
    fn a_live_successor_gc_cannot_read_keeps_the_handoff() {
        let long_ago = Utc::now() - Duration::days(200);
        let mut a = handoff("a", long_ago);
        a.successors = vec!["b".into()];
        let mut view = view_of([&a].into_iter());
        view.live.insert("b".into());
        assert!(!gc_due(&a, &view, Utc::now()));
    }
}

#[cfg(test)]
mod store_tests {
    use super::*;
    use crate::ops::links::{link, unlink, EdgeRef, LinkParams};
    use crate::ops::usage::Surface;
    use crate::storage::InMemoryRegistry;
    use crate::types::{HandoffMeta, LinkKind, LinkOrigin, Provenance, Visibility};
    use tempfile::TempDir;

    async fn store() -> (TempDir, MemoryStore) {
        let dir = TempDir::new().unwrap();
        let store = MemoryStore::init(dir.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        (dir, store)
    }

    fn handoff(id: &str, predecessors: &[&str]) -> Memory {
        let mut m = Memory::new(MemoryType::Handoff, id, "body", Provenance::human());
        m.id = format!("{id:0<8}-0000-7000-8000-000000000000");
        m.handoff = Some(HandoffMeta::new(id, HandoffMeta::ORIGIN_AGENT));
        m.visibility = Visibility::Personal;
        m.predecessors = predecessors
            .iter()
            .map(|p| format!("{p:0<8}-0000-7000-8000-000000000000"))
            .collect();
        m
    }

    fn id(short: &str) -> String {
        format!("{short:0<8}-0000-7000-8000-000000000000")
    }

    fn problem(p: &str, s: &str) -> MarkerProblem {
        MarkerProblem {
            predecessor: id(p),
            successor: id(s),
        }
    }

    /// A chain saved with `create_with_updates` is clean; a lost marker and
    /// a marker naming a gone or unrelated handoff are reported, and the
    /// repair fixes both in the predecessor's file.
    #[tokio::test]
    async fn markers_are_checked_and_repaired() {
        let (_dir, store) = store().await;
        let a = handoff("a", &[]);
        store.create(&a).await.unwrap();
        store
            .create_with_updates(&handoff("b", &["a"]), &[id("a")], |m| {
                m.successors.push(id("b"));
                Ok(())
            })
            .await
            .unwrap();
        let clean = marker_health(&store).await.unwrap();
        assert_eq!(clean.handoffs, 2);
        assert!(clean.is_clean(), "{clean:?}");

        // A successor whose marker was never written, a marker naming a
        // handoff that never existed, and one naming a handoff that does not
        // continue it.
        store.create(&handoff("c", &["a"])).await.unwrap();
        store.create(&handoff("d", &[])).await.unwrap();
        store
            .update_with(&id("a"), |m| {
                m.successors.push(id("e"));
                m.successors.push(id("d"));
                Ok(())
            })
            .await
            .unwrap();
        // A predecessor that is gone is expected (gc), never reported. One
        // listed twice is one problem.
        store.create(&handoff("f", &["gone"])).await.unwrap();
        store.create(&handoff("g", &["a", "a"])).await.unwrap();

        let found = repair_markers(&store).await.unwrap();
        assert_eq!(found.missing, vec![problem("a", "c"), problem("a", "g")]);
        assert_eq!(found.stale, vec![problem("a", "d"), problem("a", "e")]);
        let after = marker_health(&store).await.unwrap();
        assert!(after.is_clean(), "{after:?}");
        let mut succ = store.get(&id("a")).await.unwrap().successors;
        succ.sort();
        assert_eq!(succ, vec![id("b"), id("c"), id("g")]);
    }

    /// The chain is drawn as `continues` edges from both files, so the edge
    /// health check and the dashboard see one edge; `link` and `unlink`
    /// never write one, and a `learned` edge starts at a handoff.
    #[tokio::test]
    async fn the_chain_is_a_continues_edge_only_save_writes() {
        let (_dir, store) = store().await;
        store.create(&handoff("a", &[])).await.unwrap();
        store
            .create_with_updates(&handoff("b", &["a"]), &[id("a")], |m| {
                m.successors.push(id("b"));
                Ok(())
            })
            .await
            .unwrap();
        let rows = crate::storage::edge_index::dedupe(store.list_edge_rows().await.unwrap());
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].kind, LinkKind::Continues);
        assert_eq!(
            (rows[0].src_id.clone(), rows[0].dst_id.clone()),
            (id("b"), id("a"))
        );

        let params = |src: &str, kind: LinkKind, dst: &str| LinkParams {
            src: src.to_string(),
            kind,
            dst: dst.to_string(),
            dst_store: None,
            confidence: None,
            origin: LinkOrigin::Agent,
            status: None,
            note: None,
        };
        let err = link(
            &store,
            params(&id("b"), LinkKind::Continues, &id("a")),
            Surface::Cli,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("handoff save"), "{err}");
        let err = unlink(
            &store,
            EdgeRef {
                src: id("b"),
                kind: LinkKind::Continues,
                dst: id("a"),
                dst_store: None,
            },
            Surface::Cli,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("never changes"), "{err}");

        let fact = Memory::new(MemoryType::Hazard, "fact", "body", Provenance::human());
        store.create(&fact).await.unwrap();
        let err = link(
            &store,
            params(&fact.id, LinkKind::Learned, &id("a")),
            Surface::Cli,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("not a handoff"), "{err}");
        link(
            &store,
            params(&id("b"), LinkKind::Learned, &fact.id),
            Surface::Cli,
        )
        .await
        .unwrap();

        // Gone predecessors are not dangling edges (gc removes them by
        // design); the marker check covers the chain.
        store.delete(&id("a")).await.unwrap();
        let health = crate::ops::links::edge_health(&store).await.unwrap();
        assert!(health.dangling.is_empty(), "{health:?}");
    }

    /// The mirrored rows keep the edges table in step through a save and a
    /// delete, and a shared handoff naming a personal predecessor is a leak
    /// doctor reports.
    #[tokio::test]
    async fn the_chain_rows_stay_in_step_and_leaks_are_reported() {
        let (_dir, store) = store().await;
        store.create(&handoff("a", &[])).await.unwrap();
        let mut b = handoff("b", &["a"]);
        b.visibility = Visibility::Shared;
        store
            .create_with_updates(&b, &[id("a")], |m| {
                m.successors.push(id("b"));
                Ok(())
            })
            .await
            .unwrap();
        let health = crate::ops::links::edge_health(&store).await.unwrap();
        assert_eq!(health.table_drift, 0, "{health:?}");
        assert_eq!(health.personal_leaks.len(), 1, "{health:?}");
        assert_eq!(health.personal_leaks[0].kind, LinkKind::Continues);
        store.delete(&id("b")).await.unwrap();
        let health = crate::ops::links::edge_health(&store).await.unwrap();
        assert_eq!(health.table_drift, 0, "{health:?}");
        assert_eq!(health.total, 0, "{health:?}");
    }

    /// A chained handoff keeps its visibility: the other handoffs' files
    /// name it.
    #[tokio::test]
    async fn a_chained_handoff_keeps_its_visibility() {
        let (_dir, store) = store().await;
        store.create(&handoff("a", &[])).await.unwrap();
        store
            .create_with_updates(&handoff("b", &["a"]), &[id("a")], |m| {
                m.successors.push(id("b"));
                Ok(())
            })
            .await
            .unwrap();
        for h in ["a", "b"] {
            let mut params = crate::ops::update::tests::empty_update_params();
            params.visibility = Some(Visibility::Shared);
            let err = crate::ops::update_memory(&store, &id(h), params, None, Surface::Cli)
                .await
                .unwrap_err();
            assert!(err.to_string().contains("chained"), "{err}");
        }
        // Once every other end is gone, nothing names it any more.
        store.delete(&id("a")).await.unwrap();
        let mut params = crate::ops::update::tests::empty_update_params();
        params.visibility = Some(Visibility::Shared);
        crate::ops::update_memory(&store, &id("b"), params, None, Surface::Cli)
            .await
            .unwrap();
        store.create(&handoff("c", &[])).await.unwrap();
        let mut params = crate::ops::update::tests::empty_update_params();
        params.visibility = Some(Visibility::Shared);
        crate::ops::update_memory(&store, &id("c"), params, None, Surface::Cli)
            .await
            .unwrap();
    }
}

#[cfg(test)]
mod ops_tests;
