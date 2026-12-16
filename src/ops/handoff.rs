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

use crate::storage::SuccessorView;
use crate::types::{Memory, MemoryType};
use chrono::{DateTime, Utc};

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
/// live successor's `created_at`) or closed before `cutoff`.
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
        return false;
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
