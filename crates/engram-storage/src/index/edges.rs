//! The derived `edges` table (schema v0.9.0): every typed edge between
//! memories, queryable from both ends.
//!
//! # Derived, never authoritative
//!
//! Edges are *meaning*, so they live in the `.md` files: a memory's outbound
//! [`Link`]s in its hidden block, plus the older `supersedes` /
//! `superseded_by` fields, which stay canonical for that kind, and a
//! handoff's `predecessors` / `successors` (kind `continues`). This table is
//! rebuilt from those files by every `reindex` (including the on-open schema
//! migration) and maintained by every write, so it can never hold an edge no
//! file declares. Its only job is the question a file cannot answer cheaply:
//! *what points at this memory?*
//!
//! # Rows are owned by the file that declared them
//!
//! `owner_id` is the memory whose file produced the row. It is usually the
//! source, but not always: `B.superseded_by = A` is declared in **B**'s file
//! and describes the edge A → B. Every write replaces exactly the rows its
//! memory owns (`replace_owned` in `backend::lance::edges`), so a rewrite of A can never delete the
//! row B's file contributes. The price is that one logical edge can appear
//! twice — `A.supersedes = [B]` and `B.superseded_by = A` both describe
//! A → B — which [`dedupe`] folds on read. That is the mirror the plan asks
//! for: neither field can drift from the table, because the table has no
//! state of its own.
//!
//! # Lifecycle
//!
//! - Created lazily, under the write lock, by the first write or reindex
//!   that needs it — never on open, so a read-only consumer (`backend::lance::edges::open`) sees a
//!   missing table as "no edges" and leaves it missing.
//! - A deleted memory's *own* rows go with it; edges *into* it stay, now
//!   dangling, which is legal (it always was for `supersedes`).

use std::collections::{HashMap, HashSet};

use chrono::{DateTime, Utc};
use serde::Serialize;

use engram_types::{Link, LinkKind, LinkOrigin, LinkStatus, Memory, ProvenanceSource};

/// Which file field declared an edge row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeField {
    /// A [`Link`] in the owner's `links` list.
    Links,
    /// An id in the owner's canonical `supersedes` list (owner → id).
    Supersedes,
    /// The owner's `superseded_by` (that id → owner).
    SupersededBy,
    /// An id in a handoff's write-once `predecessors` (owner → id, kind
    /// `continues`).
    Predecessors,
    /// An id in a handoff's `successors` set (that id → owner, kind
    /// `continues`).
    Successors,
}

impl EdgeField {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Links => "links",
            Self::Supersedes => "supersedes",
            Self::SupersededBy => "superseded_by",
            Self::Predecessors => "predecessors",
            Self::Successors => "successors",
        }
    }

    pub(crate) fn parse(s: &str) -> Self {
        match s {
            "supersedes" => Self::Supersedes,
            "superseded_by" => Self::SupersededBy,
            "predecessors" => Self::Predecessors,
            "successors" => Self::Successors,
            _ => Self::Links,
        }
    }
}

/// One row of the `edges` table.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EdgeRow {
    /// The memory whose file declared this row (module docs).
    pub owner_id: String,
    pub src_id: String,
    pub dst_id: String,
    /// `None` = same store as the source.
    pub dst_store: Option<String>,
    pub kind: LinkKind,
    pub confidence: f64,
    pub origin: LinkOrigin,
    pub status: LinkStatus,
    pub created_at: DateTime<Utc>,
    /// The source's validity window is closed. Known only when the owner IS
    /// the source; a `superseded_by` mirror row records `false` and the
    /// reader resolves it against the node set.
    pub src_invalidated: bool,
    pub note: Option<String>,
    pub field: EdgeField,
}

impl EdgeRow {
    /// Identity of the *logical* edge, ignoring which file declared it.
    ///
    /// A same-store symmetric edge is keyed on its sorted endpoints: two
    /// concurrent `link A related_to B` / `link B related_to A` can each store
    /// a copy (the one-copy check runs before the write lock), and those two
    /// rows are one edge.
    pub fn edge_key(&self) -> (String, String, String, Option<String>) {
        let (a, b) =
            if self.kind.is_symmetric() && self.dst_store.is_none() && self.dst_id < self.src_id {
                (&self.dst_id, &self.src_id)
            } else {
                (&self.src_id, &self.dst_id)
            };
        (
            a.clone(),
            b.clone(),
            self.kind.as_str().to_string(),
            self.dst_store.clone(),
        )
    }

    /// Primary key of the row (owner + field + logical edge).
    pub fn row_key(&self) -> String {
        format!(
            "{}\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{}",
            self.owner_id,
            self.field.as_str(),
            self.src_id,
            self.kind.as_str(),
            self.dst_store.as_deref().unwrap_or(""),
            self.dst_id
        )
    }
}

/// Every edge row `memory`'s file declares.
///
/// `supersedes` and `superseded_by` are mirrored here (module docs). When a
/// `links` entry of kind `supersedes` names the same target as the canonical
/// list — what `confirm_contradiction_direction` writes, to keep the
/// reviewer's note and the edge's origin — the link's row wins and the
/// canonical one is folded into it, so the owner contributes one row per edge.
pub fn edges_of(memory: &Memory) -> Vec<EdgeRow> {
    let now_invalid = memory.is_invalidated();
    let at = memory.updated_at;
    let mirror_origin = match memory.provenance.source {
        ProvenanceSource::Human => LinkOrigin::Human,
        _ => LinkOrigin::Agent,
    };
    let mut rows: Vec<EdgeRow> = Vec::new();
    let mut seen: HashSet<(String, String, String, Option<String>)> = HashSet::new();
    let mut push = |row: EdgeRow, rows: &mut Vec<EdgeRow>| {
        if seen.insert(row.edge_key()) {
            rows.push(row);
        }
    };
    for link in &memory.links {
        // `supersedes` is canonical in its own field: a `links` entry of that
        // kind only carries metadata for an edge the field actually records,
        // and only a confirmed one (a supersession is never proposed or
        // rejected — rejecting one is removing it). `MemoryUpdate.supersedes`
        // replaces the field wholesale, so an entry can outlive its edge; it
        // must not then keep claiming one in the table.
        if link.kind == LinkKind::Supersedes
            && link.store.is_none()
            && (!memory.supersedes.contains(&link.to) || link.status != LinkStatus::Confirmed)
        {
            continue;
        }
        if link.kind == LinkKind::Continues {
            continue;
        }
        push(row_from_link(memory, link, now_invalid), &mut rows);
    }
    for target in &memory.supersedes {
        push(
            EdgeRow {
                owner_id: memory.id.clone(),
                src_id: memory.id.clone(),
                dst_id: target.clone(),
                dst_store: None,
                kind: LinkKind::Supersedes,
                confidence: 1.0,
                origin: mirror_origin.clone(),
                status: LinkStatus::Confirmed,
                created_at: at,
                src_invalidated: now_invalid,
                note: None,
                field: EdgeField::Supersedes,
            },
            &mut rows,
        );
    }
    // A handoff's chain (`continues`) is canonical in its two fields, like
    // `supersedes`: a `links` entry of that kind is never written, and one
    // found in a file is inert (skipped in the loop above).
    for target in &memory.predecessors {
        push(
            continues_row(
                memory,
                &memory.id,
                target,
                at,
                now_invalid,
                EdgeField::Predecessors,
            ),
            &mut rows,
        );
    }
    for successor in &memory.successors {
        push(
            continues_row(
                memory,
                successor,
                &memory.id,
                at,
                false,
                EdgeField::Successors,
            ),
            &mut rows,
        );
    }
    if let Some(successor) = &memory.superseded_by {
        push(
            EdgeRow {
                owner_id: memory.id.clone(),
                src_id: successor.clone(),
                dst_id: memory.id.clone(),
                dst_store: None,
                kind: LinkKind::Supersedes,
                confidence: 1.0,
                origin: mirror_origin,
                status: LinkStatus::Confirmed,
                created_at: memory.invalidated_at.unwrap_or(at),
                src_invalidated: false,
                note: None,
                field: EdgeField::SupersededBy,
            },
            &mut rows,
        );
    }
    rows
}

fn continues_row(
    owner: &Memory,
    src: &str,
    dst: &str,
    at: DateTime<Utc>,
    src_invalidated: bool,
    field: EdgeField,
) -> EdgeRow {
    EdgeRow {
        owner_id: owner.id.clone(),
        src_id: src.to_string(),
        dst_id: dst.to_string(),
        dst_store: None,
        kind: LinkKind::Continues,
        confidence: 1.0,
        origin: LinkOrigin::Agent,
        status: LinkStatus::Confirmed,
        created_at: at,
        src_invalidated,
        note: None,
        field,
    }
}

fn row_from_link(memory: &Memory, link: &Link, src_invalidated: bool) -> EdgeRow {
    EdgeRow {
        owner_id: memory.id.clone(),
        src_id: memory.id.clone(),
        dst_id: link.to.clone(),
        dst_store: link.store.clone(),
        kind: link.kind.clone(),
        confidence: link.confidence,
        origin: link.origin.clone(),
        status: link.status.clone(),
        created_at: link.at.unwrap_or(memory.updated_at),
        src_invalidated,
        note: link.note.clone(),
        field: EdgeField::Links,
    }
}

/// How decided a review state is: confirmed > rejected > proposed, so a
/// reviewer's "no" on one copy of a symmetric edge is never shadowed by a
/// stale `proposed` copy in the other file.
fn status_rank(s: &LinkStatus) -> u8 {
    match s {
        LinkStatus::Confirmed => 3,
        LinkStatus::Rejected => 2,
        LinkStatus::Proposed => 1,
        LinkStatus::Other(_) => 0,
    }
}

/// Fold rows that describe the same logical edge (module docs), preferring
/// the row the *source* declared — it carries the edge's real metadata — and
/// between two copies of a symmetric edge the more decided status, then the
/// copy whose owner id sorts first. That last tie-break makes the pick
/// independent of scan order (a rewrite of either file reorders the scan),
/// so a reader keying on the kept row — the dashboard's relation ids and
/// paging — sees the same row every time. Order of first appearance is kept.
pub fn dedupe(rows: Vec<EdgeRow>) -> Vec<EdgeRow> {
    let mut index: HashMap<(String, String, String, Option<String>), usize> = HashMap::new();
    let mut out: Vec<EdgeRow> = Vec::new();
    for row in rows {
        match index.get(&row.edge_key()) {
            Some(&i) => {
                // Prefer the source-declared row (it carries the metadata);
                // between two copies of a symmetric edge, the more decided
                // review state (confirmed > rejected > proposed) wins.
                let (new, old) = (status_rank(&row.status), status_rank(&out[i].status));
                let better = (out[i].owner_id != out[i].src_id && row.owner_id == row.src_id)
                    || (row.kind.is_symmetric()
                        && (new > old || (new == old && row.owner_id < out[i].owner_id)));
                if better {
                    out[i] = row;
                }
            }
            None => {
                index.insert(row.edge_key(), out.len());
                out.push(row);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use engram_types::{MemoryType, Provenance};

    fn mem(id: &str) -> Memory {
        let mut m = Memory::new(MemoryType::Decision, "s", "c", Provenance::human());
        m.id = id.to_string();
        m
    }

    #[test]
    fn supersedes_fields_are_mirrored_and_folded_with_a_link() {
        let mut a = mem("a");
        a.supersedes = vec!["b".into()];
        let mut link = Link::new("b", LinkKind::Supersedes, LinkOrigin::Nli);
        link.note = Some("reviewed".into());
        a.links.push(link);
        let rows = edges_of(&a);
        assert_eq!(rows.len(), 1, "link and canonical field describe one edge");
        assert_eq!(rows[0].field, EdgeField::Links);
        assert_eq!(rows[0].note.as_deref(), Some("reviewed"));

        let mut b = mem("b");
        b.superseded_by = Some("a".into());
        let b_rows = edges_of(&b);
        assert_eq!(b_rows[0].src_id, "a");
        assert_eq!(b_rows[0].dst_id, "b");
        assert_eq!(b_rows[0].owner_id, "b");

        // The two files describe the same edge; the source's row wins.
        let folded = dedupe(b_rows.into_iter().chain(rows).collect());
        assert_eq!(folded.len(), 1);
        assert_eq!(folded[0].owner_id, "a");
    }

    /// A handoff's chain is mirrored from both files as `continues` rows,
    /// which fold into one edge from the successor to the predecessor.
    #[test]
    fn handoff_chains_are_mirrored_and_folded() {
        let mut h = mem("h");
        h.predecessors = vec!["p".into()];
        let mut p = mem("p");
        p.successors = vec!["h".into()];
        // A hand-written `continues` link entry is inert.
        p.links
            .push(Link::new("x", LinkKind::Continues, LinkOrigin::Human));
        let (rh, rp) = (edges_of(&h), edges_of(&p));
        assert_eq!(rh.len(), 1);
        assert_eq!(rp.len(), 1);
        assert_eq!(rh[0].field, EdgeField::Predecessors);
        assert_eq!(rp[0].field, EdgeField::Successors);
        assert_eq!((rp[0].src_id.as_str(), rp[0].dst_id.as_str()), ("h", "p"));
        assert_eq!(rp[0].owner_id, "p");
        for r in rh.iter().chain(&rp) {
            assert_eq!(r.kind, LinkKind::Continues);
            assert_eq!(EdgeField::parse(r.field.as_str()), r.field);
        }
        let folded = dedupe(rp.into_iter().chain(rh).collect());
        assert_eq!(folded.len(), 1);
        assert_eq!(folded[0].owner_id, "h");
    }

    /// Two copies of one symmetric edge with the same status fold to the
    /// same row whichever the scan returns first.
    #[test]
    fn symmetric_copies_fold_to_the_same_row_in_any_order() {
        let mut a = mem("a");
        a.links
            .push(Link::new("b", LinkKind::RelatedTo, LinkOrigin::Human));
        let mut b = mem("b");
        b.links
            .push(Link::new("a", LinkKind::RelatedTo, LinkOrigin::Human));
        let (ra, rb) = (edges_of(&a), edges_of(&b));
        let one = dedupe(ra.iter().cloned().chain(rb.iter().cloned()).collect());
        let two = dedupe(rb.into_iter().chain(ra).collect());
        assert_eq!((one.len(), two.len()), (1, 1));
        assert_eq!(one[0].owner_id, "a");
        assert_eq!(two[0].owner_id, "a");
    }

    /// Review p3-storage #4: `MemoryUpdate.supersedes` replaces the field
    /// wholesale and can leave a `supersedes` link entry behind; that entry
    /// must not keep claiming an edge the canonical field no longer records.
    /// Likewise a non-confirmed `supersedes` entry (hand-written) is inert.
    #[test]
    fn a_supersedes_entry_without_its_field_is_not_an_edge() {
        let mut a = mem("a");
        a.links
            .push(Link::new("b", LinkKind::Supersedes, LinkOrigin::Human));
        assert!(edges_of(&a).is_empty(), "{:?}", edges_of(&a));
        a.supersedes = vec!["b".into()];
        a.links[0].status = LinkStatus::Rejected;
        let rows = edges_of(&a);
        assert_eq!(rows.len(), 1);
        assert_eq!(
            rows[0].field,
            EdgeField::Supersedes,
            "the field row, confirmed"
        );
        assert_eq!(rows[0].status, LinkStatus::Confirmed);
    }

    /// Review p3-storage #9: two concurrent opposite links of a symmetric
    /// kind can each store a copy; they are one edge.
    #[test]
    fn swapped_symmetric_copies_fold_into_one_edge() {
        let mut a = mem("a");
        let mut l = Link::new("b", LinkKind::Contradicts, LinkOrigin::Nli);
        l.status = LinkStatus::Proposed;
        a.links.push(l);
        let mut b = mem("b");
        b.links
            .push(Link::new("a", LinkKind::Contradicts, LinkOrigin::Human));
        let folded = dedupe(edges_of(&a).into_iter().chain(edges_of(&b)).collect());
        assert_eq!(folded.len(), 1, "{folded:?}");
        assert_eq!(
            folded[0].status,
            LinkStatus::Confirmed,
            "the decided copy wins"
        );
        // A directed kind in both directions is two edges.
        let mut c = mem("c");
        c.links
            .push(Link::new("d", LinkKind::Supports, LinkOrigin::Human));
        let mut d = mem("d");
        d.links
            .push(Link::new("c", LinkKind::Supports, LinkOrigin::Human));
        assert_eq!(
            dedupe(edges_of(&c).into_iter().chain(edges_of(&d)).collect()).len(),
            2
        );
    }
}
