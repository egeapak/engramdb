//! Memories as ops, and ops as memories (§6.5 of the server plan).
//!
//! [`diff_ops`] turns one memory write into the ops that make the store's
//! fold equal the memory as written: a `create` when the fold does not know
//! the memory, otherwise a `set` per changed field, link ops per changed
//! link, observed-remove ops per changed set element and challenge ops per
//! changed challenge. The diff is **semantic**: it compares parsed values,
//! never file bytes, so rewriting a file in another layout (`migrate`,
//! `rollback`) or writing an unchanged memory produces no op.
//!
//! [`memory_from_state`] is the inverse: the memory a folded state
//! materializes to. `memory_from_state(diff_ops(None, m))` equals `m` up to
//! the order of the list-shaped structures (links by key, set elements
//! sorted, challenges by time), which the fold does not keep.
//!
//! # Fields
//!
//! A field is a top-level key of the memory's JSON form (`serde_json`), and
//! a list (`tags`, `physical`, `logical`, `audience`) is one field. Only the
//! fields this binary knows ([`KNOWN_FIELDS`]) are diffed: a field a newer
//! binary wrote is in the fold but not in this binary's [`Memory`], and a
//! diff that read its absence as "cleared" would erase it on every replica.
//! An absent optional field and an explicit `null` are the same value.
//!
//! # Links
//!
//! A link's key is `(to, kind, store)`; its other keys are attributes.
//!
//! - A link whose status is `proposed`, on a key the fold has not decided,
//!   becomes `link_propose`, so it never changes an edge another replica
//!   confirmed, rejected or removed (the fold drops a proposal on a decided
//!   key). The diff reads this from the data; no caller has to say that a
//!   write is a proposal. A proposed link on a key the fold has removed
//!   produces no op at all: the fold would ignore it.
//! - Any other new or changed link becomes `link_put`. The first put on a
//!   key that had only a proposal carries every attribute, because the put
//!   ends the proposal's attributes in the fold; later puts carry only the
//!   attributes that changed (a removed attribute as `null`).
//! - A link the fold has and the memory no longer lists becomes `link_del`.
//!
//! # Challenges
//!
//! A challenge's id is [`challenge_id`]: the SHA-256 of its timestamp, agent
//! and evidence. The same challenge written on two replicas is one
//! challenge.

use super::state::MemoryState;
use crate::error::{Result, StorageError};
use engram_types::sync::{LinkKey, OpBody};
use engram_types::{Challenge, Link, Memory};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

/// The memory fields this binary writes, as `create`/`set` field names.
/// Every top-level key of a memory's JSON form is either here or in
/// [`engram_types::sync::STRUCTURED_FIELDS`] (pinned by a test).
pub const KNOWN_FIELDS: [&str; 29] = [
    "type",
    "epistemic",
    "valid_while",
    "valid_from",
    "invalidated_at",
    "superseded_by",
    "summary",
    "title",
    "content",
    "details",
    "physical",
    "logical",
    "tags",
    "criticality",
    "decay",
    "provenance",
    "confidence",
    "status",
    "visibility",
    "audience",
    "verified_at",
    "created_at",
    "updated_at",
    "accessed_at",
    "expires_at",
    "handoff",
    "predecessors",
    "closed_at",
    "closed_reason",
];

/// Fields a memory's `create` sets once and nothing changes after: once the
/// fold holds the memory, a `set` is never sent for one. A handoff's `handoff` and
/// `predecessors` are fixed at save (no cycle can form, and no two devices
/// can race on them); a file edited by hand, or a binary that dropped a key
/// it did not know, cannot change them on every replica.
pub const WRITE_ONCE_FIELDS: [&str; 2] = ["handoff", "predecessors"];

pub(crate) const SET_SUPERSEDES: &str = "supersedes";
const SET_SOURCE_SESSIONS: &str = "source_sessions";
const SET_SUCCESSORS: &str = "successors";
const SET_LOADED_BY_SESSIONS: &str = "loaded_by_sessions";

/// The id of a challenge: hex SHA-256 over its timestamp, agent and
/// evidence, each length-prefixed so no two different challenges share a
/// preimage.
pub fn challenge_id(c: &Challenge) -> String {
    let mut h = Sha256::new();
    let ts = serde_json::to_string(&c.timestamp).unwrap_or_default();
    for part in [
        ts.as_bytes(),
        c.agent_id.as_deref().unwrap_or("").as_bytes(),
        c.evidence.as_bytes(),
    ] {
        h.update((part.len() as u64).to_le_bytes());
        h.update(part);
    }
    engram_types::hex::lower_hex(&h.finalize())
}

/// The key of a link.
pub fn link_key(link: &Link) -> LinkKey {
    LinkKey {
        to: link.to.clone(),
        kind: link.kind.as_str().to_string(),
        store: link.store.clone(),
    }
}

/// A link's attributes: every key of its JSON form but the key fields,
/// without `null`s.
pub fn link_attrs(link: &Link) -> Map<String, Value> {
    let mut m = match serde_json::to_value(link) {
        Ok(Value::Object(m)) => m,
        _ => Map::new(),
    };
    for k in ["to", "kind", "store"] {
        m.remove(k);
    }
    m.retain(|_, v| !v.is_null());
    m
}

/// The known fields of a memory, as written in a `create`. `null`s are
/// left out: an absent field is the same value.
pub fn memory_fields(memory: &Memory) -> Result<Map<String, Value>> {
    let Value::Object(mut all) = serde_json::to_value(memory)? else {
        return Err(StorageError::Validation(
            "a memory did not serialize to an object".into(),
        ));
    };
    all.retain(|k, v| KNOWN_FIELDS.contains(&k.as_str()) && !v.is_null());
    Ok(all)
}

fn without_nulls(m: Map<String, Value>) -> Map<String, Value> {
    m.into_iter().filter(|(_, v)| !v.is_null()).collect()
}

/// The links of a memory by key. A key listed twice (a hand-edited file)
/// keeps its last entry, as the fold would.
fn links_by_key(memory: &Memory) -> BTreeMap<LinkKey, (bool, Map<String, Value>)> {
    memory
        .links
        .iter()
        .map(|l| {
            let proposed = l.status == engram_types::LinkStatus::Proposed;
            (link_key(l), (proposed, link_attrs(l)))
        })
        .collect()
}

/// The ops that bring `state` (the fold's view of the memory; `None` when
/// it has none) to `post`. Empty when they already agree.
///
/// A memory the fold has not seen created (no state, or only ops that came
/// before its `create`) gets a `create` with every field, plus one op per
/// link, set element and challenge.
pub fn diff_ops(state: Option<&MemoryState>, post: &Memory) -> Result<Vec<OpBody>> {
    let mem = post.id.clone();
    let fields = memory_fields(post)?;
    let mut out = Vec::new();
    let state = state.filter(|s| s.exists());

    match state {
        None => out.push(OpBody::Create {
            mem: mem.clone(),
            fields,
        }),
        Some(st) => {
            for f in KNOWN_FIELDS {
                let new = fields.get(f).unwrap_or(&Value::Null);
                let old = st.fields.get(f).map(|l| &l.val).unwrap_or(&Value::Null);
                if WRITE_ONCE_FIELDS.contains(&f) {
                    continue;
                }
                if new != old {
                    out.push(OpBody::Set {
                        mem: mem.clone(),
                        field: f.to_string(),
                        val: new.clone(),
                    });
                }
            }
        }
    }

    // Links.
    let post_links = links_by_key(post);
    for (key, (proposed, attrs)) in &post_links {
        let fold = state.and_then(|s| s.links.get(key));
        let decided = fold.is_some_and(|l| l.put.is_some() || l.del.is_some());
        let visible = fold.and_then(|l| l.visible_attrs()).map(without_nulls);
        if *proposed && decided && visible.is_none() {
            // A proposal on a key another write removed: the fold would
            // drop it (a decided key is never re-proposed), so it is not
            // sent at all.
            continue;
        }
        if *proposed && !decided {
            if visible.as_ref() != Some(attrs) {
                out.push(OpBody::LinkPropose {
                    mem: mem.clone(),
                    key: key.clone(),
                    attrs: attrs.clone(),
                });
            }
            continue;
        }
        match (decided, visible) {
            // Present and decided: only the attributes that changed.
            (true, Some(old)) => {
                let mut changed = Map::new();
                for (k, v) in attrs {
                    if old.get(k) != Some(v) {
                        changed.insert(k.clone(), v.clone());
                    }
                }
                for k in old.keys() {
                    if !attrs.contains_key(k) {
                        changed.insert(k.clone(), Value::Null);
                    }
                }
                if !changed.is_empty() {
                    out.push(OpBody::LinkPut {
                        mem: mem.clone(),
                        key: key.clone(),
                        attrs: changed,
                    });
                }
            }
            // New, removed before, or only proposed: every attribute.
            _ => out.push(OpBody::LinkPut {
                mem: mem.clone(),
                key: key.clone(),
                attrs: attrs.clone(),
            }),
        }
    }
    if let Some(st) = state {
        for (key, l) in &st.links {
            if l.present() && !post_links.contains_key(key) {
                out.push(OpBody::LinkDel {
                    mem: mem.clone(),
                    key: key.clone(),
                });
            }
        }
    }

    // Observed-remove sets.
    for (set, elems) in [
        (SET_SUPERSEDES, &post.supersedes),
        (SET_SOURCE_SESSIONS, &post.source_sessions),
        (SET_SUCCESSORS, &post.successors),
        (SET_LOADED_BY_SESSIONS, &post.loaded_by_sessions),
    ] {
        let want: BTreeSet<&str> = elems.iter().map(String::as_str).collect();
        let have = state.and_then(|s| s.sets.get(set));
        for elem in &want {
            if !have.is_some_and(|h| h.get(*elem).is_some_and(|e| e.present())) {
                out.push(OpBody::ElemAdd {
                    mem: mem.clone(),
                    set: set.to_string(),
                    elem: elem.to_string(),
                });
            }
        }
        if let Some(have) = have {
            for (elem, e) in have {
                if e.present() && !want.contains(elem.as_str()) {
                    out.push(OpBody::ElemDel {
                        mem: mem.clone(),
                        set: set.to_string(),
                        elem: elem.clone(),
                        tags: e.adds.iter().copied().collect(),
                    });
                }
            }
        }
    }

    // Challenges.
    let mut post_cids = BTreeSet::new();
    for c in &post.challenges {
        let cid = challenge_id(c);
        let fold = state.and_then(|s| s.challenges.get(&cid));
        // A cleared id stays cleared in the fold, so re-adding it would be
        // an op that changes nothing, sent on every write while the file
        // still lists it (the fold ahead of the file).
        let present = fold.is_some_and(|c| c.present() || c.cleared);
        if !present && post_cids.insert(cid.clone()) {
            out.push(OpBody::ChallengeAdd {
                mem: mem.clone(),
                cid,
                challenge: serde_json::to_value(c)?,
            });
        } else {
            post_cids.insert(cid);
        }
    }
    if let Some(st) = state {
        let gone: Vec<String> = st
            .challenges
            .iter()
            .filter(|(cid, c)| c.present() && !post_cids.contains(cid.as_str()))
            .map(|(cid, _)| cid.clone())
            .collect();
        if !gone.is_empty() {
            out.push(OpBody::ChallengeClear { mem, cids: gone });
        }
    }

    Ok(out)
}

/// A link's JSON form from its key and attributes.
fn link_value(key: &LinkKey, attrs: Map<String, Value>) -> Value {
    let mut m = without_nulls(attrs);
    m.insert("to".into(), Value::String(key.to.clone()));
    m.insert("kind".into(), Value::String(key.kind.clone()));
    if let Some(s) = &key.store {
        m.insert("store".into(), Value::String(s.clone()));
    }
    Value::Object(m)
}

/// A link from its key and attributes, `None` when it does not parse as
/// this binary's [`Link`].
fn link_from(key: &LinkKey, attrs: Map<String, Value>) -> Option<Link> {
    serde_json::from_value(link_value(key, attrs)).ok()
}

/// The memory a folded state materializes to. `Err` when the state does
/// not hold a readable memory (no `create` yet, or a field that does not
/// parse as this binary's type).
pub fn memory_from_state(id: &str, st: &MemoryState) -> Result<Memory> {
    if !st.exists() {
        return Err(StorageError::Validation(format!(
            "memory {id} has ops but no create"
        )));
    }
    let mut obj = st.values();
    obj.retain(|_, v| !v.is_null());
    obj.insert("id".into(), Value::String(id.to_string()));
    let links: Vec<Value> = st
        .present_links()
        .into_iter()
        .map(|(key, attrs)| link_value(key, attrs))
        .collect();
    obj.insert("links".into(), Value::Array(links));
    for set in [
        SET_SUPERSEDES,
        SET_SOURCE_SESSIONS,
        SET_SUCCESSORS,
        SET_LOADED_BY_SESSIONS,
    ] {
        let elems = st
            .set_elems(set)
            .into_iter()
            .map(|e| Value::String(e.to_string()))
            .collect();
        obj.insert(set.into(), Value::Array(elems));
    }
    let mut challenges: Vec<Challenge> = Vec::new();
    for (_, v) in st.present_challenges() {
        match serde_json::from_value::<Challenge>(v.clone()) {
            Ok(c) => challenges.push(c),
            Err(e) => tracing::warn!("memory {id}: a challenge does not parse, left out: {e}"),
        }
    }
    challenges.sort_by(|a, b| {
        a.timestamp
            .cmp(&b.timestamp)
            .then_with(|| challenge_id(a).cmp(&challenge_id(b)))
    });
    obj.insert("challenges".into(), serde_json::to_value(challenges)?);
    serde_json::from_value(Value::Object(obj))
        .map_err(|e| StorageError::InvalidFormat(format!("memory {id} from the op log: {e}")))
}

/// Is `id` a personal memory in `state`? An id the state does not know is
/// not (its visibility is unknown, and a link to it was checked when it was
/// written).
/// A personal memory that is not deleted: the successor markers a shared
/// file leaves out (a deleted successor's marker goes by its own op).
fn is_live_personal(state: &super::StoreState, id: &str) -> bool {
    is_personal(state, id) && !state.deleted.contains_key(id)
}

fn is_personal(state: &super::StoreState, id: &str) -> bool {
    state
        .memories
        .get(id)
        .and_then(|m| m.fields.get("visibility"))
        .is_some_and(|v| visibility_is(&v.val, engram_types::Visibility::Personal))
}

/// Does a folded `visibility` value name `want`? Read through serde, so
/// every spelling the file format accepts counts.
fn visibility_is(v: &Value, want: engram_types::Visibility) -> bool {
    serde_json::from_value::<engram_types::Visibility>(v.clone()).is_ok_and(|v| v == want)
}

/// The memory a store's fold materializes to as a file, privacy applied:
/// a shared (committed) file never names a personal memory of the same
/// store (§6.8).
///
/// - In a shared memory, a same-store link to a personal memory, a
///   `supersedes` element naming one and a `superseded_by` naming one are
///   left out of the file and stay in the fold ("suppressed"), so they come
///   back if the target turns shared again.
/// - A suppressed **symmetric** link is written on the personal side
///   instead (a "mirror", today's placement rule): the personal memory's
///   file lists it pointing back at the shared memory.
///
/// The outcome depends only on the fold, so every replica writes the same
/// file. [`write_ops`] is the inverse for a local write.
pub fn materialize(state: &super::StoreState, id: &str) -> Result<Memory> {
    let st = state
        .memories
        .get(id)
        .ok_or_else(|| StorageError::NotFound(id.to_string()))?;
    let mut m = memory_from_state(id, st)?;
    match m.visibility {
        engram_types::Visibility::Shared => {
            m.links
                .retain(|l| l.store.is_some() || !is_hidden(state, &l.to));
            m.supersedes.retain(|s| !is_hidden(state, s));
            if m.superseded_by
                .as_deref()
                .is_some_and(|s| is_hidden(state, s))
            {
                m.superseded_by = None;
            }
            // A handoff's chain too: a shared file names no personal
            // handoff, nor a deleted predecessor (the fold keeps both
            // fields whole; a deleted successor's marker is removed by op).
            m.predecessors.retain(|p| !is_hidden(state, p));
            m.successors.retain(|s| !is_live_personal(state, s));
        }
        engram_types::Visibility::Personal => {
            let own: BTreeSet<LinkKey> = m.links.iter().map(link_key).collect();
            let mut added = false;
            for (back, attrs) in mirrors_of(state, id) {
                if own.contains(&back) {
                    continue;
                }
                if let Some(l) = link_from(&back, attrs) {
                    m.links.push(l);
                    added = true;
                }
            }
            if added {
                m.links.sort_by_key(link_key);
            }
        }
    }
    Ok(m)
}

/// Whether a shared file leaves out a same-store reference to `id`: a
/// personal memory, or a deleted one (its visibility is gone with it, so
/// it may have been personal; naming it would leak its id into a
/// committed file). The fold keeps the reference either way.
fn is_hidden(state: &super::StoreState, id: &str) -> bool {
    is_personal(state, id) || state.deleted.contains_key(id)
}

/// The mirrors [`materialize`] writes into personal memory `id`'s file:
/// for each live shared memory whose same-store symmetric link points at
/// `id`, the link back (keyed from `id`'s side) and the owner's attributes.
///
/// Cost: a scan of every link in the store, paid only for a memory the
/// fold holds as personal.
fn mirrors_of(state: &super::StoreState, id: &str) -> BTreeMap<LinkKey, Map<String, Value>> {
    let mut out = BTreeMap::new();
    for (oid, ost) in state.live() {
        if oid == id || !is_shared(ost) {
            continue;
        }
        for (key, attrs) in ost.present_links() {
            if key.store.is_some() || key.to != id || !is_symmetric(&key.kind) {
                continue;
            }
            let back = LinkKey {
                to: oid.clone(),
                kind: key.kind.clone(),
                store: None,
            };
            out.insert(back, without_nulls(attrs));
        }
    }
    out
}

pub(crate) fn is_shared(st: &MemoryState) -> bool {
    st.fields
        .get("visibility")
        .is_some_and(|v| visibility_is(&v.val, engram_types::Visibility::Shared))
}

fn is_symmetric(kind: &str) -> bool {
    engram_types::LinkKind::parse_lenient(kind).is_symmetric()
}

/// The ops for a local write of `post`, the inverse of [`materialize`]:
///
/// - In a shared memory, what the fold holds suppressed is not in the
///   file, so its absence is not a removal: it is added back before the
///   diff.
/// - In a personal memory, a mirror belongs to the shared memory that owns
///   the link: it is taken out before the diff, and a change to it (a
///   review on the personal side) becomes a `link_put` on the owner.
///
/// Then [`diff_ops`] against the fold.
pub fn write_ops(state: &super::StoreState, post: &Memory) -> Result<Vec<OpBody>> {
    let fold = state.memories.get(&post.id).filter(|s| s.exists());
    let Some(st) = fold else {
        return diff_ops(None, post);
    };
    let mut post = post.clone();
    let mut extra = Vec::new();
    // What the file was materialized as decides what it left out or added:
    // the fold's visibility, not the one this write sets (a write that
    // turns a personal memory shared still carries its mirrors).
    let was_shared = is_shared(st);
    if was_shared {
        let have: BTreeSet<LinkKey> = post.links.iter().map(link_key).collect();
        for (key, attrs) in st.present_links() {
            if key.store.is_none() && is_hidden(state, &key.to) && !have.contains(key) {
                if let Some(l) = link_from(key, attrs) {
                    post.links.push(l);
                }
            }
        }
        for s in st.set_elems(SET_SUPERSEDES) {
            if is_hidden(state, s) && !post.supersedes.iter().any(|p| p == s) {
                post.supersedes.push(s.to_string());
            }
        }
        // `predecessors` is write-once (never diffed once folded); the
        // personal successor markers the file left out are put back, as
        // above. A deleted successor is not left out (its marker is removed
        // by an op when it is deleted, `drop_successor_markers_locked`).
        for s in st.set_elems(SET_SUCCESSORS) {
            if is_live_personal(state, s) && !post.successors.iter().any(|p| p == s) {
                post.successors.push(s.to_string());
            }
        }
        if post.superseded_by.is_none() {
            if let Some(Value::String(s)) = st.fields.get("superseded_by").map(|l| &l.val) {
                if is_hidden(state, s) {
                    post.superseded_by = Some(s.clone());
                }
            }
        }
    } else if is_personal(state, &post.id) {
        let own: BTreeSet<&LinkKey> = st
            .links
            .iter()
            .filter(|(_, l)| l.present())
            .map(|(k, _)| k)
            .collect();
        let mirrors = mirrors_of(state, &post.id);
        let mut seen: BTreeSet<LinkKey> = BTreeSet::new();
        let mut kept = Vec::with_capacity(post.links.len());
        for l in std::mem::take(&mut post.links) {
            let key = link_key(&l);
            if own.contains(&key) {
                kept.push(l);
                continue;
            }
            if let Some(old) = mirrors.get(&key) {
                // A mirror: a change to it is a change to the owner's link.
                seen.insert(key.clone());
                let new = link_attrs(&l);
                if &new != old {
                    let mut attrs = new.clone();
                    for k in old.keys() {
                        if !new.contains_key(k) {
                            attrs.insert(k.clone(), Value::Null);
                        }
                    }
                    extra.push(OpBody::LinkPut {
                        mem: key.to.clone(),
                        key: back_key(&post.id, &key),
                        attrs,
                    });
                }
                continue;
            }
            if key.store.is_none() && is_symmetric(&key.kind) && state.deleted.contains_key(&key.to)
            {
                // A stale mirror of a deleted owner: not this memory's link.
                continue;
            }
            kept.push(l);
        }
        // A mirror the file no longer lists was unlinked from this side.
        for key in mirrors.keys().filter(|k| !seen.contains(*k)) {
            extra.push(OpBody::LinkDel {
                mem: key.to.clone(),
                key: back_key(&post.id, key),
            });
        }
        post.links = kept;
    }
    let mut out = diff_ops(Some(st), &post)?;
    out.extend(extra);
    Ok(out)
}

/// The owner's key for a mirror `key` listed in memory `id`'s file.
fn back_key(id: &str, key: &LinkKey) -> LinkKey {
    LinkKey {
        to: id.to_string(),
        kind: key.kind.clone(),
        store: None,
    }
}

/// Links, `supersedes` elements and `superseded_by` values the fold holds
/// for shared memories but [`materialize`] leaves out of their files, as
/// `(memory, target)` pairs. For `doctor`.
pub fn suppressed(state: &super::StoreState) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (id, st) in state.live() {
        let shared = st
            .fields
            .get("visibility")
            .is_some_and(|v| visibility_is(&v.val, engram_types::Visibility::Shared));
        if !shared {
            continue;
        }
        let mut targets: BTreeSet<String> = BTreeSet::new();
        for (key, _) in st.present_links() {
            if key.store.is_none() && is_hidden(state, &key.to) {
                targets.insert(key.to.clone());
            }
        }
        for s in st.set_elems(SET_SUPERSEDES) {
            if is_hidden(state, s) {
                targets.insert(s.to_string());
            }
        }
        if let Some(Value::String(s)) = st.fields.get("superseded_by").map(|l| &l.val) {
            if is_hidden(state, s) {
                targets.insert(s.clone());
            }
        }
        out.extend(targets.into_iter().map(|t| (id.clone(), t)));
    }
    out
}

/// Apply the edit `base → new` onto `onto`: every known field that differs
/// between `base` and `new` takes `new`'s value, and the element sets
/// (links by key, `supersedes`, `source_sessions`, `successors`,
/// `loaded_by_sessions`, challenges by id) gain
/// what `new` added and lose what it removed. Everything else stays as
/// `onto` has it. With no `base`, the whole of `new` is the edit.
///
/// This is how a git-baselined memory (server plan §6.7) is reconciled in
/// both directions: a local edit of the branch's file is rebased onto the
/// fold's view before it is diffed (so only what the user changed becomes
/// ops), and a remote change is rebased onto the branch's file (so only the
/// fields the ops won are patched in).
pub fn rebase_edit(base: Option<&Memory>, new: &Memory, onto: &Memory) -> Result<Memory> {
    let Some(base) = base else {
        let mut out = new.clone();
        out.id = onto.id.clone();
        return Ok(out);
    };
    let b = memory_fields(base)?;
    let n = memory_fields(new)?;
    let Value::Object(mut o) = serde_json::to_value(onto)? else {
        return Err(StorageError::Validation(
            "a memory did not serialize to an object".into(),
        ));
    };
    for f in KNOWN_FIELDS {
        if b.get(f) != n.get(f) {
            match n.get(f) {
                Some(v) => o.insert(f.to_string(), v.clone()),
                None => o.remove(f),
            };
        }
    }
    let mut out: Memory = serde_json::from_value(Value::Object(o))?;
    out.links = merge_elems(&base.links, &new.links, &onto.links, link_key);
    out.supersedes = merge_elems(&base.supersedes, &new.supersedes, &onto.supersedes, |s| {
        s.clone()
    });
    out.source_sessions = merge_elems(
        &base.source_sessions,
        &new.source_sessions,
        &onto.source_sessions,
        |s| s.clone(),
    );
    out.successors = merge_elems(&base.successors, &new.successors, &onto.successors, |s| {
        s.clone()
    });
    out.loaded_by_sessions = merge_elems(
        &base.loaded_by_sessions,
        &new.loaded_by_sessions,
        &onto.loaded_by_sessions,
        |s| s.clone(),
    );
    out.challenges = merge_elems(&base.challenges, &new.challenges, &onto.challenges, |c| {
        challenge_id(c)
    });
    Ok(out)
}

/// Three-way merge of a list keyed by `key`: start from `onto`, drop the
/// keys `new` removed from `base`, and put every element `new` added or
/// changed (in `new`'s order, after `onto`'s own).
fn merge_elems<T: Clone + serde::Serialize, K: Ord>(
    base: &[T],
    new: &[T],
    onto: &[T],
    key: impl Fn(&T) -> K,
) -> Vec<T> {
    let same = |a: &T, b: &T| serde_json::to_value(a).ok() == serde_json::to_value(b).ok();
    let base_by: BTreeMap<K, &T> = base.iter().map(|e| (key(e), e)).collect();
    let new_keys: BTreeSet<K> = new.iter().map(&key).collect();
    let mut out: Vec<T> = onto
        .iter()
        .filter(|e| {
            let k = key(e);
            !(base_by.contains_key(&k) && !new_keys.contains(&k))
        })
        .cloned()
        .collect();
    for e in new {
        let k = key(e);
        if base_by.get(&k).is_some_and(|b| same(b, e)) {
            continue;
        }
        match out.iter().position(|o| key(o) == k) {
            Some(i) => out[i] = e.clone(),
            None => out.push(e.clone()),
        }
    }
    out
}

/// Remove from a shared memory every same-store reference to a memory the
/// fold holds as personal or deleted: what [`materialize`] leaves out of a
/// shared file, applied to a file that is not written from the fold (a
/// git-baselined memory, §6.7). A personal memory is returned unchanged.
pub fn strip_hidden(state: &super::StoreState, mut m: Memory) -> Memory {
    if m.visibility != engram_types::Visibility::Shared {
        return m;
    }
    m.links
        .retain(|l| l.store.is_some() || !is_hidden(state, &l.to));
    m.supersedes.retain(|s| !is_hidden(state, s));
    if m.superseded_by
        .as_deref()
        .is_some_and(|s| is_hidden(state, s))
    {
        m.superseded_by = None;
    }
    m.predecessors.retain(|p| !is_hidden(state, p));
    m.successors.retain(|s| !is_live_personal(state, s));
    m
}
