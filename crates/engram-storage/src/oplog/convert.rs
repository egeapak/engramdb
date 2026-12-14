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
pub const KNOWN_FIELDS: [&str; 25] = [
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
];

const SET_SUPERSEDES: &str = "supersedes";
const SET_SOURCE_SESSIONS: &str = "source_sessions";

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
        .map(|(key, attrs)| {
            let mut m = without_nulls(attrs);
            m.insert("to".into(), Value::String(key.to.clone()));
            m.insert("kind".into(), Value::String(key.kind.clone()));
            if let Some(s) = &key.store {
                m.insert("store".into(), Value::String(s.clone()));
            }
            Value::Object(m)
        })
        .collect();
    obj.insert("links".into(), Value::Array(links));
    for set in [SET_SUPERSEDES, SET_SOURCE_SESSIONS] {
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
