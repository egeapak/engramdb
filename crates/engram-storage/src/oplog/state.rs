//! The fold of a store's memory ops: a pure, order-free merge (§6.8).
//!
//! [`StoreState::apply`] is commutative, associative and idempotent over
//! ops, so the state is a function of the *set* of ops: delivery order and
//! duplicates do not matter, and a snapshot of the state can stand in for
//! the ops it folded. That last property is what makes compaction safe; the
//! property tests in `oplog::tests` check all three.
//!
//! | Data | Rule |
//! |---|---|
//! | Fields (scalars and whole lists) | last writer wins by HLC; an equal HLC breaks the tie by [`cmp_values`] |
//! | Existence | `create` makes a memory exist (earliest create kept) |
//! | `delete` | permanent: the memory folds to a marker (id + earliest delete HLC) and every other op for it is ignored, before or after |
//! | Links | presence: latest of put / delete; attributes: last writer wins per attribute, only those after the latest delete count |
//! | `link_propose` | counts only while the key has no put and no delete at all; the latest proposal wins |
//! | `supersedes`, `source_sessions`, `successors`, `loaded_by_sessions` | observed-remove sets: an element is present while one of its add tags is not removed |
//! | Challenges | observed-remove by content id: a cleared id stays cleared |
//! | Unknown kinds, and ops with unknown keys | carried verbatim by op id (a known op is folded as well) |
//! | Lines that are JSON but not ops | carried verbatim in `raw` |

use engram_types::sync::{cmp_values, Hlc, LinkKey, Op, OpBody, OpId};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

/// A value with the HLC that wrote it.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct Lww {
    pub hlc: Hlc,
    pub val: Value,
}

impl Lww {
    /// Does `(hlc, val)` beat `self`?
    fn loses_to(&self, hlc: &Hlc, val: &Value) -> bool {
        match hlc.cmp(&self.hlc) {
            Ordering::Greater => true,
            Ordering::Less => false,
            Ordering::Equal => cmp_values(val, &self.val) == Ordering::Greater,
        }
    }
}

fn lww_put(map: &mut BTreeMap<String, Lww>, key: &str, hlc: Hlc, val: &Value) {
    match map.get_mut(key) {
        Some(cur) => {
            if cur.loses_to(&hlc, val) {
                cur.hlc = hlc;
                cur.val = val.clone();
            }
        }
        None => {
            map.insert(
                key.to_string(),
                Lww {
                    hlc,
                    val: val.clone(),
                },
            );
        }
    }
}

fn max_opt(cur: &mut Option<Hlc>, hlc: Hlc) {
    if cur.is_none_or(|c| hlc > c) {
        *cur = Some(hlc);
    }
}

/// One link key's state.
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct LinkState {
    /// Latest `link_put`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub put: Option<Hlc>,
    /// Latest `link_del`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub del: Option<Hlc>,
    /// Attributes from puts, each newer than `del`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub attrs: BTreeMap<String, Lww>,
    /// The latest proposal, kept only while there is no put and no delete.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proposal: Option<Proposal>,
}

#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct Proposal {
    pub hlc: Hlc,
    pub attrs: Map<String, Value>,
}

impl LinkState {
    fn decided(&self) -> bool {
        self.put.is_some() || self.del.is_some()
    }

    /// Is the link there?
    pub fn present(&self) -> bool {
        if self.decided() {
            self.put > self.del
        } else {
            self.proposal.is_some()
        }
    }

    /// The link's attributes when present.
    pub fn visible_attrs(&self) -> Option<Map<String, Value>> {
        if !self.present() {
            return None;
        }
        if self.decided() {
            Some(
                self.attrs
                    .iter()
                    .map(|(k, v)| (k.clone(), v.val.clone()))
                    .collect(),
            )
        } else {
            self.proposal.as_ref().map(|p| p.attrs.clone())
        }
    }

    fn put(&mut self, hlc: Hlc, attrs: &Map<String, Value>) {
        max_opt(&mut self.put, hlc);
        self.proposal = None;
        if self.del.is_some_and(|d| hlc <= d) {
            return;
        }
        for (k, v) in attrs {
            lww_put(&mut self.attrs, k, hlc, v);
        }
    }

    fn del(&mut self, hlc: Hlc) {
        max_opt(&mut self.del, hlc);
        self.proposal = None;
        let del = self.del;
        self.attrs.retain(|_, v| Some(v.hlc) > del);
    }

    fn propose(&mut self, hlc: Hlc, attrs: &Map<String, Value>) {
        if self.decided() {
            return;
        }
        let wins = match &self.proposal {
            None => true,
            Some(p) => match hlc.cmp(&p.hlc) {
                Ordering::Greater => true,
                Ordering::Less => false,
                Ordering::Equal => {
                    cmp_values(
                        &Value::Object(attrs.clone()),
                        &Value::Object(p.attrs.clone()),
                    ) == Ordering::Greater
                }
            },
        };
        if wins {
            self.proposal = Some(Proposal {
                hlc,
                attrs: attrs.clone(),
            });
        }
    }

    fn merge(&mut self, other: &LinkState) {
        if let Some(d) = other.del {
            self.del(d);
        }
        if let Some(p) = other.put {
            max_opt(&mut self.put, p);
            self.proposal = None;
        }
        let del = self.del;
        for (k, v) in &other.attrs {
            if Some(v.hlc) > del {
                lww_put(&mut self.attrs, k, v.hlc, &v.val);
            }
        }
        if let Some(p) = &other.proposal {
            self.propose(p.hlc, &p.attrs);
        }
    }
}

/// One element of an observed-remove set.
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct OrElem {
    /// Add tags not removed.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub adds: BTreeSet<OpId>,
    /// Every removed tag. Kept, so an add that arrives after its removal
    /// (out of order, or re-sent by a device that was offline) stays removed.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub removed: BTreeSet<OpId>,
}

impl OrElem {
    pub fn present(&self) -> bool {
        !self.adds.is_empty()
    }

    fn add(&mut self, tag: OpId) {
        if !self.removed.contains(&tag) {
            self.adds.insert(tag);
        }
    }

    fn remove(&mut self, tag: OpId) {
        self.adds.remove(&tag);
        self.removed.insert(tag);
    }
}

/// One challenge.
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct ChallengeState {
    /// The challenge, until it is cleared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub val: Option<Lww>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cleared: bool,
}

impl ChallengeState {
    pub fn present(&self) -> bool {
        self.val.is_some() && !self.cleared
    }

    fn add(&mut self, hlc: Hlc, challenge: &Value) {
        if self.cleared {
            return;
        }
        match &mut self.val {
            Some(cur) => {
                if cur.loses_to(&hlc, challenge) {
                    cur.hlc = hlc;
                    cur.val = challenge.clone();
                }
            }
            None => {
                self.val = Some(Lww {
                    hlc,
                    val: challenge.clone(),
                })
            }
        }
    }

    fn clear(&mut self) {
        self.cleared = true;
        self.val = None;
    }
}

/// The folded state of one memory that is not deleted.
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct MemoryState {
    /// The earliest `create`. `None`: only later ops arrived so far, and the
    /// memory does not exist yet.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created: Option<Hlc>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub fields: BTreeMap<String, Lww>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty", with = "link_map")]
    pub links: BTreeMap<LinkKey, LinkState>,
    /// Set name → element → state.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sets: BTreeMap<String, BTreeMap<String, OrElem>>,
    /// Challenge id → state.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub challenges: BTreeMap<String, ChallengeState>,
}

impl MemoryState {
    pub fn exists(&self) -> bool {
        self.created.is_some()
    }

    /// The field values, without their HLCs.
    pub fn values(&self) -> Map<String, Value> {
        self.fields
            .iter()
            .map(|(k, v)| (k.clone(), v.val.clone()))
            .collect()
    }

    /// Present elements of one set.
    pub fn set_elems(&self, set: &str) -> Vec<&str> {
        self.sets
            .get(set)
            .map(|m| {
                m.iter()
                    .filter(|(_, e)| e.present())
                    .map(|(k, _)| k.as_str())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Present links with their attributes.
    pub fn present_links(&self) -> Vec<(&LinkKey, Map<String, Value>)> {
        self.links
            .iter()
            .filter_map(|(k, s)| s.visible_attrs().map(|a| (k, a)))
            .collect()
    }

    /// Present challenges.
    pub fn present_challenges(&self) -> Vec<(&str, &Value)> {
        self.challenges
            .iter()
            .filter(|(_, c)| c.present())
            .filter_map(|(k, c)| c.val.as_ref().map(|v| (k.as_str(), &v.val)))
            .collect()
    }

    fn apply(&mut self, op: &Op) {
        let hlc = op.hlc;
        match &op.body {
            OpBody::Create { fields, .. } => {
                if self.created.is_none_or(|c| hlc < c) {
                    self.created = Some(hlc);
                }
                for (k, v) in fields {
                    lww_put(&mut self.fields, k, hlc, v);
                }
            }
            OpBody::Set { field, val, .. } => lww_put(&mut self.fields, field, hlc, val),
            OpBody::LinkPut { key, attrs, .. } => {
                self.links.entry(key.clone()).or_default().put(hlc, attrs)
            }
            OpBody::LinkDel { key, .. } => self.links.entry(key.clone()).or_default().del(hlc),
            OpBody::LinkPropose { key, attrs, .. } => self
                .links
                .entry(key.clone())
                .or_default()
                .propose(hlc, attrs),
            OpBody::ElemAdd { set, elem, .. } => self
                .sets
                .entry(set.clone())
                .or_default()
                .entry(elem.clone())
                .or_default()
                .add(op.id),
            OpBody::ElemDel {
                set, elem, tags, ..
            } => {
                let e = self
                    .sets
                    .entry(set.clone())
                    .or_default()
                    .entry(elem.clone())
                    .or_default();
                for t in tags {
                    e.remove(*t);
                }
            }
            OpBody::ChallengeAdd { cid, challenge, .. } => self
                .challenges
                .entry(cid.clone())
                .or_default()
                .add(hlc, challenge),
            OpBody::ChallengeClear { cids, .. } => {
                for c in cids {
                    self.challenges.entry(c.clone()).or_default().clear();
                }
            }
            OpBody::Delete { .. }
            | OpBody::Record { .. }
            | OpBody::Events { .. }
            | OpBody::Unknown { .. } => {}
        }
    }

    fn merge(&mut self, other: &MemoryState) {
        if let Some(c) = other.created {
            if self.created.is_none_or(|s| c < s) {
                self.created = Some(c);
            }
        }
        for (k, v) in &other.fields {
            lww_put(&mut self.fields, k, v.hlc, &v.val);
        }
        for (k, l) in &other.links {
            self.links.entry(k.clone()).or_default().merge(l);
        }
        for (set, elems) in &other.sets {
            let mine = self.sets.entry(set.clone()).or_default();
            for (elem, e) in elems {
                let m = mine.entry(elem.clone()).or_default();
                for t in &e.removed {
                    m.remove(*t);
                }
                for t in &e.adds {
                    m.add(*t);
                }
            }
        }
        for (cid, c) in &other.challenges {
            let m = self.challenges.entry(cid.clone()).or_default();
            if c.cleared {
                m.clear();
            }
            if let Some(v) = &c.val {
                m.add(v.hlc, &v.val);
            }
        }
    }
}

/// The folded state of one store. Equal states mean equal stores: this is
/// the value the convergence tests compare.
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
#[serde(from = "StoreStateWire")]
pub struct StoreState {
    /// Memories that are not deleted (including ones with no `create` yet).
    #[serde(default)]
    pub memories: BTreeMap<String, MemoryState>,
    /// Deleted-memory markers: id → earliest delete HLC.
    #[serde(default)]
    pub deleted: BTreeMap<String, Hlc>,
    /// Ops of kinds this binary does not know, by id, verbatim.
    #[serde(default, with = "carried_ops")]
    pub carried: BTreeMap<OpId, Op>,
    /// Lines found in segments that are JSON objects but not ops this
    /// binary can parse (a newer header format), kept verbatim so a
    /// compaction does not delete them.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub raw: BTreeSet<String>,
    /// Non-memory records (§7: harvest ledger, summaries, transcripts,
    /// registry facts), by record kind, then key. Declared: an older binary
    /// that compacts a log drops this key from its snapshot.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub records: BTreeMap<String, BTreeMap<String, RecordState>>,
}

/// [`StoreState`] as read from a snapshot, before
/// [`StoreState::absorb_carried_records`].
#[derive(Deserialize)]
struct StoreStateWire {
    #[serde(default)]
    memories: BTreeMap<String, MemoryState>,
    #[serde(default)]
    deleted: BTreeMap<String, Hlc>,
    #[serde(default, with = "carried_ops")]
    carried: BTreeMap<OpId, Op>,
    #[serde(default)]
    raw: BTreeSet<String>,
    #[serde(default)]
    records: BTreeMap<String, BTreeMap<String, RecordState>>,
}

impl From<StoreStateWire> for StoreState {
    fn from(w: StoreStateWire) -> Self {
        let mut s = StoreState {
            memories: w.memories,
            deleted: w.deleted,
            carried: w.carried,
            raw: w.raw,
            records: w.records,
        };
        s.absorb_carried_records();
        s
    }
}

/// One value of a record field and the clock reading that wrote it.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct RecordField {
    pub at: Hlc,
    pub val: Value,
}

/// The folded state of one record: each field last writer wins by `at`,
/// and a removal clears every field written at or before it. Order-free:
/// the removal mark only grows, and a field at or below it can never win
/// again, so dropping it at once or later gives the same state.
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct RecordState {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub removed: Option<Hlc>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub fields: BTreeMap<String, RecordField>,
}

impl RecordState {
    /// Fold one patch in.
    pub fn apply(&mut self, at: Hlc, fields: &Map<String, Value>, remove: bool) {
        if remove && self.removed.is_none_or(|r| at > r) {
            self.removed = Some(at);
        }
        for (name, val) in fields {
            self.put(
                name,
                &RecordField {
                    at,
                    val: val.clone(),
                },
            );
        }
        self.prune();
    }

    fn put(&mut self, name: &str, f: &RecordField) {
        if self.removed.is_some_and(|r| f.at <= r) {
            return;
        }
        match self.fields.get_mut(name) {
            None => {
                self.fields.insert(name.to_string(), f.clone());
            }
            Some(cur) => {
                let wins = match f.at.cmp(&cur.at) {
                    Ordering::Greater => true,
                    Ordering::Less => false,
                    Ordering::Equal => cmp_values(&f.val, &cur.val) == Ordering::Greater,
                };
                if wins {
                    *cur = f.clone();
                }
            }
        }
    }

    fn prune(&mut self) {
        if let Some(r) = self.removed {
            self.fields.retain(|_, f| f.at > r);
        }
    }

    /// Join another record's state into this one.
    pub fn merge(&mut self, other: &RecordState) {
        if let Some(r) = other.removed {
            if self.removed.is_none_or(|cur| r > cur) {
                self.removed = Some(r);
            }
        }
        for (name, f) in &other.fields {
            self.put(name, f);
        }
        self.prune();
    }
}

impl StoreState {
    /// Fold the carried ops this binary now knows as records (a snapshot
    /// an older binary wrote carries them as unknown kinds), so a state
    /// read from such a snapshot equals one that saw the ops. An op with
    /// keys this binary does not know stays carried as well.
    pub fn absorb_carried_records(&mut self) {
        let known: Vec<OpId> = self
            .carried
            .iter()
            .filter(|(_, op)| matches!(op.body, OpBody::Record { .. }))
            .map(|(id, _)| *id)
            .collect();
        for id in known {
            let op = self.carried[&id].clone();
            if op.extra.is_empty() {
                self.carried.remove(&id);
            }
            if let OpBody::Record {
                ns,
                key,
                at,
                fields,
                remove,
            } = &op.body
            {
                self.records
                    .entry(ns.clone())
                    .or_default()
                    .entry(key.clone())
                    .or_default()
                    .apply(*at, fields, *remove);
            }
        }
    }

    /// Fold one op in. Telemetry-family ops do not belong here and are
    /// ignored (they are routed to their own segments before this).
    pub fn apply(&mut self, op: &Op) {
        if op.family() != engram_types::sync::Family::Memory {
            return;
        }
        if let OpBody::Record {
            ns,
            key,
            at,
            fields,
            remove,
        } = &op.body
        {
            if !op.extra.is_empty() {
                self.carry(op);
            }
            self.records
                .entry(ns.clone())
                .or_default()
                .entry(key.clone())
                .or_default()
                .apply(*at, fields, *remove);
            return;
        }
        // An op with keys this binary does not know is also kept whole, so
        // the keys survive a snapshot; its known part still folds below.
        if !op.extra.is_empty() {
            self.carry(op);
        }
        let Some(mem) = op.body.mem() else {
            self.carry(op);
            return;
        };
        if let Some(at) = self.deleted.get_mut(mem) {
            if matches!(op.body, OpBody::Delete { .. }) && op.hlc < *at {
                *at = op.hlc;
            }
            return;
        }
        if matches!(op.body, OpBody::Delete { .. }) {
            self.memories.remove(mem);
            self.deleted.insert(mem.to_string(), op.hlc);
            return;
        }
        match self.memories.get_mut(mem) {
            Some(m) => m.apply(op),
            None => {
                let mut m = MemoryState::default();
                m.apply(op);
                self.memories.insert(mem.to_string(), m);
            }
        }
    }

    /// Keep an op of an unknown kind. Ids are UUIDv7 and never collide in
    /// practice; if two different ops do share one (a hand-made line), the
    /// larger by [`cmp_values`] is kept, so the outcome still does not
    /// depend on order.
    fn carry(&mut self, op: &Op) {
        match self.carried.get_mut(&op.id) {
            None => {
                self.carried.insert(op.id, op.clone());
            }
            Some(cur) if cur != op => {
                let as_value = |o: &Op| serde_json::to_value(o).unwrap_or(Value::Null);
                if cmp_values(&as_value(op), &as_value(cur)) == Ordering::Greater {
                    *cur = op.clone();
                }
            }
            Some(_) => {}
        }
    }

    pub fn apply_all<'a>(&mut self, ops: impl IntoIterator<Item = &'a Op>) {
        for op in ops {
            self.apply(op);
        }
    }

    /// Join another state into this one (as if every op behind `other` were
    /// applied here).
    pub fn merge(&mut self, other: &StoreState) {
        for (id, at) in &other.deleted {
            self.memories.remove(id);
            match self.deleted.get_mut(id) {
                Some(cur) if *at < *cur => *cur = *at,
                Some(_) => {}
                None => {
                    self.deleted.insert(id.clone(), *at);
                }
            }
        }
        for (id, m) in &other.memories {
            if self.deleted.contains_key(id) {
                continue;
            }
            self.memories.entry(id.clone()).or_default().merge(m);
        }
        for (id, op) in &other.carried {
            debug_assert_eq!(*id, op.id);
            self.carry(op);
        }
        self.absorb_carried_records();
        self.raw.extend(other.raw.iter().cloned());
        for (ns, recs) in &other.records {
            let mine = self.records.entry(ns.clone()).or_default();
            for (key, r) in recs {
                mine.entry(key.clone()).or_default().merge(r);
            }
        }
    }

    /// Memories that exist (have a `create`) and are not deleted.
    pub fn live(&self) -> impl Iterator<Item = (&String, &MemoryState)> {
        self.memories.iter().filter(|(_, m)| m.exists())
    }

    /// The largest HLC anywhere in the state, for resuming a clock.
    pub fn max_hlc(&self) -> Option<Hlc> {
        let mut max: Option<Hlc> = None;
        let mut see = |h: Hlc| max_opt(&mut max, h);
        for h in self.deleted.values() {
            see(*h);
        }
        for op in self.carried.values() {
            see(op.hlc);
        }
        for m in self.memories.values() {
            if let Some(c) = m.created {
                see(c);
            }
            for f in m.fields.values() {
                see(f.hlc);
            }
            for l in m.links.values() {
                for h in [l.put, l.del, l.proposal.as_ref().map(|p| p.hlc)]
                    .into_iter()
                    .flatten()
                {
                    see(h);
                }
            }
            for c in m.challenges.values() {
                if let Some(v) = &c.val {
                    see(v.hlc);
                }
            }
        }
        max
    }

    /// Ops that recreate one memory's present state from scratch: a `create`
    /// with its fields, a `link_put` per present link (a proposal stays a
    /// proposal), an `elem_add` per present element and a `challenge_add`
    /// per present challenge. `stamp` issues the HLC and builds each op.
    ///
    /// Used when a re-bootstrap finds a memory that the snapshot does not
    /// know: it is pushed again as new, never deleted (§6.11).
    pub fn recreate_ops(
        m: &MemoryState,
        mem: &str,
        mut stamp: impl FnMut(OpBody) -> Op,
    ) -> Vec<Op> {
        let mut out = Vec::new();
        out.push(stamp(OpBody::Create {
            mem: mem.to_string(),
            fields: m.values(),
        }));
        for (key, l) in &m.links {
            if !l.present() {
                continue;
            }
            let attrs = l.visible_attrs().unwrap_or_default();
            out.push(stamp(if l.decided() {
                OpBody::LinkPut {
                    mem: mem.to_string(),
                    key: key.clone(),
                    attrs,
                }
            } else {
                OpBody::LinkPropose {
                    mem: mem.to_string(),
                    key: key.clone(),
                    attrs,
                }
            }));
        }
        for (set, elems) in &m.sets {
            for (elem, e) in elems {
                if e.present() {
                    out.push(stamp(OpBody::ElemAdd {
                        mem: mem.to_string(),
                        set: set.clone(),
                        elem: elem.clone(),
                    }));
                }
            }
        }
        for (cid, c) in &m.challenges {
            if let (true, Some(v)) = (c.present(), &c.val) {
                out.push(stamp(OpBody::ChallengeAdd {
                    mem: mem.to_string(),
                    cid: cid.clone(),
                    challenge: v.val.clone(),
                }));
            }
        }
        out
    }
}

impl StoreState {
    /// [`Self::recreate_ops`], each op at the HLC its part of the state
    /// carries: the `create` at the memory's `created` with the fields
    /// written at that instant, a `set` per other field at its own HLC, a
    /// `link_put` per distinct HLC among a link's attributes (the newest at
    /// the put itself) or its proposal, a challenge at its own HLC, and an
    /// `elem_add` per add tag with that tag as its op id (so the element is
    /// the same element, and a removal of that tag still removes it).
    /// Replayed into a store that has a newer write of any part, the newer
    /// write wins. The server's alias merge (§5.3) uses it. `make` builds
    /// the op from an HLC and a body; the `elem_add` ids are set here.
    pub fn recreate_ops_at(
        m: &MemoryState,
        mem: &str,
        mut make: impl FnMut(Hlc, OpBody) -> Op,
    ) -> Vec<Op> {
        let Some(created) = m.created else {
            return Vec::new();
        };
        let mut out = Vec::new();
        let (at_create, other): (Vec<_>, Vec<_>) =
            m.fields.iter().partition(|(_, f)| f.hlc == created);
        out.push(make(
            created,
            OpBody::Create {
                mem: mem.to_string(),
                fields: at_create
                    .into_iter()
                    .map(|(k, f)| (k.clone(), f.val.clone()))
                    .collect(),
            },
        ));
        for (k, f) in other {
            out.push(make(
                f.hlc,
                OpBody::Set {
                    mem: mem.to_string(),
                    field: k.clone(),
                    val: f.val.clone(),
                },
            ));
        }
        for (key, l) in &m.links {
            if !l.present() {
                continue;
            }
            match (l.put, &l.proposal) {
                (Some(put), _) => {
                    let mut by_hlc: BTreeMap<Hlc, Map<String, Value>> = BTreeMap::new();
                    by_hlc.entry(put).or_default();
                    for (k, a) in &l.attrs {
                        by_hlc
                            .entry(a.hlc)
                            .or_default()
                            .insert(k.clone(), a.val.clone());
                    }
                    for (hlc, attrs) in by_hlc {
                        out.push(make(
                            hlc,
                            OpBody::LinkPut {
                                mem: mem.to_string(),
                                key: key.clone(),
                                attrs,
                            },
                        ));
                    }
                }
                (None, Some(p)) => out.push(make(
                    p.hlc,
                    OpBody::LinkPropose {
                        mem: mem.to_string(),
                        key: key.clone(),
                        attrs: p.attrs.clone(),
                    },
                )),
                (None, None) => {}
            }
        }
        for (set, elems) in &m.sets {
            for (elem, e) in elems {
                for tag in &e.adds {
                    let mut op = make(
                        created,
                        OpBody::ElemAdd {
                            mem: mem.to_string(),
                            set: set.clone(),
                            elem: elem.clone(),
                        },
                    );
                    op.id = *tag;
                    out.push(op);
                }
            }
        }
        for (cid, c) in &m.challenges {
            if let (true, Some(v)) = (c.present(), &c.val) {
                out.push(make(
                    v.hlc,
                    OpBody::ChallengeAdd {
                        mem: mem.to_string(),
                        cid: cid.clone(),
                        challenge: v.val.clone(),
                    },
                ));
            }
        }
        out
    }
}

impl StoreState {
    /// Every op that states `m`'s state at the HLCs it carries: the ops of
    /// [`Self::recreate_ops_at`], plus its removals: a `link_del` at each
    /// link's delete HLC, an `elem_del` per removed tag and a
    /// `challenge_clear` per cleared challenge (both at `created`: an
    /// observed-remove set and a clear do not order by HLC).
    pub fn state_ops_at(
        m: &MemoryState,
        mem: &str,
        mut make: impl FnMut(Hlc, OpBody) -> Op,
    ) -> Vec<Op> {
        let Some(created) = m.created else {
            return Vec::new();
        };
        let mut out = Self::recreate_ops_at(m, mem, &mut make);
        for (key, l) in &m.links {
            if let Some(del) = l.del {
                out.push(make(
                    del,
                    OpBody::LinkDel {
                        mem: mem.to_string(),
                        key: key.clone(),
                    },
                ));
            }
        }
        for (set, elems) in &m.sets {
            for (elem, e) in elems {
                if !e.removed.is_empty() {
                    out.push(make(
                        created,
                        OpBody::ElemDel {
                            mem: mem.to_string(),
                            set: set.clone(),
                            elem: elem.clone(),
                            tags: e.removed.iter().copied().collect(),
                        },
                    ));
                }
            }
        }
        let cleared: Vec<String> = m
            .challenges
            .iter()
            .filter(|(_, c)| c.cleared)
            .map(|(cid, _)| cid.clone())
            .collect();
        if !cleared.is_empty() {
            out.push(make(
                created,
                OpBody::ChallengeClear {
                    mem: mem.to_string(),
                    cids: cleared,
                },
            ));
        }
        out
    }

    /// The ops that bring `self` up to `self ⊔ previous`, each at the HLC
    /// `previous` holds it at, so a newer write `self` has of any part still
    /// wins. Only ops that change `self` are returned: a part `self`
    /// already holds, or holds newer, gives none.
    ///
    /// A device that re-bootstraps from a server restored from an older
    /// backup uses it to push back what the server lost: changes it had
    /// pushed and the server had acknowledged before the backup's cut was
    /// taken back. Memory deletes, memory state (fields, links, sets,
    /// challenges, removals included) and records are covered; ops kept
    /// whole in `carried` are not.
    pub fn merge_back_ops(
        &self,
        previous: &StoreState,
        mut make: impl FnMut(Hlc, OpBody) -> Op,
    ) -> Vec<Op> {
        let mut out = Vec::new();
        // One memory or record at a time, on a copy that holds only it.
        let keep_changing = |mut mini: StoreState, ops: Vec<Op>, out: &mut Vec<Op>| {
            for op in ops {
                let before = mini.clone();
                mini.apply(&op);
                if mini != before {
                    out.push(op);
                }
            }
        };
        let mini_of = |id: &str| {
            let mut mini = StoreState::default();
            if let Some(m) = self.memories.get(id) {
                mini.memories.insert(id.to_string(), m.clone());
            }
            if let Some(at) = self.deleted.get(id) {
                mini.deleted.insert(id.to_string(), *at);
            }
            mini
        };
        for (id, at) in &previous.deleted {
            let op = make(*at, OpBody::Delete { mem: id.clone() });
            keep_changing(mini_of(id), vec![op], &mut out);
        }
        for (id, m) in previous.live() {
            if self.deleted.contains_key(id) {
                continue;
            }
            let ops = Self::state_ops_at(m, id, &mut make);
            keep_changing(mini_of(id), ops, &mut out);
        }
        for (ns, recs) in &previous.records {
            for (key, r) in recs {
                let mut ops = Vec::new();
                if let Some(at) = r.removed {
                    ops.push(make(
                        at,
                        OpBody::Record {
                            ns: ns.clone(),
                            key: key.clone(),
                            at,
                            fields: Map::new(),
                            remove: true,
                        },
                    ));
                }
                let mut by_at: BTreeMap<Hlc, Map<String, Value>> = BTreeMap::new();
                for (name, f) in &r.fields {
                    by_at
                        .entry(f.at)
                        .or_default()
                        .insert(name.clone(), f.val.clone());
                }
                for (at, fields) in by_at {
                    ops.push(make(
                        at,
                        OpBody::Record {
                            ns: ns.clone(),
                            key: key.clone(),
                            at,
                            fields,
                            remove: false,
                        },
                    ));
                }
                let mut mini = StoreState::default();
                if let Some(cur) = self.records.get(ns).and_then(|m| m.get(key)) {
                    mini.records
                        .entry(ns.clone())
                        .or_default()
                        .insert(key.clone(), cur.clone());
                }
                keep_changing(mini, ops, &mut out);
            }
        }
        out
    }
}

/// `BTreeMap<LinkKey, LinkState>` as a list: JSON object keys must be
/// strings.
mod link_map {
    use super::{LinkKey, LinkState};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::collections::BTreeMap;

    #[derive(Serialize)]
    struct EntryRef<'a> {
        key: &'a LinkKey,
        #[serde(flatten)]
        state: &'a LinkState,
    }

    #[derive(Deserialize)]
    struct Entry {
        key: LinkKey,
        #[serde(flatten)]
        state: LinkState,
    }

    pub fn serialize<S: Serializer>(
        map: &BTreeMap<LinkKey, LinkState>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        s.collect_seq(map.iter().map(|(key, state)| EntryRef { key, state }))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<BTreeMap<LinkKey, LinkState>, D::Error> {
        let list = Vec::<Entry>::deserialize(d)?;
        Ok(list.into_iter().map(|e| (e.key, e.state)).collect())
    }
}

/// `BTreeMap<OpId, Op>` as a list of ops.
mod carried_ops {
    use super::{Op, OpId};
    use serde::{Deserialize, Deserializer, Serializer};
    use std::collections::BTreeMap;

    pub fn serialize<S: Serializer>(map: &BTreeMap<OpId, Op>, s: S) -> Result<S::Ok, S::Error> {
        s.collect_seq(map.values())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<BTreeMap<OpId, Op>, D::Error> {
        let list = Vec::<Op>::deserialize(d)?;
        Ok(list.into_iter().map(|op| (op.id, op)).collect())
    }
}
