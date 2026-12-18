//! Op production at the store's write chokepoints (server plan §6.5, Phase 1.1).

use super::sync::StoreSync;
use super::*;
use crate::oplog::convert::{
    challenge_id, diff_ops, memory_fields, memory_from_state, KNOWN_FIELDS,
};
use crate::oplog::{OpLog, OplogOptions, StoreState};
use crate::registry::InMemoryRegistry;
use engram_types::sync::{DeviceId, Op, OpBody, StoreKey, STRUCTURED_FIELDS};
use engram_types::{
    Challenge, Link, LinkKind, LinkOrigin, LinkStatus, Memory, MemoryType, Provenance,
};
use std::sync::Arc;
use tempfile::TempDir;

fn memory(id: &str) -> Memory {
    let mut m = Memory::new(
        MemoryType::Decision,
        "A summary",
        "Some content",
        Provenance::human(),
    );
    m.id = id.to_string();
    m
}

/// A memory with every optional field and structure set.
fn full_memory(id: &str) -> Memory {
    let mut m = memory(id);
    let now = Utc::now();
    m.valid_while = Some(engram_types::Validity {
        invalidated_by: vec!["src/lib.rs".into()],
        ..Default::default()
    });
    m.valid_from = Some(now);
    m.invalidated_at = Some(now);
    m.superseded_by = Some("other".into());
    m.title = Some("A title".into());
    m.details = Some("Details".into());
    m.physical = vec!["src/".into()];
    m.logical = vec!["a.b".into()];
    m.tags = vec!["t1".into(), "t2".into()];
    m.audience = Some(vec!["p1".into()]);
    m.supersedes = vec!["old-1".into(), "old-2".into()];
    m.source_sessions = vec!["s-1".into()];
    m.challenges = vec![Challenge::new("evidence").with_agent("agent")];
    let mut confirmed = Link::new("target-1", LinkKind::Supports, LinkOrigin::Human);
    confirmed.note = Some("why".into());
    let mut proposed = Link::new("target-2", LinkKind::RelatedTo, LinkOrigin::Similarity);
    proposed.status = LinkStatus::Proposed;
    proposed.confidence = 0.7;
    let mut far = Link::new("target-3", LinkKind::DerivedFrom, LinkOrigin::Human);
    far.store = Some("__global_store__".into());
    m.links = vec![confirmed, proposed, far];
    m.verified_at = Some(now);
    m.expires_at = Some(now + chrono::Duration::days(3));
    let mut meta = engram_types::HandoffMeta::new("fuzzy-sleeping-peach", "agent");
    meta.branch = Some("main".into());
    m.handoff = Some(meta);
    m.predecessors = vec!["pred-1".into()];
    m.successors = vec!["succ-1".into(), "succ-2".into()];
    m.loaded_by_sessions = vec!["s-2".into()];
    m.closed_at = Some(now);
    m.closed_reason = Some("finished".into());
    m
}

/// Order-free form: the fold keeps links by key, set elements sorted and
/// challenges by time.
fn normalized(mut m: Memory) -> Value {
    m.links.sort_by_key(crate::oplog::convert::link_key);
    m.supersedes.sort();
    m.source_sessions.sort();
    m.successors.sort();
    m.loaded_by_sessions.sort();
    m.challenges.sort_by_key(challenge_id);
    serde_json::to_value(m).unwrap()
}

fn log_in(dir: &Path, store: &str) -> OpLog {
    OpLog::open(
        &dir.join("oplog"),
        store.parse::<StoreKey>().unwrap(),
        DeviceId::random(),
        OplogOptions::default(),
    )
    .unwrap()
}

fn fold_of(bodies: Vec<OpBody>) -> StoreState {
    let mut st = StoreState::default();
    let mut clock = engram_types::sync::HlcClock::new(DeviceId::random());
    for b in bodies {
        let op = Op::new(clock.tick(1), StoreKey::global(), b);
        st.apply(&op);
    }
    st
}

fn kinds(ops: &[Op]) -> Vec<String> {
    ops.iter()
        .map(|o| match &o.body {
            OpBody::Set { field, .. } => format!("set:{field}"),
            b => b.kind().to_string(),
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Conversion
// ---------------------------------------------------------------------------

#[test]
fn every_memory_key_is_a_known_or_structured_field() {
    let m = full_memory("m");
    let Value::Object(obj) = serde_json::to_value(&m).unwrap() else {
        panic!()
    };
    let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
    keys.sort();
    let mut expected: Vec<&str> = KNOWN_FIELDS
        .iter()
        .chain(STRUCTURED_FIELDS.iter())
        .copied()
        .collect();
    expected.sort();
    assert_eq!(
        keys, expected,
        "a new Memory field must be added to KNOWN_FIELDS (or get its own ops)"
    );
}

use serde_json::Value;

#[test]
fn a_create_folds_back_to_the_same_memory() {
    let m = full_memory("m1");
    let st = fold_of(diff_ops(None, &m).unwrap());
    let back = memory_from_state("m1", &st.memories["m1"]).unwrap();
    assert_eq!(normalized(back), normalized(m));
}

#[test]
fn an_unchanged_memory_diffs_to_nothing() {
    let m = full_memory("m1");
    let st = fold_of(diff_ops(None, &m).unwrap());
    assert_eq!(diff_ops(st.memories.get("m1"), &m).unwrap(), vec![]);
    // Order of the list-shaped structures is not a change.
    let mut reordered = m.clone();
    reordered.links.reverse();
    reordered.supersedes.reverse();
    assert_eq!(diff_ops(st.memories.get("m1"), &reordered).unwrap(), vec![]);
}

#[test]
fn a_field_change_is_one_set_and_a_cleared_option_is_null() {
    let m = full_memory("m1");
    let st = fold_of(diff_ops(None, &m).unwrap());
    let mut post = m.clone();
    post.summary = "new".into();
    post.title = None;
    let ops = diff_ops(st.memories.get("m1"), &post).unwrap();
    assert_eq!(
        ops,
        vec![
            OpBody::Set {
                mem: "m1".into(),
                field: "summary".into(),
                val: "new".into()
            },
            OpBody::Set {
                mem: "m1".into(),
                field: "title".into(),
                val: Value::Null
            },
        ]
    );
    let mut all = diff_ops(None, &m).unwrap();
    all.extend(ops);
    let back = memory_from_state("m1", &fold_of(all).memories["m1"]).unwrap();
    assert_eq!(normalized(back), normalized(post));
}

#[test]
fn a_field_this_binary_does_not_know_is_never_cleared() {
    let m = memory("m1");
    let mut bodies = diff_ops(None, &m).unwrap();
    bodies.push(OpBody::Set {
        mem: "m1".into(),
        field: "future_field".into(),
        val: "kept".into(),
    });
    let st = fold_of(bodies);
    assert_eq!(diff_ops(st.memories.get("m1"), &m).unwrap(), vec![]);
}

#[test]
fn links_follow_the_proposal_and_put_rules() {
    let mut m = memory("m1");
    let base = diff_ops(None, &m).unwrap();
    let st0 = fold_of(base.clone());
    let mut proposed = Link::new("t", LinkKind::RelatedTo, LinkOrigin::Similarity);
    proposed.status = LinkStatus::Proposed;
    m.links = vec![proposed.clone()];
    let ops = diff_ops(st0.memories.get("m1"), &m).unwrap();
    assert!(
        matches!(&ops[..], [OpBody::LinkPropose { attrs, .. }] if attrs.contains_key("origin")),
        "a new proposed link is a proposal: {ops:?}"
    );

    // Confirming it: the first put carries every attribute.
    let mut bodies = base;
    bodies.extend(ops);
    let st1 = fold_of(bodies.clone());
    m.links[0].status = LinkStatus::Confirmed;
    let ops = diff_ops(st1.memories.get("m1"), &m).unwrap();
    let [OpBody::LinkPut { attrs, .. }] = &ops[..] else {
        panic!("{ops:?}")
    };
    assert_eq!(attrs, &crate::oplog::convert::link_attrs(&m.links[0]));

    // A later change carries only what changed; a removed attribute is null.
    bodies.extend(ops);
    let st2 = fold_of(bodies.clone());
    m.links[0].note = Some("n".into());
    m.links[0].at = None;
    let ops = diff_ops(st2.memories.get("m1"), &m).unwrap();
    let [OpBody::LinkPut { attrs, .. }] = &ops[..] else {
        panic!("{ops:?}")
    };
    assert_eq!(attrs.len(), 2);
    assert_eq!(attrs["note"], "n");
    assert_eq!(attrs["at"], Value::Null);

    // Removing it.
    bodies.extend(ops);
    let st3 = fold_of(bodies.clone());
    m.links.clear();
    let ops = diff_ops(st3.memories.get("m1"), &m).unwrap();
    assert!(matches!(&ops[..], [OpBody::LinkDel { .. }]), "{ops:?}");

    // A proposal on a removed key is not sent: a decided key is never
    // re-proposed.
    bodies.extend(ops);
    let st4 = fold_of(bodies.clone());
    m.links = vec![proposed];
    let ops = diff_ops(st4.memories.get("m1"), &m).unwrap();
    assert_eq!(ops, vec![]);
}

#[test]
fn a_set_removal_takes_only_the_tags_it_saw() {
    let mut m = memory("m1");
    m.source_sessions = vec!["s".into()];
    let mut bodies = diff_ops(None, &m).unwrap();
    let st = fold_of(bodies.clone());
    m.source_sessions.clear();
    let del = diff_ops(st.memories.get("m1"), &m).unwrap();
    assert!(
        matches!(&del[..], [OpBody::ElemDel { tags, .. }] if tags.len() == 1),
        "{del:?}"
    );
    // Another replica adds the same element concurrently: it survives.
    bodies.push(OpBody::ElemAdd {
        mem: "m1".into(),
        set: "source_sessions".into(),
        elem: "s".into(),
    });
    bodies.extend(del);
    let st = fold_of(bodies);
    assert_eq!(st.memories["m1"].set_elems("source_sessions"), vec!["s"]);
}

#[test]
fn challenges_are_added_and_cleared_by_content_id() {
    let mut m = memory("m1");
    let mut bodies = diff_ops(None, &m).unwrap();
    let st = fold_of(bodies.clone());
    m.challenges = vec![Challenge::new("e1")];
    let ops = diff_ops(st.memories.get("m1"), &m).unwrap();
    assert!(
        matches!(&ops[..], [OpBody::ChallengeAdd { cid, .. }] if *cid == challenge_id(&m.challenges[0]))
    );
    bodies.extend(ops);
    let st = fold_of(bodies);
    let cleared = m.challenges[0].clone();
    m.challenges.clear();
    let ops = diff_ops(st.memories.get("m1"), &m).unwrap();
    assert_eq!(
        ops,
        vec![OpBody::ChallengeClear {
            mem: "m1".into(),
            cids: vec![challenge_id(&cleared)]
        }]
    );
}

#[test]
fn every_produced_op_passes_validation() {
    let m = full_memory("m1");
    for b in diff_ops(None, &m).unwrap() {
        b.validate().unwrap();
    }
    assert!(memory_fields(&m)
        .unwrap()
        .keys()
        .all(|k| KNOWN_FIELDS.contains(&k.as_str())));
}

// ---------------------------------------------------------------------------
// The store's write paths
// ---------------------------------------------------------------------------

struct Synced {
    _tmp: TempDir,
    store: MemoryStore,
    sync: Arc<StoreSync>,
}

async fn synced() -> Synced {
    let tmp = TempDir::new().unwrap();
    let project = tmp.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let mut store = MemoryStore::init(&project, &InMemoryRegistry::new())
        .await
        .unwrap();
    assert!(store.sync().is_none(), "sync is off by default");
    let sync = StoreSync::shared(log_in(tmp.path(), "p:abc"));
    store.attach_sync(sync.clone());
    Synced {
        _tmp: tmp,
        store,
        sync,
    }
}

impl Synced {
    /// Every op in the log, read back from the files.
    fn ops(&self) -> Vec<Op> {
        self.sync
            .log()
            .read_family(engram_types::sync::Family::Memory)
            .unwrap()
            .ops
    }

    /// The fold read from scratch must equal every memory as the store
    /// reads it back from its file.
    async fn assert_fold_matches_files(&self) {
        let fold = self.sync.log().fold().unwrap();
        let mut live: Vec<&String> = fold.live().map(|(id, _)| id).collect();
        live.sort();
        let mut files: Vec<String> = self.store.list_ids().await.unwrap().into_iter().collect();
        files.sort();
        assert_eq!(live, files.iter().collect::<Vec<_>>());
        for id in files {
            let on_disk = self.store.get(&id).await.unwrap();
            let folded = crate::oplog::convert::materialize(&fold, &id).unwrap();
            assert_eq!(normalized(folded), normalized(on_disk), "memory {id}");
        }
    }
}

#[tokio::test]
async fn each_store_write_produces_its_ops() {
    let s = synced().await;
    let store = &s.store;
    let mut n = 0;
    let mut new_ops = |expected: &[&str]| {
        let ops = s.ops();
        let got = kinds(&ops[n..]);
        n = ops.len();
        assert_eq!(got, expected);
    };

    store.create(&full_memory("a")).await.unwrap();
    new_ops(&[
        "create",
        "link_put",
        "link_propose",
        "link_put",
        // supersedes ×2, source_sessions, successors ×2, loaded_by_sessions
        "elem_add",
        "elem_add",
        "elem_add",
        "elem_add",
        "elem_add",
        "elem_add",
        "challenge_add",
    ]);

    store
        .update_with("a", |m| {
            m.summary = "changed".into();
            Ok(())
        })
        .await
        .unwrap();
    new_ops(&["set:summary", "set:updated_at"]);

    store
        .update(
            "a",
            MemoryUpdate {
                tags: Some(vec!["x".into()]),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    new_ops(&["set:tags", "set:updated_at"]);

    store
        .invalidate_with("a", Some("b".into()), Utc::now())
        .await
        .unwrap();
    new_ops(&["set:invalidated_at", "set:superseded_by", "set:updated_at"]);

    store
        .create_batch(&[memory("b"), memory("c")])
        .await
        .unwrap();
    new_ops(&["create", "create"]);

    let (updated, errors) = store
        .update_batch_with(&["b".to_string(), "c".to_string(), "zz".to_string()], |m| {
            m.criticality = 0.9;
            Ok(())
        })
        .await
        .unwrap();
    assert_eq!(updated.len(), 2);
    assert_eq!(errors.len(), 1);
    new_ops(&[
        "set:criticality",
        "set:updated_at",
        "set:criticality",
        "set:updated_at",
    ]);

    store.delete("b").await.unwrap();
    new_ops(&["delete"]);
    assert!(store.delete_if("c", |_| false).await.is_ok());
    new_ops(&[]);
    store.delete_if("c", |_| true).await.unwrap();
    new_ops(&["delete"]);

    store.create(&memory("d")).await.unwrap();
    store.create(&memory("e")).await.unwrap();
    new_ops(&["create", "create"]);
    store
        .delete_batch_if(&["d".to_string(), "e".to_string()], |_| true)
        .await
        .unwrap();
    new_ops(&["delete", "delete"]);

    s.assert_fold_matches_files().await;
}

#[tokio::test]
async fn rewriting_an_unchanged_memory_produces_no_op() {
    let s = synced().await;
    let m = full_memory("a");
    s.store.create(&m).await.unwrap();
    let before = s.ops().len();
    // Consolidation and imports re-create memories that already exist.
    s.store.create(&m).await.unwrap();
    s.store
        .create_batch(std::slice::from_ref(&m))
        .await
        .unwrap();
    // A read-back memory written again (what migrate/rollback rewrite).
    let read = s.store.get("a").await.unwrap();
    s.store.create(&read).await.unwrap();
    assert_eq!(s.ops().len(), before);
    s.assert_fold_matches_files().await;
}

#[tokio::test]
async fn a_memory_written_before_sync_gets_a_create_on_its_first_write() {
    let tmp = TempDir::new().unwrap();
    let project = tmp.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let mut store = MemoryStore::init(&project, &InMemoryRegistry::new())
        .await
        .unwrap();
    store.create(&memory("old")).await.unwrap();
    let sync = StoreSync::shared(log_in(tmp.path(), "p:abc"));
    store.attach_sync(sync.clone());
    store
        .update_with("old", |m| {
            m.summary = "s".into();
            Ok(())
        })
        .await
        .unwrap();
    let ops = sync
        .log()
        .read_family(engram_types::sync::Family::Memory)
        .unwrap()
        .ops;
    // The first local write runs the checkout's first scan as the log's
    // owner, which sends the memory as new; the update follows it.
    assert_eq!(kinds(&ops).first().map(String::as_str), Some("create"));
    assert_eq!(
        sync.log().fold().unwrap().memories["old"].values()["summary"],
        serde_json::json!("s")
    );
}

#[tokio::test]
async fn a_write_after_a_delete_is_not_replicated() {
    let s = synced().await;
    s.store.create(&memory("a")).await.unwrap();
    s.store.delete("a").await.unwrap();
    let before = s.ops().len();
    s.store.create(&memory("a")).await.unwrap();
    assert_eq!(s.ops().len(), before, "a deleted id stays deleted");
}

#[tokio::test]
async fn another_process_appends_are_seen_before_the_next_diff() {
    let s = synced().await;
    s.store.create(&memory("a")).await.unwrap();
    // Another process (its own fold) changes the memory.
    let other = StoreSync::unshared(
        OpLog::open(
            s.sync.log().dir(),
            s.sync.log().store().clone(),
            s.sync.log().device(),
            OplogOptions::default(),
        )
        .unwrap(),
    );
    let mut changed = s.store.get("a").await.unwrap();
    changed.summary = "elsewhere".into();
    other.record_writes(std::slice::from_ref(&changed)).unwrap();
    // Writing the same value here is no change.
    let before = s.ops().len();
    s.sync
        .record_writes(std::slice::from_ref(&changed))
        .unwrap();
    assert_eq!(s.ops().len(), before);
}

#[test]
fn the_cached_fold_equals_a_full_fold_through_rotation_and_compaction() {
    let tmp = TempDir::new().unwrap();
    let opts = OplogOptions {
        segment_bytes: 2048,
        keep_ops_days: 1,
        keep_unacked_local: false,
    };
    let key: StoreKey = "p:abc".parse().unwrap();
    let dev = DeviceId::random();
    let log = OpLog::open(&tmp.path().join("oplog"), key.clone(), dev, opts.clone()).unwrap();
    let writer = StoreSync::unshared(OpLog::open(log.dir(), key, dev, opts).unwrap());
    let reader = StoreSync::unshared(log);
    let day = 86_400_000u64;
    let t0 = 1_800_000_000_000u64;
    for round in 0..6u64 {
        for i in 0..8 {
            let mut m = memory(&format!("m{i}"));
            m.summary = format!("round {round}");
            let ops = convert_ops(&writer, &m);
            writer
                .log()
                .append_local_at(t0 + round * 2 * day + i, ops)
                .unwrap();
        }
        if round == 3 {
            writer
                .log()
                .compact_at(t0 + round * 2 * day + day / 2)
                .unwrap();
        }
        let cached = reader.with_fold(|c| Ok(c.state().clone())).unwrap();
        assert_eq!(cached, reader.log().fold().unwrap(), "round {round}");
    }
}

fn convert_ops(sync: &StoreSync, m: &Memory) -> Vec<OpBody> {
    sync.with_fold(|c| diff_ops(c.state().memories.get(&m.id), m))
        .unwrap()
}

/// The fold is read back from disk as JSON; a float that does not survive
/// that round trip exactly would never equal the file's value, and every
/// new process would send the same `set` again.
#[test]
fn a_fold_read_from_disk_equals_the_written_memory_with_any_float() {
    let tmp = TempDir::new().unwrap();
    let log = log_in(tmp.path(), "p:abc");
    let first = StoreSync::unshared(
        OpLog::open(
            log.dir(),
            log.store().clone(),
            log.device(),
            OplogOptions::default(),
        )
        .unwrap(),
    );
    let mut m = memory("f");
    m.criticality = 0.9883853299755387;
    let mut l = Link::new("t", LinkKind::RelatedTo, LinkOrigin::Similarity);
    l.status = LinkStatus::Proposed;
    l.confidence = 0.9883853299755387;
    m.links = vec![l];
    first.record_writes(std::slice::from_ref(&m)).unwrap();
    // A new process: its fold comes from the files only.
    let second = StoreSync::unshared(log);
    assert_eq!(convert_ops(&second, &m), vec![]);
}

/// A challenge the fold cleared but the file still lists (the fold ahead of
/// the file) is not re-added: the fold would ignore it on every write.
#[test]
fn a_cleared_challenge_still_in_the_file_sends_nothing() {
    let mut m = memory("m1");
    m.challenges = vec![Challenge::new("e1")];
    let mut bodies = diff_ops(None, &m).unwrap();
    bodies.push(OpBody::ChallengeClear {
        mem: "m1".into(),
        cids: vec![challenge_id(&m.challenges[0])],
    });
    let st = fold_of(bodies);
    assert_eq!(diff_ops(st.memories.get("m1"), &m).unwrap(), vec![]);
}

/// A batch that lists one id twice writes the last copy, so the fold takes
/// only the last copy too.
#[test]
fn a_batch_with_one_id_twice_records_only_the_last_copy() {
    let tmp = TempDir::new().unwrap();
    let sync = StoreSync::unshared(log_in(tmp.path(), "p:abc"));
    let mut a = memory("a");
    a.supersedes = vec!["old".into()];
    let mut b = a.clone();
    b.supersedes.clear();
    sync.record_writes(&[a, b.clone()]).unwrap();
    let st = sync.log().fold().unwrap();
    assert_eq!(
        normalized(memory_from_state("a", st.memories.get("a").unwrap()).unwrap()),
        normalized(b)
    );
}

/// A fold released as idle is rebuilt from the log on the next write: the
/// write after the release diffs against the same state (an unchanged
/// memory appends nothing, a change appends its op) and the fold still
/// matches the files.
#[tokio::test]
async fn a_released_fold_is_rebuilt_from_the_log() {
    let s = synced().await;
    let m = full_memory("a");
    s.store.create(&m).await.unwrap();
    let before = s.ops().len();
    // Not idle for an hour: nothing is released.
    assert_eq!(
        crate::store::sync::release_idle_folds(std::time::Duration::from_secs(3600)),
        0
    );
    assert!(crate::store::sync::release_idle_folds(std::time::Duration::ZERO) >= 1);
    s.store.create(&m).await.unwrap();
    assert_eq!(s.ops().len(), before, "an unchanged memory appends nothing");
    let mut changed = s.store.get("a").await.unwrap();
    changed.content.push_str(" more");
    crate::store::sync::release_idle_folds(std::time::Duration::ZERO);
    s.store.create(&changed).await.unwrap();
    assert!(s.ops().len() > before);
    s.assert_fold_matches_files().await;
}

/// A device cannot replicate only some of a project store's memories, so
/// only one of `shared` / `personal`, or `git-only`, keeps the project
/// store off; the global store and groups do not depend on them.
#[test]
fn a_project_store_syncs_only_with_both_kinds_and_no_git_only() {
    use super::sync::sync_options;
    let pid = "0123456789abcdef";
    let mut g = engram_types::GlobalConfig::default();
    g.sync.enabled = Some(true);
    assert!(sync_options(pid, &g).is_some());
    g.sync.personal = false;
    assert!(sync_options(pid, &g).is_none());
    assert!(sync_options(paths::GLOBAL_PROJECT_ID, &g).is_some());
    g.sync.personal = true;
    g.sync.shared = false;
    assert!(sync_options(pid, &g).is_none());
    g.sync.shared = true;
    let project: engram_types::settings::SyncProjectConfig =
        toml::from_str("shared = \"git-only\"").unwrap();
    g.sync.projects.insert(pid.to_string(), project);
    assert!(sync_options(pid, &g).is_none());
    assert!(sync_options("fedcba9876543210", &g).is_some());
}
