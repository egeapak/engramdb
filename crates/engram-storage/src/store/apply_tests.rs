//! Two replicas of one store exchanging ops (server plan §6.8, Phase 1.2).
//!
//! Each replica is a real store in its own directory with its own op log
//! (same store key, its own device). `exchange` sends each side the ops the
//! other produced, through [`MemoryStore::apply_remote`]. After it, both
//! folds are equal and every memory file is byte-equal.

use super::sync::StoreSync;
use super::*;
use crate::oplog::{OpLog, OplogOptions};
use crate::registry::InMemoryRegistry;
use engram_types::sync::{DeviceId, Family, Op, StoreKey};
use engram_types::{Challenge, Link, LinkKind, LinkOrigin, LinkStatus, MemoryType, Provenance};
use std::collections::BTreeMap;
use std::sync::Arc;
use tempfile::TempDir;

struct Replica {
    _tmp: TempDir,
    store: MemoryStore,
    sync: Arc<StoreSync>,
    device: DeviceId,
    /// How many of its own ops were already sent to the other replica.
    sent: std::cell::Cell<usize>,
}

async fn replica() -> Replica {
    let tmp = TempDir::new().unwrap();
    let project = tmp.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let mut store = MemoryStore::init(&project, &InMemoryRegistry::new())
        .await
        .unwrap();
    let device = DeviceId::random();
    let log = OpLog::open(
        &tmp.path().join("oplog"),
        "p:shared".parse::<StoreKey>().unwrap(),
        device,
        OplogOptions::default(),
    )
    .unwrap();
    let sync = StoreSync::unshared(log);
    store.attach_sync(sync.clone());
    Replica {
        _tmp: tmp,
        store,
        sync,
        device,
        sent: Default::default(),
    }
}

impl Replica {
    /// The ops this replica produced itself.
    fn own_ops(&self) -> Vec<Op> {
        self.sync
            .log()
            .read_family(Family::Memory)
            .unwrap()
            .ops
            .into_iter()
            .filter(|o| o.hlc.device == self.device)
            .collect()
    }

    /// Memory id → the raw bytes of its file and the directory it is in.
    async fn files(&self) -> BTreeMap<String, (Visibility, String)> {
        let mut out = BTreeMap::new();
        for vis in [Visibility::Shared, Visibility::Personal] {
            let dir = self.store.get_memories_dir(&vis).unwrap();
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for e in entries {
                let path = e.unwrap().path();
                if path.extension().and_then(|x| x.to_str()) != Some("md") {
                    continue;
                }
                let text = std::fs::read_to_string(&path).unwrap();
                let m = memory_file::parse_memory_file(&text).unwrap();
                assert!(
                    out.insert(m.id.clone(), (vis, text)).is_none(),
                    "memory {} has two files",
                    m.id
                );
            }
        }
        out
    }
}

/// Send each side the ops the other produced since the last exchange, as
/// an incremental sync would. Applying must produce no op.
async fn exchange(a: &Replica, b: &Replica) {
    let (a_before, b_before) = (a.own_ops().len(), b.own_ops().len());
    let from_a = a.own_ops().split_off(a.sent.replace(a_before));
    let from_b = b.own_ops().split_off(b.sent.replace(b_before));
    b.store.apply_remote(&from_a).await.unwrap();
    a.store.apply_remote(&from_b).await.unwrap();
    assert_eq!(a.own_ops().len(), a_before, "applying produced ops on a");
    assert_eq!(b.own_ops().len(), b_before, "applying produced ops on b");
}

async fn assert_converged(a: &Replica, b: &Replica) {
    assert_eq!(a.sync.log().fold().unwrap(), b.sync.log().fold().unwrap());
    let (fa, fb) = (a.files().await, b.files().await);
    assert_eq!(fa.keys().collect::<Vec<_>>(), fb.keys().collect::<Vec<_>>());
    for (id, (va, ta)) in &fa {
        let (vb, tb) = &fb[id];
        assert_eq!(va, vb, "memory {id}: directory");
        assert_eq!(ta, tb, "memory {id}: file bytes");
    }
    // The index agrees with the files.
    for r in [a, b] {
        let mut ids: Vec<String> = r.store.list_ids().await.unwrap().into_iter().collect();
        ids.sort();
        assert_eq!(ids, fa.keys().cloned().collect::<Vec<_>>());
    }
}

fn memory(id: &str) -> Memory {
    let mut m = Memory::new(
        MemoryType::Decision,
        format!("summary of {id}"),
        "content",
        Provenance::human(),
    );
    m.id = id.to_string();
    m
}

/// A create on one replica, sent to both.
async fn seeded(ids: &[&str]) -> (Replica, Replica) {
    let (a, b) = (replica().await, replica().await);
    for id in ids {
        a.store.create(&memory(id)).await.unwrap();
    }
    exchange(&a, &b).await;
    (a, b)
}

#[tokio::test]
async fn a_create_reaches_the_other_replica_byte_equal() {
    let (a, b) = seeded(&["m1", "m2"]).await;
    assert_converged(&a, &b).await;
    assert_eq!(b.store.get("m1").await.unwrap().summary, "summary of m1");
}

#[tokio::test]
async fn concurrent_field_writes_converge_on_the_later_one() {
    let (a, b) = seeded(&["m1"]).await;
    a.store
        .update_with("m1", |m| {
            m.summary = "from a".into();
            m.tags = vec!["a".into()];
            Ok(())
        })
        .await
        .unwrap();
    b.store
        .update_with("m1", |m| {
            m.summary = "from b".into();
            Ok(())
        })
        .await
        .unwrap();
    exchange(&a, &b).await;
    assert_converged(&a, &b).await;
    let m = a.store.get("m1").await.unwrap();
    // b wrote last; a's tag change is its own field and survives.
    assert_eq!(m.summary, "from b");
    assert_eq!(m.tags, vec!["a".to_string()]);
}

#[tokio::test]
async fn a_delete_is_final_against_a_concurrent_update() {
    let (a, b) = seeded(&["m1", "m2"]).await;
    a.store.delete("m1").await.unwrap();
    b.store
        .update_with("m1", |m| {
            m.summary = "edited".into();
            Ok(())
        })
        .await
        .unwrap();
    exchange(&a, &b).await;
    assert_converged(&a, &b).await;
    assert!(b.store.get("m1").await.is_err());
}

#[tokio::test]
async fn a_confirmed_link_wins_over_a_concurrent_proposal() {
    let (a, b) = seeded(&["m1", "m2"]).await;
    a.store
        .update_with("m1", |m| {
            m.links
                .push(Link::new("m2", LinkKind::Supports, LinkOrigin::Human));
            Ok(())
        })
        .await
        .unwrap();
    b.store
        .update_with("m1", |m| {
            let mut l = Link::new("m2", LinkKind::Supports, LinkOrigin::Similarity);
            l.status = LinkStatus::Proposed;
            l.confidence = 0.42;
            m.links.push(l);
            Ok(())
        })
        .await
        .unwrap();
    exchange(&a, &b).await;
    assert_converged(&a, &b).await;
    let m = b.store.get("m1").await.unwrap();
    assert_eq!(m.links.len(), 1);
    assert_eq!(m.links[0].status, LinkStatus::Confirmed);
    assert_eq!(m.links[0].origin, LinkOrigin::Human);
}

#[tokio::test]
async fn a_set_add_survives_a_concurrent_remove_of_another_element() {
    let (a, b) = seeded(&["m1"]).await;
    a.store
        .update_with("m1", |m| {
            m.source_sessions = vec!["s1".into()];
            Ok(())
        })
        .await
        .unwrap();
    exchange(&a, &b).await;
    a.store
        .update_with("m1", |m| {
            m.source_sessions.clear();
            Ok(())
        })
        .await
        .unwrap();
    b.store
        .update_with("m1", |m| {
            m.source_sessions.push("s2".into());
            Ok(())
        })
        .await
        .unwrap();
    exchange(&a, &b).await;
    assert_converged(&a, &b).await;
    assert_eq!(
        a.store.get("m1").await.unwrap().source_sessions,
        vec!["s2".to_string()]
    );
}

#[tokio::test]
async fn a_challenge_clear_keeps_a_concurrent_new_challenge() {
    let (a, b) = seeded(&["m1"]).await;
    a.store
        .update_with("m1", |m| {
            m.challenges.push(Challenge::new("first"));
            Ok(())
        })
        .await
        .unwrap();
    exchange(&a, &b).await;
    a.store
        .update_with("m1", |m| {
            m.challenges.clear();
            Ok(())
        })
        .await
        .unwrap();
    b.store
        .update_with("m1", |m| {
            m.challenges.push(Challenge::new("second"));
            Ok(())
        })
        .await
        .unwrap();
    exchange(&a, &b).await;
    assert_converged(&a, &b).await;
    let evidence: Vec<String> = a
        .store
        .get("m1")
        .await
        .unwrap()
        .challenges
        .into_iter()
        .map(|c| c.evidence)
        .collect();
    assert_eq!(evidence, vec!["second".to_string()]);
}

/// A memory turned personal on one replica while a shared memory links to
/// it: the shared file stops naming it on both, a symmetric link moves to
/// the personal side, and the links come back when it turns shared again.
#[tokio::test]
async fn a_shared_file_never_names_a_personal_memory_after_a_merge() {
    let (a, b) = seeded(&["s", "t"]).await;
    a.store
        .update_with("s", |m| {
            m.links
                .push(Link::new("t", LinkKind::Supports, LinkOrigin::Human));
            m.links
                .push(Link::new("t", LinkKind::RelatedTo, LinkOrigin::Human));
            Ok(())
        })
        .await
        .unwrap();
    b.store
        .update_with("t", |m| {
            m.visibility = Visibility::Personal;
            Ok(())
        })
        .await
        .unwrap();
    exchange(&a, &b).await;
    assert_converged(&a, &b).await;
    for r in [&a, &b] {
        let s = r.store.get("s").await.unwrap();
        assert!(
            s.links.is_empty(),
            "the shared file names a personal memory"
        );
        let t = r.store.get("t").await.unwrap();
        assert_eq!(t.visibility, Visibility::Personal);
        assert_eq!(
            t.links.len(),
            1,
            "the symmetric link moves to the personal side"
        );
        assert_eq!(
            (t.links[0].to.as_str(), &t.links[0].kind),
            ("s", &LinkKind::RelatedTo)
        );
    }

    // A local write of either memory does not remove the suppressed links.
    let before = a.own_ops().len();
    a.store
        .update_with("s", |m| {
            m.tags = vec!["x".into()];
            Ok(())
        })
        .await
        .unwrap();
    a.store
        .update_with("t", |m| {
            m.tags = vec!["y".into()];
            Ok(())
        })
        .await
        .unwrap();
    // Per write: `set tags` and `set updated_at`, no link or set removal.
    assert_eq!(a.own_ops().len(), before + 4);

    // A review on the personal side reaches the owner's link.
    a.store
        .update_with("t", |m| {
            m.links[0].note = Some("checked".into());
            Ok(())
        })
        .await
        .unwrap();
    b.store
        .update_with("t", |m| {
            m.visibility = Visibility::Shared;
            Ok(())
        })
        .await
        .unwrap();
    exchange(&a, &b).await;
    assert_converged(&a, &b).await;
    let s = a.store.get("s").await.unwrap();
    assert_eq!(s.links.len(), 2, "the links are back");
    let related = s
        .links
        .iter()
        .find(|l| l.kind == LinkKind::RelatedTo)
        .unwrap();
    assert_eq!(related.note.as_deref(), Some("checked"));
    assert!(a.store.get("t").await.unwrap().links.is_empty());
}

#[tokio::test]
async fn ops_delivered_twice_or_in_any_order_converge() {
    let (a, b) = seeded(&["m1"]).await;
    for i in 0..3 {
        a.store
            .update_with("m1", |m| {
                m.summary = format!("a{i}");
                Ok(())
            })
            .await
            .unwrap();
    }
    let mut ops = a.own_ops();
    ops.reverse();
    b.store.apply_remote(&ops).await.unwrap();
    b.store.apply_remote(&ops).await.unwrap();
    exchange(&a, &b).await;
    assert_converged(&a, &b).await;
    assert_eq!(b.store.get("m1").await.unwrap().summary, "a2");
}

#[tokio::test]
async fn apply_needs_an_op_log() {
    let tmp = TempDir::new().unwrap();
    let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
        .await
        .unwrap();
    assert!(store.apply_remote(&[]).await.is_err());
}

/// A link added on one side to a memory the other side turned personal:
/// the personal memory's file gets the mirror on both replicas.
#[tokio::test]
async fn a_new_link_to_a_memory_turned_personal_mirrors_on_both() {
    let (a, b) = seeded(&["s", "t"]).await;
    a.store
        .update_with("s", |m| {
            m.links
                .push(Link::new("t", LinkKind::RelatedTo, LinkOrigin::Human));
            Ok(())
        })
        .await
        .unwrap();
    b.store
        .update_with("t", |m| {
            m.visibility = Visibility::Personal;
            Ok(())
        })
        .await
        .unwrap();
    exchange(&a, &b).await;
    assert_converged(&a, &b).await;
    assert_eq!(b.store.get("t").await.unwrap().links.len(), 1);
}

/// Mirrored shared `s` → personal `t`; deleting `s` takes the mirror out
/// of `t`'s file on both replicas, and a later edit of `t` does not turn
/// the stale mirror into `t`'s own link.
#[tokio::test]
async fn deleting_the_owner_of_a_mirror_rewrites_the_personal_file() {
    let (a, b) = seeded(&["s", "t"]).await;
    a.store
        .update_with("s", |m| {
            m.links
                .push(Link::new("t", LinkKind::RelatedTo, LinkOrigin::Human));
            Ok(())
        })
        .await
        .unwrap();
    b.store
        .update_with("t", |m| {
            m.visibility = Visibility::Personal;
            Ok(())
        })
        .await
        .unwrap();
    exchange(&a, &b).await;
    a.store.delete("s").await.unwrap();
    assert!(a.store.get("t").await.unwrap().links.is_empty());
    let before = a.own_ops().len();
    a.store
        .update_with("t", |m| {
            m.tags = vec!["x".into()];
            Ok(())
        })
        .await
        .unwrap();
    // `set tags` and `set updated_at` only.
    assert_eq!(a.own_ops().len(), before + 2);
    exchange(&a, &b).await;
    assert_converged(&a, &b).await;
}

/// A shared file never names a deleted memory that was personal, on the
/// replica that deleted it or the one that applied the delete.
#[tokio::test]
async fn a_deleted_personal_memory_is_not_named_by_a_shared_file() {
    let (a, b) = seeded(&["s", "t"]).await;
    a.store
        .update_with("s", |m| {
            m.links
                .push(Link::new("t", LinkKind::Supports, LinkOrigin::Human));
            Ok(())
        })
        .await
        .unwrap();
    b.store
        .update_with("t", |m| {
            m.visibility = Visibility::Personal;
            Ok(())
        })
        .await
        .unwrap();
    exchange(&a, &b).await;
    a.store.delete("t").await.unwrap();
    exchange(&a, &b).await;
    assert_converged(&a, &b).await;
    for r in [&a, &b] {
        assert!(r.store.get("s").await.unwrap().links.is_empty());
    }
}

/// Removing a mirror from the personal memory's file unlinks the edge on
/// both replicas.
#[tokio::test]
async fn unlinking_a_mirror_from_the_personal_side_removes_the_edge() {
    let (a, b) = seeded(&["s", "t"]).await;
    a.store
        .update_with("s", |m| {
            m.links
                .push(Link::new("t", LinkKind::RelatedTo, LinkOrigin::Human));
            Ok(())
        })
        .await
        .unwrap();
    b.store
        .update_with("t", |m| {
            m.visibility = Visibility::Personal;
            Ok(())
        })
        .await
        .unwrap();
    exchange(&a, &b).await;
    let t = a
        .store
        .update_with("t", |m| {
            m.links.clear();
            Ok(())
        })
        .await
        .unwrap();
    assert!(
        t.links.is_empty(),
        "the write returns the memory as written"
    );
    assert!(a.store.get("t").await.unwrap().links.is_empty());
    exchange(&a, &b).await;
    assert_converged(&a, &b).await;
    // Turning `t` shared again brings nothing back: the edge is gone.
    b.store
        .update_with("t", |m| {
            m.visibility = Visibility::Shared;
            Ok(())
        })
        .await
        .unwrap();
    exchange(&a, &b).await;
    assert_converged(&a, &b).await;
    assert!(a.store.get("s").await.unwrap().links.is_empty());
}

// ---------------------------------------------------------------------------
// Received input checked at the boundary (SS-3 / SEC-1 / SEC-4)
// ---------------------------------------------------------------------------

/// The ops of a create on another device, with the memory id replaced.
fn foreign_create(id: &str, mem: &str) -> Vec<Op> {
    let device = DeviceId::random();
    crate::oplog::convert::diff_ops(None, &memory(id))
        .unwrap()
        .into_iter()
        .enumerate()
        .map(|(i, mut body)| {
            if let engram_types::sync::OpBody::Create { mem: m, .. }
            | engram_types::sync::OpBody::Set { mem: m, .. } = &mut body
            {
                *m = mem.to_string();
            }
            Op::new(
                engram_types::sync::Hlc::new(1_765_000_000_000, i as u16, device),
                "p:shared".parse().unwrap(),
                body,
            )
        })
        .collect()
}

/// A received op whose memory id is a path (`../x`, absolute) or unbounded
/// is skipped: nothing is written outside the memories directory, the fold
/// never holds it, and the rest of the page is applied. The log refuses it
/// too, as a last line.
#[tokio::test]
async fn a_received_op_with_a_path_hostile_id_is_skipped_and_writes_nothing() {
    let b = replica().await;
    let shared = b.store.get_memories_dir(&Visibility::Shared).unwrap();
    let outside = shared.join("../../escaped.md");
    let mut ops = foreign_create("x", "../../escaped");
    ops.extend(foreign_create("x", "/tmp/engramdb-escaped"));
    ops.extend(foreign_create("x", &"y".repeat(300)));
    ops.extend(foreign_create("fine", "fine"));
    let out = b.store.apply_remote(&ops).await.unwrap();
    assert_eq!(
        out.written
            .iter()
            .map(|m| m.id.as_str())
            .collect::<Vec<_>>(),
        ["fine"]
    );
    assert!(!outside.exists());
    assert!(!Path::new("/tmp/engramdb-escaped.md").exists());
    let fold = b.sync.log().fold().unwrap();
    assert_eq!(fold.memories.keys().collect::<Vec<_>>(), ["fine"]);
    assert!(b
        .sync
        .log()
        .append_received(&foreign_create("x", "../../escaped"))
        .is_err());
    // The file writer refuses such an id whatever the caller.
    let mut hostile = memory("x");
    hostile.id = "../../escaped".into();
    assert!(memory_file::write_memory_file(&hostile).is_err());
}

/// A received op whose id is a prefix of a live memory's id names another
/// memory, not that one: its delete removes no file, its create writes its
/// own file and leaves the other's alone.
#[tokio::test]
async fn a_received_prefix_id_never_touches_the_memory_it_prefixes() {
    let long = "0193ab00-0000-7000-8000-000000000001";
    let (a, b) = seeded(&[long]).await;
    let before = b.files().await;
    let device = DeviceId::random();
    let delete = Op::new(
        engram_types::sync::Hlc::new(1_765_000_000_000, 0, device),
        "p:shared".parse().unwrap(),
        engram_types::sync::OpBody::Delete {
            mem: "0193ab".into(),
        },
    );
    b.store.apply_remote(&[delete]).await.unwrap();
    assert_eq!(b.files().await, before, "the delete removed another file");
    assert!(b.store.get(long).await.is_ok());

    b.store
        .apply_remote(&foreign_create("0193ab00", "0193ab00"))
        .await
        .unwrap();
    let files = b.files().await;
    assert_eq!(files.get(long), before.get(long), "the create replaced it");
    assert!(files.contains_key("0193ab00"));
    drop(a);
}

// ---------------------------------------------------------------------------
// An apply cut short (SS-1)
// ---------------------------------------------------------------------------

/// The ops are folded and the pending record written, but no file: what an
/// apply leaves when its process stops between the two.
fn cut_short(r: &Replica, ops: &[Op]) {
    r.sync.apply_received(ops).unwrap();
    assert!(r.sync.pending().unwrap().is_some());
}

/// A received create whose file was never written is written by the next
/// scan, never sent as a delete; a received update is written, never
/// reverted; a received delete removes the file.
#[tokio::test]
async fn an_apply_cut_short_is_finished_not_turned_into_deletes_or_reverts() {
    let (a, b) = seeded(&["kept", "edited", "gone"]).await;
    let sent = a.own_ops().len();
    a.store.create(&memory("new")).await.unwrap();
    a.store
        .update_with("edited", |m| {
            m.summary = "edited on a".into();
            Ok(())
        })
        .await
        .unwrap();
    a.store.delete("gone").await.unwrap();
    let ops = a.own_ops().split_off(sent);
    let own = b.own_ops().len();

    cut_short(&b, &ops);
    assert!(b.store.get("new").await.is_err());

    let report = b.store.scan_external_full().await.unwrap();
    assert!(report.deleted.is_empty(), "{report:?}");
    assert!(report.replicated.is_empty(), "{report:?}");
    assert_eq!(b.own_ops().len(), own, "the scan sent ops");
    assert!(b.sync.pending().unwrap().is_none());
    assert_eq!(b.store.get("new").await.unwrap().summary, "summary of new");
    assert_eq!(b.store.get("edited").await.unwrap().summary, "edited on a");
    assert!(b.store.get("gone").await.is_err());
    assert_converged(&a, &b).await;
}

/// The next apply finishes the one cut short before its own.
#[tokio::test]
async fn the_next_apply_finishes_one_cut_short() {
    let (a, b) = seeded(&[]).await;
    a.store.create(&memory("first")).await.unwrap();
    let first = a.own_ops();
    cut_short(&b, &first);
    a.store.create(&memory("second")).await.unwrap();
    let second = a.own_ops().split_off(first.len());
    b.store.apply_remote(&second).await.unwrap();
    assert!(b.sync.pending().unwrap().is_none());
    assert!(b.store.get("first").await.is_ok());
    assert!(b.store.get("second").await.is_ok());
}

/// With no pending record (a log from before it existed), a live memory
/// with neither a file nor an index row was never written here: the scan
/// writes it from the fold instead of sending a delete. One removed by hand
/// (its row is there) is still a delete.
#[tokio::test]
async fn a_live_memory_with_no_file_and_no_row_is_written_not_deleted() {
    let (a, b) = seeded(&["by-hand"]).await;
    a.store.create(&memory("unwritten")).await.unwrap();
    let ops = a.own_ops().split_off(a.sent.get());
    cut_short(&b, &ops);
    b.sync.clear_pending().unwrap();
    let dir = b.store.get_memories_dir(&Visibility::Shared).unwrap();
    std::fs::remove_file(dir.join("by-hand.md")).unwrap();
    let report = b.store.scan_external().await.unwrap();
    assert_eq!(report.deleted, ["by-hand"]);
    assert!(b.store.get("unwritten").await.is_ok());
}

// ---------------------------------------------------------------------------
// Two checkouts of one repository (SS-2)
// ---------------------------------------------------------------------------

/// Two clones of one remote share the project id. Only the clone that owns
/// the id in the registry attaches the op log: the other opens with sync
/// off, so a scan there cannot read the memories it lacks as deletes.
#[tokio::test]
async fn only_the_checkout_that_owns_the_id_attaches_the_op_log() {
    if !std::process::Command::new("git")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
    {
        eprintln!("git is not installed; skipping");
        return;
    }
    std::env::set_var("ENGRAMDB_SYNC_ENABLED", "1");
    let tmp = TempDir::new().unwrap();
    let clone = |name: &str| {
        let dir = tmp.path().join(name);
        std::fs::create_dir_all(&dir).unwrap();
        for args in [
            &["init", "-q"][..],
            &[
                "remote",
                "add",
                "origin",
                "https://example.com/team/app.git",
            ][..],
        ] {
            let out = std::process::Command::new("git")
                .arg("-C")
                .arg(&dir)
                .args(args)
                .env_remove("GIT_DIR")
                .env_remove("GIT_WORK_TREE")
                .output()
                .unwrap();
            assert!(out.status.success());
        }
        dir
    };
    let (first, second) = (clone("first"), clone("second"));
    let registry = crate::registry::FileRegistry::global().unwrap();
    let owner = MemoryStore::init(&first, &registry).await.unwrap();
    let other = MemoryStore::init(&second, &registry).await.unwrap();
    assert_eq!(owner.project_id, other.project_id);
    assert!(owner.sync().is_some(), "the owning checkout syncs");
    assert!(other.sync().is_none(), "the second checkout must not");
    assert!(MemoryStore::open(&second).await.unwrap().sync().is_none());
    assert!(MemoryStore::open(&first).await.unwrap().sync().is_some());

    // A memory received in the owner is not a delete from the other.
    owner.create(&memory("only-in-first")).await.unwrap();
    let report = other.scan_external().await.unwrap();
    assert!(report.deleted.is_empty());
    let fold = owner.sync().unwrap().log().fold().unwrap();
    assert!(fold.deleted.is_empty());
    assert!(fold.memories.contains_key("only-in-first"));
}

/// A git checkout of `remote` at `root/name`; `None` when git is missing.
fn git_checkout(root: &Path, name: &str, remote: &str) -> Option<PathBuf> {
    let git = |dir: &Path, args: &[&str]| {
        std::process::Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .output()
            .ok()
            .filter(|o| o.status.success())
    };
    let dir = root.join(name);
    std::fs::create_dir_all(&dir).unwrap();
    git(&dir, &["init", "-q"])?;
    git(&dir, &["remote", "add", "origin", remote])?;
    Some(dir)
}

/// A registered checkout that moved away: the first clone to open takes
/// the entry over, and from then on it alone syncs (the moved one, opened
/// at its new path, does not).
#[tokio::test]
async fn a_moved_owner_is_replaced_by_the_first_clone_to_open() {
    std::env::set_var("ENGRAMDB_SYNC_ENABLED", "1");
    let tmp = TempDir::new().unwrap();
    let remote = "https://example.com/team/moved.git";
    let (Some(first), Some(second)) = (
        git_checkout(tmp.path(), "first", remote),
        git_checkout(tmp.path(), "second", remote),
    ) else {
        eprintln!("git is not installed; skipping");
        return;
    };
    let registry = crate::registry::FileRegistry::global().unwrap();
    assert!(MemoryStore::init(&first, &registry)
        .await
        .unwrap()
        .sync()
        .is_some());
    assert!(MemoryStore::init(&second, &registry)
        .await
        .unwrap()
        .sync()
        .is_none());
    let moved = tmp.path().join("moved");
    std::fs::rename(&first, &moved).unwrap();
    assert!(MemoryStore::open(&second).await.unwrap().sync().is_some());
    assert!(MemoryStore::open(&moved).await.unwrap().sync().is_none());
    assert!(MemoryStore::open(&second).await.unwrap().sync().is_some());
}

/// A real checkout takes a project over from its hosted copy (`sync
/// attach-project`): the registry points at the checkout, and every
/// memory of the op log is written into its files, none sent as a delete.
#[tokio::test]
async fn a_checkout_takes_a_project_over_from_its_hosted_copy() {
    std::env::set_var("ENGRAMDB_SYNC_ENABLED", "1");
    let tmp = TempDir::new().unwrap();
    let Some(clone) = git_checkout(tmp.path(), "app", "https://example.com/team/hosted.git") else {
        eprintln!("git is not installed; skipping");
        return;
    };
    let id = crate::project_id::compute_project_id(&clone);
    paths::ensure_private_dir(&paths::hosted_dir().unwrap()).unwrap();
    let hosted_dir = paths::hosted_project_dir(&id).unwrap();
    let registry = crate::registry::FileRegistry::global().unwrap();
    let hosted = MemoryStore::init(&hosted_dir, &registry).await.unwrap();
    assert_eq!(hosted.project_id, id);
    assert!(hosted.sync().is_some());
    hosted.create(&memory("from-the-server")).await.unwrap();

    let store = MemoryStore::init(&clone, &registry).await.unwrap();
    assert!(store.sync().is_some(), "the checkout takes over");
    let report = store.scan_external().await.unwrap();
    assert!(report.deleted.is_empty(), "{report:?}");
    assert_eq!(
        store.get("from-the-server").await.unwrap().summary,
        "summary of from-the-server"
    );
    assert!(paths::memories_dir(&clone)
        .join("from-the-server.md")
        .exists());
    assert!(MemoryStore::open(&hosted_dir)
        .await
        .unwrap()
        .sync()
        .is_none());
}

/// A local write after an apply cut short reads the fold's version: it
/// neither reverts the received edit nor brings back a received delete.
#[tokio::test]
async fn a_local_write_after_an_apply_cut_short_keeps_the_received_change() {
    let (a, b) = seeded(&["m", "d"]).await;
    a.store
        .update_with("m", |m| {
            m.summary = "edited on a".into();
            Ok(())
        })
        .await
        .unwrap();
    a.store.delete("d").await.unwrap();
    let ops = a.own_ops().split_off(a.sent.get());
    cut_short(&b, &ops);
    let m = b
        .store
        .update_with("m", |m| {
            m.content = "edited on b".into();
            Ok(())
        })
        .await
        .unwrap();
    assert_eq!(m.summary, "edited on a");
    assert_eq!(m.content, "edited on b");
    assert!(b.store.update_with("d", |_| Ok(())).await.is_err());
    let fold = b.sync.log().fold().unwrap();
    assert!(fold.deleted.contains_key("d"));
    assert_eq!(
        fold.memories["m"].values()["summary"],
        serde_json::json!("edited on a")
    );
}

/// A file edited by hand between an apply cut short and its repair is
/// not overwritten: the repair leaves it to the scan, which sends the
/// edit.
#[tokio::test]
async fn a_hand_edit_made_before_the_repair_survives_it() {
    let (a, b) = seeded(&["m"]).await;
    a.store
        .update_with("m", |m| {
            m.summary = "edited on a".into();
            Ok(())
        })
        .await
        .unwrap();
    let ops = a.own_ops().split_off(a.sent.get());
    cut_short(&b, &ops);
    let dir = b.store.get_memories_dir(&Visibility::Shared).unwrap();
    let mut by_hand = memory("m");
    by_hand.content = "edited by hand".into();
    std::fs::write(
        dir.join("m.md"),
        memory_file::write_memory_file(&by_hand).unwrap(),
    )
    .unwrap();
    b.store.scan_external().await.unwrap();
    assert_eq!(b.store.get("m").await.unwrap().content, "edited by hand");
    assert!(b.sync.pending().unwrap().is_none());
}

/// Once a scan has run under the pending record, a live memory with no
/// file and no row is a removal: one deleted while the log was not
/// attached is deleted on every replica, not brought back.
#[tokio::test]
async fn a_memory_deleted_while_the_log_was_detached_stays_deleted() {
    let (_a, b) = seeded(&["x"]).await;
    b.store.scan_external().await.unwrap();
    // The same store with no log attached (sync off), as a clone with sync
    // off or a process with sync turned off would open it.
    let detached = MemoryStore::open(&b.store.project_dir).await.unwrap();
    assert!(detached.sync().is_none());
    detached.delete("x").await.unwrap();
    let report = b.store.scan_external().await.unwrap();
    assert_eq!(report.deleted, ["x"]);
    assert!(b.store.get("x").await.is_err());
}
