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
